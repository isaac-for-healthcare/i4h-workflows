#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Minimal local agent: one SGLang model server plus OpenCode.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=config.env
source "${ROOT}/config.env"

API_BASE="${I4H_AGENT_BASE_URL%/}/v1"
HEALTH_URL="${I4H_AGENT_BASE_URL%/}/health_generate"

# Hosted mode is selected explicitly. An exported inference key must not silently
# turn a local Nemotron profile into a remote profile.
is_remote() { [[ "${I4H_AGENT_PROFILE}" == "nvidia-hosted" ]]; }
CURL_AUTH=()
is_remote && CURL_AUTH=(-H "Authorization: Bearer ${I4H_AGENT_API_KEY}")

log() { echo "[$(date '+%H:%M:%S')] $*"; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "error: missing '$1'" >&2; exit 1; }; }
remote_guard() {
    is_remote && {
        echo "error: '$1' manages the local model server and is not used in remote mode" >&2
        echo "       (profile ${I4H_AGENT_PROFILE}, base ${I4H_AGENT_BASE_URL}). Just run: ./local-agent/run.sh agent" >&2
        exit 1
    }
    return 0
}

usage() {
    printf '%s\n' \
        "usage: ./local-agent/run.sh <start|status|stop|logs|warmup|agent> [--continue|--session ID] [prompt]" \
        "" \
        "profile: ${I4H_AGENT_PROFILE} (${I4H_AGENT_MODEL})" \
        "" \
        "start   Start the local SGLang model server" \
        "status  Check whether the model is ready" \
        "stop    Stop the model server" \
        "logs    Follow model server logs" \
        "warmup  Run a tiny chat-completions request" \
        "agent   Run OpenCode against the local model"
}

container_running() {
    docker ps --filter "name=^/${I4H_AGENT_CONTAINER}$" --format '{{.ID}}' 2>/dev/null | grep -q .
}

# "<status> <restart count>" of the model container, or nothing when it does not exist.
container_state() {
    docker inspect --format '{{.State.Status}} {{.RestartCount}}' "${I4H_AGENT_CONTAINER}" 2>/dev/null || true
}

# A container that exited, or that the restart policy keeps relaunching, will never
# answer the health URL: stop waiting and show why instead of running out the timeout.
container_failed() {
    local start_restarts="$1" state status restarts
    state="$(container_state)"
    status="${state%% *}"
    restarts="${state##* }"
    [[ "${restarts}" =~ ^[0-9]+$ ]] || restarts="${start_restarts}"
    if [[ -z "${state}" ]]; then
        echo "error: model server container ${I4H_AGENT_CONTAINER} no longer exists" >&2
        return 0
    fi
    if [[ "${status}" =~ ^(exited|dead|restarting)$ ]] || (( restarts > start_restarts )); then
        echo "error: model server container ${I4H_AGENT_CONTAINER} is ${status} after $((restarts - start_restarts)) restart(s) while loading; last log lines:" >&2
        docker logs --tail 50 "${I4H_AGENT_CONTAINER}" 2>&1 | sed 's/^/    /' >&2 || true
        echo "       fix the cause, then './local-agent/run.sh stop' before starting again" >&2
        return 0
    fi
    return 1
}

wait_ready() {
    local deadline code start_state start_restarts remaining
    deadline=$((SECONDS + I4H_AGENT_STARTUP_TIMEOUT))
    start_state="$(container_state)"
    start_restarts="${start_state##* }"
    [[ "${start_restarts}" =~ ^[0-9]+$ ]] || start_restarts=0
    # Probe first and check the clock after (NVBug 7209804): SECONDS counts whole seconds, so a
    # second boundary during the docker call above used to end a 1 s wait before its first probe.
    while :; do
        code="$(curl -s -o /dev/null -w '%{http_code}' "${HEALTH_URL}" 2>/dev/null || true)"
        [[ "${code}" == 200 ]] && { log "model ready at ${API_BASE}"; return 0; }
        container_failed "${start_restarts}" && return 1
        log "waiting for model (HTTP ${code:-000})"
        remaining=$((deadline - SECONDS))
        (( remaining > 0 )) || break
        sleep $(( remaining < 10 ? remaining : 10 ))
    done
    echo "error: timed out waiting for model; run './local-agent/run.sh logs'" >&2
    return 1
}

local_served_name() {
    if [[ -n "${I4H_AGENT_SERVED_NAME:-}" && "${I4H_AGENT_SERVED_NAME}" != "auto" ]]; then
        echo "${I4H_AGENT_SERVED_NAME}"
    else
        echo "${I4H_AGENT_DEFAULT_SERVED_NAME}"
    fi
}

resolve_served_name() {
    # Remote endpoints serve a fixed model id; never probe their catalog.
    if is_remote; then
        echo "${I4H_AGENT_MODEL}"
        return 0
    fi
    if [[ -n "${I4H_AGENT_SERVED_NAME:-}" && "${I4H_AGENT_SERVED_NAME}" != "auto" ]]; then
        echo "${I4H_AGENT_SERVED_NAME}"
        return 0
    fi

    local served
    served="$(curl -fsS "${API_BASE}/models" 2>/dev/null | python3 -c 'import json, sys; data=json.load(sys.stdin).get("data", []); print(data[0].get("id", "") if data else "")' 2>/dev/null || true)"
    if [[ -n "${served}" ]]; then
        echo "${served}"
    else
        echo "${I4H_AGENT_DEFAULT_SERVED_NAME}"
    fi
}

warmup_model() {
    [[ "${I4H_AGENT_WARMUP}" == "1" ]] || { log "chat warmup disabled"; return 0; }
    local code payload served_name
    served_name="$(resolve_served_name)"
    payload="{\"model\":\"${served_name}\",\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}],\"max_tokens\":1,\"temperature\":0}"
    code="$(curl -s -o /dev/null -w '%{http_code}' \
        "${CURL_AUTH[@]}" \
        -H 'Content-Type: application/json' \
        -d "${payload}" \
        "${API_BASE}/chat/completions" 2>/dev/null || true)"
    if [[ "${code}" == 200 ]]; then
        log "chat warmup complete"
    else
        log "chat warmup failed (HTTP ${code:-000})"
        return 1
    fi
}

apply_restart_policy() {
    [[ -n "${I4H_AGENT_DOCKER_RESTART}" ]] || return 0
    docker update --restart "${I4H_AGENT_DOCKER_RESTART}" "${I4H_AGENT_CONTAINER}" >/dev/null
    log "restart policy: ${I4H_AGENT_DOCKER_RESTART}"
}

# A model cache directory also exists after an interrupted download. Offline mode
# is only right for a snapshot the server can load without the network: no
# *.incomplete blobs, config.json and a tokenizer file present, and every shard named
# in the safetensors index (or at least one *.safetensors file without an index).
model_cache_complete() {
    python3 - "$1" <<'PY'
import glob
import json
import os
import sys

root = sys.argv[1]
TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "vocab.json", "tiktoken.model")
if glob.glob(os.path.join(root, "blobs", "*.incomplete")):
    sys.exit(1)
for snap in sorted(glob.glob(os.path.join(root, "snapshots", "*"))):
    if not os.path.exists(os.path.join(snap, "config.json")):
        continue
    if not any(os.path.exists(os.path.join(snap, name)) for name in TOKENIZER_FILES):
        continue
    index = os.path.join(snap, "model.safetensors.index.json")
    if os.path.exists(index):
        try:
            shards = set(json.load(open(index))["weight_map"].values())
        except (OSError, ValueError, KeyError):
            continue
        if shards and all(os.path.exists(os.path.join(snap, name)) for name in shards):
            sys.exit(0)
    elif glob.glob(os.path.join(snap, "*.safetensors")):
        sys.exit(0)
sys.exit(1)
PY
}

# Who the model container runs as (NVBug 7035666). Sets the global array container_user_args:
# empty = the image's default user, with the cache mounted at /root/.cache/huggingface exactly as before.
# $1 cache dir, $2 setting auto|image|uid[:gid], $3 model cache dir when the server may download, else "".
# Keep in sync with the copy in tools/annotator/scripts/vllm.sh.
engine_maps_users() {   # rootless dockerd, userns-remap or podman: container root is already not host root
    if docker --version 2>/dev/null | grep -qi podman; then
        return 0
    fi
    docker info --format '{{json .SecurityOptions}}' 2>/dev/null | grep -Eq 'name=(rootless|userns)'
}

resolve_container_user() {
    local cache="$1" setting="$2" model_dir="$3" uid gid blocked="" foreign p g
    container_user_args=()
    uid="$(id -u)"
    gid="$(id -g)"
    case "${setting}" in
        image) return 0 ;;
        auto) ;;
        *)
            container_user_args=(--user "${setting}" -e HOME=/tmp -e "USER=${USER:-i4h}" -e "LOGNAME=${USER:-i4h}")
            return 0
            ;;
    esac
    if [[ "${uid}" == 0 ]]; then
        return 0
    fi
    if engine_maps_users; then
        log "note: rootless, user-namespaced or Podman engine: keeping the image's default user (it already writes files as you)" >&2
        return 0
    fi
    # Fall back only when a path the container must write is not writable by the caller.
    for p in "${cache}" "${cache}/hub" "${cache}/hub/.locks"; do
        if [[ -e "${p}" && ! -w "${p}" ]]; then
            blocked="${p}"
            break
        fi
    done
    if [[ -z "${blocked}" ]]; then
        local -a deep=("${cache}/xet" "${cache}/modules")
        if [[ -n "${model_dir}" ]]; then
            deep+=("${model_dir}" "${cache}/hub/.locks/${model_dir##*/}")
        fi
        for p in "${deep[@]}"; do
            if [[ ! -e "${p}" ]]; then
                continue
            fi
            # Files too: a lock file or unfinished download an earlier root container left in a
            # writable folder stops a download resumed as the caller just as a folder would.
            blocked="$(find "${p}" \( -type d -o -type f \) ! -writable -print -quit 2>/dev/null || true)"
            if [[ -n "${blocked}" ]]; then
                break
            fi
        done
    fi
    if [[ -n "${blocked}" ]]; then
        log "warning: ${blocked} is not writable by you (left by an earlier root container?)." >&2
        log "         Serving as the image's default user (root) so the existing cache still loads; files it adds stay root-owned." >&2
        log "         Repair once with: sudo chown -R ${uid}:${gid} ${cache}" >&2
        return 0
    fi
    foreign="$(find "${cache}" -maxdepth 2 ! -user "${uid}" -print -quit 2>/dev/null || true)"
    if [[ -n "${foreign}" ]]; then
        log "note: ${foreign} is not owned by you (left by an earlier root container); to prune it later: sudo chown -R ${uid}:${gid} ${cache}" >&2
    fi
    container_user_args=(--user "${uid}:${gid}")
    for g in $(id -G); do
        if [[ "${g}" != "${gid}" ]]; then
            container_user_args+=(--group-add "${g}")
        fi
    done
    container_user_args+=(-e HOME=/tmp -e "USER=${USER:-i4h}" -e "LOGNAME=${USER:-i4h}")
}

# A server run as you cannot write inside the image (NVBug 7208602). The SGLang image ships
# flashinfer's kernels in a root-owned flashinfer_cubin/cubins, and on GB300 the first MoE call
# creates a link there. Printed shell, run in the container before the server: when that folder
# is not writable it serves a copy of the package whose folders are yours and whose files link
# to the image's, put first on PYTHONPATH. flashinfer prefers the installed package over
# FLASHINFER_CUBIN_DIR, so that variable alone does not help. A no-op without flashinfer_cubin.
# Keep in sync with the copy in tools/annotator/scripts/vllm.sh.
writable_flashinfer_cubin() {
    cat <<'SH'
i4h_d="$(python3 -c 'import importlib.util as u, os; s = u.find_spec("flashinfer_cubin"); print(os.path.dirname(s.origin) if s and s.origin else "")' 2>/dev/null || true)"
if [ -n "${i4h_d}" ] && [ -d "${i4h_d}/cubins" ] && [ ! -w "${i4h_d}/cubins" ]; then
    i4h_shadow="${TMPDIR:-/tmp}/i4h_pyshadow"
    rm -rf "${i4h_shadow}/flashinfer_cubin"
    if mkdir -p "${i4h_shadow}" && cp -rs "${i4h_d}" "${i4h_shadow}/" \
        && find "${i4h_shadow}/flashinfer_cubin" -type d -exec chmod u+w {} +; then
        export PYTHONPATH="${i4h_shadow}${PYTHONPATH:+:${PYTHONPATH}}"
        echo "i4h: ${i4h_d}/cubins is read-only for uid $(id -u); flashinfer uses a writable copy in ${i4h_shadow} (NVBug 7208602)" >&2
    else
        echo "i4h: warning: could not copy ${i4h_d} to ${i4h_shadow}; flashinfer may fail to write its cubins" >&2
    fi
fi
SH
}

start_server() {
    remote_guard start
    need docker
    if container_running; then
        local running_name requested_name
        log "${I4H_AGENT_CONTAINER} already running"
        if [[ "${I4H_AGENT_DOCKER_USER}" != image && "$(id -u)" != 0 ]] && ! engine_maps_users \
            && [[ -z "$(docker inspect --format '{{.Config.User}}' "${I4H_AGENT_CONTAINER}" 2>/dev/null || true)" ]]; then
            log "note: the running server runs as the image's user (root), so files it adds to ${I4H_AGENT_HF_CACHE} are root-owned. To run it as you, make the cache yours (sudo chown -R "$(id -u):$(id -g)" "${I4H_AGENT_HF_CACHE}"), then ./local-agent/run.sh stop && ./local-agent/run.sh start" >&2
        fi
        apply_restart_policy
        wait_ready
        running_name="$(resolve_served_name)"
        requested_name="$(local_served_name)"
        if [[ "${running_name}" != "${requested_name}" ]]; then
            log "running server exposes '${running_name}'; requested profile '${I4H_AGENT_PROFILE}' was not applied"
            log "stop the existing server before changing profiles"
        fi
        warmup_model
        return
    fi

    docker rm -f "${I4H_AGENT_CONTAINER}" >/dev/null 2>&1 || true
    mkdir -p "${I4H_AGENT_HF_CACHE}"

    local served_name
    served_name="$(local_served_name)"

    local -a launch_args
    launch_args=(
        python3 -m sglang.launch_server
        --model-path "${I4H_AGENT_MODEL}"
        --host "${I4H_AGENT_HOST}"
        --port "${I4H_AGENT_PORT}"
        --served-model-name "${served_name}"
        --dtype auto
        --mem-fraction-static "${I4H_AGENT_GPU_UTIL}"
        --context-length "${I4H_AGENT_MAX_MODEL_LEN}"
    )
    if [[ -n "${I4H_AGENT_TP_SIZE:-}" && "${I4H_AGENT_TP_SIZE}" != "1" ]]; then
        launch_args+=(--tp-size "${I4H_AGENT_TP_SIZE}")
    fi
    if [[ -n "${I4H_AGENT_TOOL_CALL_PARSER:-}" ]]; then
        launch_args+=(--tool-call-parser "${I4H_AGENT_TOOL_CALL_PARSER}")
    fi
    if [[ -n "${I4H_AGENT_REASONING_PARSER:-}" ]]; then
        launch_args+=(--reasoning-parser "${I4H_AGENT_REASONING_PARSER}")
    fi
    if [[ "${I4H_AGENT_TRUST_REMOTE_CODE:-0}" == "1" ]]; then
        launch_args+=(--trust-remote-code)
    fi
    if [[ -n "${I4H_AGENT_MAMBA_BACKEND:-}" ]]; then
        launch_args+=(--mamba-backend "${I4H_AGENT_MAMBA_BACKEND}")
    fi
    if [[ -n "${I4H_AGENT_MAMBA_SSM_DTYPE:-}" ]]; then
        launch_args+=(--mamba-ssm-dtype "${I4H_AGENT_MAMBA_SSM_DTYPE}")
    fi
    if [[ "${I4H_AGENT_MAMBA_CACHE_STOCHASTIC_ROUNDING:-0}" == "1" ]]; then
        launch_args+=(--enable-mamba-cache-stochastic-rounding)
    fi
    if [[ -n "${I4H_AGENT_MAMBA_CACHE_PHILOX_ROUNDS:-}" ]]; then
        launch_args+=(--mamba-cache-philox-rounds "${I4H_AGENT_MAMBA_CACHE_PHILOX_ROUNDS}")
    fi
    if [[ -n "${I4H_AGENT_CUDA_GRAPH_MAX_BS_DECODE:-}" ]]; then
        launch_args+=(--cuda-graph-max-bs-decode "${I4H_AGENT_CUDA_GRAPH_MAX_BS_DECODE}")
    fi

    local model_cache_dir="${I4H_AGENT_HF_CACHE}/hub/models--${I4H_AGENT_MODEL//\//--}" offline=0
    if [[ "${I4H_AGENT_HF_OFFLINE}" == "1" ]] \
        || { [[ "${I4H_AGENT_HF_OFFLINE}" == "auto" && -d "${model_cache_dir}" ]] && model_cache_complete "${model_cache_dir}"; }; then
        offline=1
        log "using Hugging Face offline mode for cached model"
    elif [[ "${I4H_AGENT_HF_OFFLINE}" == "auto" && -d "${model_cache_dir}" ]]; then
        log "cached model is incomplete (an interrupted download?); starting online so the download resumes"
    fi

    local -a hf_args
    resolve_container_user "${I4H_AGENT_HF_CACHE}" "${I4H_AGENT_DOCKER_USER}" "$([[ ${offline} == 1 ]] || echo "${model_cache_dir}")"
    if (( ${#container_user_args[@]} )); then
        hf_args=(-v "${I4H_AGENT_HF_CACHE}:/hf-home" -e HF_HOME=/hf-home "${container_user_args[@]}")
    else
        hf_args=(-v "${I4H_AGENT_HF_CACHE}:/root/.cache/huggingface" -e HF_HOME=/root/.cache/huggingface)
    fi

    local launch_cmd
    launch_cmd="exec $(printf '%q ' "${launch_args[@]}")"
    if [[ -n "${I4H_AGENT_PRELAUNCH:-}" ]]; then
        launch_cmd="${I4H_AGENT_PRELAUNCH}; ${launch_cmd}"
    fi
    if (( ${#container_user_args[@]} )); then
        launch_cmd="$(writable_flashinfer_cubin)
${launch_cmd}"
    fi

    local -a docker_args
    docker_args=(
        run -d --name "${I4H_AGENT_CONTAINER}" --network=host
        --gpus "device=${I4H_AGENT_GPU}"
        --shm-size "${I4H_AGENT_SHM_SIZE}"
        "${hf_args[@]}"
        -e "NVIDIA_VISIBLE_DEVICES=${I4H_AGENT_GPU}"
        --label "i4h.agent.profile=${I4H_AGENT_PROFILE}"
        --label "i4h.agent.model=${I4H_AGENT_MODEL}"
    )
    if [[ -n "${I4H_AGENT_DOCKER_RESTART}" ]]; then
        docker_args+=(--restart "${I4H_AGENT_DOCKER_RESTART}")
    fi
    if [[ "${offline}" == 1 ]]; then
        docker_args+=(-e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1)
    fi

    [[ -z "${I4H_AGENT_GPU_UTIL_NOTE:-}" ]] || log "${I4H_AGENT_GPU_UTIL_NOTE}"
    log "starting ${I4H_AGENT_MODEL} profile=${I4H_AGENT_PROFILE} on GPU(s) ${I4H_AGENT_GPU}"
    docker "${docker_args[@]}" "${I4H_AGENT_IMAGE}" bash -lc "${launch_cmd}"
    wait_ready
    warmup_model
}

status_server() {
    remote_guard status
    need docker
    container_running || { echo "model: stopped"; return 1; }
    if curl -fsS "${HEALTH_URL}" >/dev/null 2>&1; then
        echo "model: ready at ${API_BASE} (served: $(resolve_served_name))"
        return
    fi
    echo "model: starting on port ${I4H_AGENT_PORT} (container: ${I4H_AGENT_CONTAINER})"
    return 1
}

stop_server() {
    remote_guard stop
    need docker
    if container_running; then
        docker rm -f "${I4H_AGENT_CONTAINER}" >/dev/null
        log "stopped ${I4H_AGENT_CONTAINER}"
    else
        log "${I4H_AGENT_CONTAINER} is not running"
    fi
}

write_opencode_config() {
    local served_name="$1"
    local config_tmp
    # A real key for hosted endpoints; "dummy" for the local unauthenticated server.
    local api_key="dummy"
    is_remote && api_key="${I4H_AGENT_API_KEY}"
    config_tmp="$(mktemp "${ROOT}/.opencode.json.XXXXXX")"
    python3 - "${API_BASE}" "${served_name}" "${I4H_AGENT_MAX_MODEL_LEN}" "${I4H_AGENT_OUTPUT_LIMIT}" \
        "local/${served_name}" "${ROOT}/tmux-shell.sh" "${I4H_AGENT_REPO_ROOT}" "${api_key}" \
        "${I4H_AGENT_REQUEST_TIMEOUT_MS:-600000}" "${I4H_AGENT_HEADER_TIMEOUT_MS:-90000}" "${I4H_AGENT_CHUNK_TIMEOUT_MS:-90000}" \
        "${ROOT}:${TMPDIR:-/tmp}:/tmp:${HOME}/.cache:${I4H_AGENT_HF_CACHE}:${I4H_AGENT_ALLOWED_DIRS:-}" \
        "${I4H_AGENT_COMPACTION_RESERVED:-}" "${I4H_AGENT_SKILL_GATE:-1}" \
        > "${config_tmp}" <<'PY' || { rm -f "${config_tmp}"; exit 1; }
import json
import os
import pathlib
import sys

base, served, context, output, model, shell, repo, api_key, req_to, hdr_to, chunk_to, allowed, reserved, gate = sys.argv[1:15]
external = {"*": "deny"}
for directory in dict.fromkeys(d.rstrip("/") for d in allowed.split(":") if d.strip("/")):
    external[directory + "/**"] = "allow"


def _int(name, value):
    try:
        return int(value)
    except ValueError:
        sys.exit(f"error: {name} must be an integer, got {value!r}")


context = _int("I4H_AGENT_MAX_MODEL_LEN", context)
output = _int("I4H_AGENT_OUTPUT_LIMIT", output)
input_limit = context - output
if output <= 0 or input_limit <= 0:
    sys.exit(f"error: need 0 < I4H_AGENT_OUTPUT_LIMIT ({output}) < I4H_AGENT_MAX_MODEL_LEN ({context})")
# NVBug 7176732: OpenCode compacts once the *previous* request reaches limit.input - compaction.reserved
# (compaction.reserved is ignored without limit.input), so leave room for what the next request adds.
if reserved.strip() == "":
    reserved = min(32768, input_limit // 4)
else:
    reserved = _int("I4H_AGENT_COMPACTION_RESERVED", reserved)
    if not 0 <= reserved <= input_limit // 2:
        sys.exit(f"error: I4H_AGENT_COMPACTION_RESERVED ({reserved}) must be between 0 and {input_limit // 2} "
                 f"(half of I4H_AGENT_MAX_MODEL_LEN - I4H_AGENT_OUTPUT_LIMIT)")
if gate not in ("0", "1"):
    sys.exit(f"error: I4H_AGENT_SKILL_GATE must be 1 (on) or 0 (off), got {gate!r}")
# NVBug 7184853: the plugin refuses file, shell and subagent tools until the session has loaded a skill.
plugins = []
if gate == "1":
    plugin = pathlib.Path(repo, "local-agent", "opencode-plugin", "skill-gate.js").absolute()
    if not plugin.is_file():
        sys.exit(f"error: {plugin} is missing; point I4H_AGENT_REPO_ROOT at a checkout that has it, "
                 "or set I4H_AGENT_SKILL_GATE=0")
    plugins.append(plugin.as_uri())
json.dump({
    "$schema": "https://opencode.ai/config.json",
    "shell": shell,
    "provider": {
        "local": {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Local model",
            # Resilience against intermittent hosted-endpoint wedges: a request that
            # returns no headers / stops streaming would otherwise hang the agent forever
            # (there is no default time-to-first-byte abort). headerTimeout catches a
            # zero-byte stall, chunkTimeout a mid-stream stall, timeout is the overall
            # ceiling — all in ms, env-tunable. The turn then errors cleanly (re-runnable)
            # instead of hanging. (See OpenCode provider options: timeout/headerTimeout/chunkTimeout.)
            "options": {"baseURL": base, "apiKey": api_key,
                        "timeout": int(req_to), "headerTimeout": int(hdr_to), "chunkTimeout": int(chunk_to)},
            "models": {served: {"name": served, "tools": True,
                                "limit": {"context": context, "input": input_limit, "output": output}}},
        }
    },
    "model": model,
    "instructions": [os.path.join(repo, "local-agent", "agent-guidance.md")],
    "skills": {"paths": ["skills"]},
    "plugin": plugins,
    # Only the reserve: auto stays OpenCode's default (true) so a user's own compaction.auto=false still applies.
    "compaction": {"reserved": reserved},
    "permission": {
        "edit": "allow",
        # Shell commands already run without asking; opencode run has nobody to answer
        # an "external_directory" prompt, so it would auto-reject the call and end the turn
        # with no report. Allow only the directories the workflows use (this directory,
        # temporary and cache directories, the model cache, and I4H_AGENT_ALLOWED_DIRS,
        # colon-separated); every other path outside the repository is denied, so an
        # edit with a wrong output path cannot reach a sibling project or the home directory.
        "external_directory": external,
        "webfetch": "allow",
        "skill": {"*": "allow"},
        "bash": {"*": "allow"},
        "todowrite": "deny",
        "todoread": "deny",
    },
}, sys.stdout, indent=2)
PY
    chmod 600 "${config_tmp}"
    mv -f "${config_tmp}" "${ROOT}/opencode.json"
}

run_agent() {
    # A key file the caller exports is used as is (NVBug 7074720). Refuse one that cannot be read now:
    # dropped, it would leave hosted vision requests without a key and nothing naming the path.
    if [[ -z "${I4H_AGENT_VL_API_KEY:-}" && -n "${I4H_AGENT_VL_API_KEY_FILE:-}" ]]; then
        local key_problem=""
        if [[ ! -e "${I4H_AGENT_VL_API_KEY_FILE}" ]]; then
            key_problem="no such file"
        elif [[ -d "${I4H_AGENT_VL_API_KEY_FILE}" ]]; then
            key_problem="a directory"
        elif [[ ! -r "${I4H_AGENT_VL_API_KEY_FILE}" ]]; then
            key_problem="not readable by you"
        fi
        if [[ -n "${key_problem}" ]]; then
            echo "error: cannot read I4H_AGENT_VL_API_KEY_FILE (${I4H_AGENT_VL_API_KEY_FILE}): ${key_problem}; point it at the file that holds the vision key, or unset it to use I4H_AGENT_VL_API_KEY (default: I4H_AGENT_API_KEY)" >&2
            exit 2
        fi
    fi
    need "${I4H_AGENT_OPENCODE_BIN}"
    need tmux
    curl -fsS "${CURL_AUTH[@]}" "${API_BASE}/models" >/dev/null 2>&1 || {
        if is_remote; then
            echo "error: ${API_BASE} not reachable with the supplied I4H_AGENT_API_KEY (check key/endpoint)" >&2
        else
            echo "error: model not reachable; run './local-agent/run.sh start' first" >&2
        fi
        exit 1
    }

    local served_name
    served_name="$(resolve_served_name)"
    write_opencode_config "${served_name}"
    export OPENCODE_CONFIG="${ROOT}/opencode.json"
    # OpenCode's shell tool stops a command after 120 s unless the model passes a
    # larger timeout, which kills teleop, replay and convert runs mid-write. Default
    # to one hour; the model can still pass its own per-command timeout.
    export OPENCODE_EXPERIMENTAL_BASH_DEFAULT_TIMEOUT_MS="${I4H_AGENT_BASH_TIMEOUT_MS:-3600000}"
    export I4H_WORKFLOWS="${I4H_AGENT_REPO_ROOT}" REPO_ROOT="${I4H_AGENT_REPO_ROOT}"
    export I4H_LOCAL_AGENT=1
    export I4H_TMUX_CWD="${I4H_AGENT_REPO_ROOT}" I4H_TMUX_SESSION="${I4H_TMUX_SESSION:-i4h_local_agent_$$}"
    export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${I4H_AGENT_SKILL_GPU}}"

    # Reserve the name before OpenCode can lazily create its first shell. flock
    # releases the reservation on exit, including crashes, without stale locks.
    need flock
    local session_lock_dir="${XDG_RUNTIME_DIR:-/tmp}/i4h-agent-sessions-$(id -u)"
    (umask 077; mkdir -p "${session_lock_dir}")
    [[ -O "${session_lock_dir}" && ! -L "${session_lock_dir}" ]] || {
        echo "error: unsafe agent session lock directory" >&2
        exit 1
    }
    chmod 700 "${session_lock_dir}"
    local session_lock_name session_lock_fd
    session_lock_name="$(printf '%s' "${I4H_TMUX_SESSION}" | sha256sum | cut -d ' ' -f 1)"
    exec {session_lock_fd}>"${session_lock_dir}/${session_lock_name}.lock"
    flock -n "${session_lock_fd}" || {
        echo "error: tmux session ${I4H_TMUX_SESSION} is already reserved" >&2
        exit 1
    }

    # Each invocation owns its shell and closes it on normal exit or a signal.
    # Refuse an existing explicit session rather than deleting another run's shell.
    if tmux has-session -t "=${I4H_TMUX_SESSION}" 2>/dev/null; then
        echo "error: tmux session ${I4H_TMUX_SESSION} is already in use" >&2
        exit 1
    fi
    agent_pid=""
    # Global, not local: cleanup_agent runs from the EXIT trap after run_agent has returned (set -u).
    vl_key_file=""
    cleanup_agent() {
        if [[ -n "${agent_pid}" ]]; then
            kill "${agent_pid}" 2>/dev/null || true
            wait "${agent_pid}" 2>/dev/null || true
        fi
        tmux kill-session -t "=${I4H_TMUX_SESSION}" 2>/dev/null || true
        [[ -z "${vl_key_file:-}" ]] || rm -f -- "${vl_key_file}"
    }
    trap cleanup_agent EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM

    # NVBug 7074720: agent commands get the vision key's path, never its value; vlcheck.py and the
    # annotator read the file themselves. run.sh owns the file for the length of this run.
    if [[ -n "${I4H_AGENT_VL_API_KEY:-}" ]]; then
        [[ -n "${XDG_RUNTIME_DIR:-}" ]] || echo "warning: XDG_RUNTIME_DIR is unset, so the vision key file is in ${session_lock_dir}, where the agent's file tools may read it" >&2
        vl_key_file="$(mktemp "${session_lock_dir}/vl-key.XXXXXX")" # mode 0600; the dir is 0700 and checked -O above
        printf '%s' "${I4H_AGENT_VL_API_KEY}" >"${vl_key_file}"     # builtin printf: the value is in no process's argv
        export I4H_AGENT_VL_API_KEY_FILE="${vl_key_file}"
    elif [[ -n "${I4H_AGENT_VL_API_KEY_FILE:-}" ]]; then
        export I4H_AGENT_VL_API_KEY_FILE # the caller's own key file, checked above; run.sh neither writes nor removes it
    else
        unset I4H_AGENT_VL_API_KEY_FILE
    fi
    # CURL_AUTH and opencode.json already hold what run.sh and OpenCode need. The tmux server that
    # OpenCode's first shell starts copies OpenCode's environment, so neither key may stay in it.
    unset I4H_AGENT_VL_API_KEY I4H_AGENT_API_KEY

    local -a session_args=()
    case "${1:-}" in
        --continue)
            session_args=(--continue)
            shift
            ;;
        --session)
            [[ -n "${2:-}" ]] || { echo "error: --session requires an OpenCode session ID" >&2; exit 2; }
            session_args=(--session "$2")
            shift 2
            ;;
    esac

    cd "${I4H_AGENT_REPO_ROOT}"
    # Close the lock fd in OpenCode so a tmux server it daemonizes cannot inherit
    # the reservation; this process holds the lock until OpenCode exits.
    if [[ $# -eq 0 ]]; then
        [[ ${#session_args[@]} -eq 0 ]] || {
            echo "error: --continue/--session requires a non-interactive prompt" >&2
            exit 2
        }
        "${I4H_AGENT_OPENCODE_BIN}" --model "local/${served_name}" <&0 {session_lock_fd}>&- &
    else
        "${I4H_AGENT_OPENCODE_BIN}" run --model "local/${served_name}" "${session_args[@]}" "$*" </dev/null {session_lock_fd}>&- &
    fi
    agent_pid=$!
    local status=0
    wait "${agent_pid}" || status=$?
    agent_pid=""
    return "${status}"
}

case "${1:-}" in
    start) start_server ;;
    status) status_server ;;
    stop) stop_server ;;
    logs) remote_guard logs; need docker; exec docker logs -f "${I4H_AGENT_CONTAINER}" ;;
    warmup) warmup_model ;;
    agent) shift; run_agent "$@" ;;
    -h|--help|"") usage ;;
    *) echo "error: unknown command '${1}'" >&2; usage; exit 2 ;;
esac
