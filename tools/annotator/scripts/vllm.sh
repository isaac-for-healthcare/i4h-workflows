#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

IMAGE_NAME="${I4H_ANNOTATOR_VLLM_IMAGE:-nvcr.io/nvidia/vllm:26.03.post1-py3}"
CONTAINER_NAME="${I4H_ANNOTATOR_VLLM_CONTAINER:-i4h-workflows-annotator-vllm}"
MODEL="${I4H_ANNOTATOR_VLLM_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
PORT="${I4H_ANNOTATOR_VLLM_PORT:-8000}"
# The default deliberately ignores HF_HOME, so existing users do not download the model again.
HF_CACHE="${I4H_ANNOTATOR_VLLM_HF_CACHE:-${HOME}/.cache/huggingface}"
DOCKER_USER="${I4H_ANNOTATOR_VLLM_DOCKER_USER:-auto}"
HOST="${I4H_ANNOTATOR_VLLM_HOST:-127.0.0.1}"
api_host="${HOST}"
case "${api_host}" in
    0.0.0.0|'*') api_host=127.0.0.1 ;;
    ::|'[::]') api_host=::1 ;;
esac
# URLs need brackets around an IPv6 literal; vLLM's --host takes the bind address.
if [[ "${api_host}" == *:* && "${api_host}" != \[*\] ]]; then
    api_host="[${api_host}]"
fi
# status and wait ask vLLM on this host, so curl never sends them through a proxy (--noproxy '*'), whatever
# http_proxy, all_proxy, no_proxy or ~/.curlrc say.
API_URL="http://${api_host}:${PORT}"

usage() {
    echo "usage: $(basename "$0") [start|status|wait|ensure|stop] [gpu-utilization] [max-model-len] [tensor-parallel]"
    echo "  start  : serve ${MODEL} on port ${PORT} (default util: 0.4 aarch64 / 0.6 x86, len: 32768)"
    echo "  status : check vLLM health endpoint"
    echo "  wait   : poll status every second until the health endpoint is ready"
    echo "  ensure : start vLLM if needed, then wait until ready"
    echo "  stop   : stop the vLLM container"
    echo
    echo "Environment overrides:"
    echo "  I4H_ANNOTATOR_VLLM_IMAGE=${IMAGE_NAME}"
    echo "  I4H_ANNOTATOR_VLLM_MODEL=${MODEL}"
    echo "  I4H_ANNOTATOR_VLLM_PORT=${PORT}"
    echo "  I4H_ANNOTATOR_VLLM_HF_CACHE=${HF_CACHE}  (host Hugging Face cache mounted into the container)"
    echo "  I4H_ANNOTATOR_VLLM_DOCKER_USER=${DOCKER_USER}  (auto: run as you; image: the image's default user (root); uid[:gid])"
    echo "  I4H_ANNOTATOR_VLLM_HOST=${HOST}  (address vLLM listens on; 0.0.0.0 serves other hosts too, with no API key)"
    echo "  I4H_ANNOTATOR_VLLM_WAIT_TIMEOUT=${I4H_ANNOTATOR_VLLM_WAIT_TIMEOUT:-900}  (seconds that wait/ensure allow for the server to answer)"
    exit "${1:-1}"
}

# Who the model container runs as (NVBug 7035666). Sets the global array container_user_args:
# empty = the image's default user, with the cache mounted at /root/.cache/huggingface exactly as before.
# $1 cache dir, $2 setting auto|image|uid[:gid], $3 model cache dir when the server may download, else "".
# Keep in sync with the copy in local-agent/run.sh.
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
        echo "note: rootless, user-namespaced or Podman engine: keeping the image's default user (it already writes files as you)" >&2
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
        echo "warning: ${blocked} is not writable by you (left by an earlier root container?)." >&2
        echo "         Serving as the image's default user (root) so the existing cache still loads; files it adds stay root-owned." >&2
        echo "         Repair once with: sudo chown -R ${uid}:${gid} ${cache}" >&2
        return 0
    fi
    foreign="$(find "${cache}" -maxdepth 2 ! -user "${uid}" -print -quit 2>/dev/null || true)"
    if [[ -n "${foreign}" ]]; then
        echo "note: ${foreign} is not owned by you (left by an earlier root container); to prune it later: sudo chown -R ${uid}:${gid} ${cache}" >&2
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
# Keep in sync with the copy in local-agent/run.sh.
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

MODE="${1:-start}"

if [[ "${MODE}" == "-h" || "${MODE}" == "--help" ]]; then
    usage 0
fi

if [[ "${MODE}" == "status" ]]; then
    container_info="$(docker ps --filter "name=${CONTAINER_NAME}" --format "{{.ID}}\t{{.Status}}\t{{.Names}}" 2>/dev/null || true)"
    if [[ -z "${container_info}" ]]; then
        echo "vLLM container: not running"
        exit 1
    fi
    echo "vLLM container: ${container_info}"
    http_code="$(curl --noproxy '*' -s -o /dev/null -w "%{http_code}" "${API_URL}/health" 2>/dev/null || true)"
    if [[ "${http_code}" == "200" ]]; then
        echo "Health endpoint: OK (HTTP ${http_code})"
        curl --noproxy '*' -s "${API_URL}/v1/models" 2>/dev/null | python3 -m json.tool 2>/dev/null || true
        exit 0
    fi
    echo "Health endpoint: not ready (HTTP ${http_code:-N/A})"
    exit 1
fi

if [[ "${MODE}" == "wait" ]]; then
    deadline=$((SECONDS + ${I4H_ANNOTATOR_VLLM_WAIT_TIMEOUT:-900}))
    while (( SECONDS < deadline )); do
        container_info="$(docker ps --filter "name=${CONTAINER_NAME}" --format "{{.ID}}\t{{.Status}}\t{{.Names}}" 2>/dev/null || true)"
        if [[ -n "${container_info}" ]]; then
            http_code="$(curl --noproxy '*' -s -o /dev/null -w "%{http_code}" "${API_URL}/health" 2>/dev/null || true)"
            if [[ "${http_code}" == "200" ]]; then
                echo "vLLM ready: ${container_info}"
                exit 0
            fi
            echo "vLLM loading: HTTP ${http_code:-000}"
        else
            echo "vLLM container: not running"
        fi
        sleep 1
    done
    echo "Timed out waiting for vLLM health endpoint on port ${PORT}; a first start can need longer, raise I4H_ANNOTATOR_VLLM_WAIT_TIMEOUT (seconds)" >&2
    exit 1
fi

if [[ "${MODE}" == "ensure" ]]; then
    if "$0" status; then
        exit 0
    fi
    container_id="$(docker ps --filter "name=^/${CONTAINER_NAME}$" --format "{{.ID}}" 2>/dev/null || true)"
    if [[ -z "${container_id}" ]]; then
        "$0" start "${@:2}"
    fi
    "$0" wait
    exit $?
fi

if [[ "${MODE}" == "stop" ]]; then
    docker stop "${CONTAINER_NAME}"
    exit 0
fi

if [[ "${MODE}" != "start" ]]; then
    usage
fi

if [[ "$(uname -m)" == "aarch64" ]]; then
    gpu_flag=(--runtime=nvidia)
    default_util=0.4
else
    gpu_flag=(--gpus all)
    default_util=0.6
fi

gpu_utilization="${2:-${default_util}}"
max_model_len="${3:-32768}"
tensor_parallel="${4:-}"

# Create the cache as the caller: a bind-mount source Docker creates is root-owned.
mkdir -p "${HF_CACHE}"
cache_dir="${HF_CACHE}/hub/models--${MODEL//\//--}"
offline=0
if [[ -d "${cache_dir}" ]]; then
    offline=1
fi
resolve_container_user "${HF_CACHE}" "${DOCKER_USER}" "$([[ ${offline} == 1 ]] || echo "${cache_dir}")"
if (( ${#container_user_args[@]} )); then
    hf_args=(-v "${HF_CACHE}:/hf-home" -e HF_HOME=/hf-home "${container_user_args[@]}")
else
    hf_args=(-v "${HF_CACHE}:/root/.cache/huggingface" -e HF_HOME=/root/.cache/huggingface)
fi

docker_args=(
    "${gpu_flag[@]}"
    --detach
    --rm
    --name "${CONTAINER_NAME}"
    --ipc=host
    --network=host
    "${hf_args[@]}"
)
if [[ "${offline}" == 1 ]]; then
    docker_args+=(-e HF_HUB_OFFLINE=1)
fi

if [[ "$(uname -m)" == "aarch64" ]]; then
    sync
    sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null \
        || echo "(tip: 'sudo sh -c \"sync; echo 3 > /proc/sys/vm/drop_caches\"' can free more GPU memory)"
fi

cmd=(
    vllm serve "${MODEL}"
    --host "${HOST}"
    --port "${PORT}"
    --dtype auto
    --gpu-memory-utilization "${gpu_utilization}"
    --max-model-len "${max_model_len}"
    --trust-remote-code
)
if [[ -n "${tensor_parallel}" ]]; then
    cmd+=(--tensor-parallel-size "${tensor_parallel}")
fi

if (( ${#container_user_args[@]} )); then
    cmd=(bash -c "$(writable_flashinfer_cubin)
exec \"\$@\"" i4h-serve "${cmd[@]}")
fi

echo "Serving ${MODEL} on port ${PORT}"
echo "Image: ${IMAGE_NAME}"
echo "GPU utilization: ${gpu_utilization}, max model len: ${max_model_len}"
exec docker run "${docker_args[@]}" "${IMAGE_NAME}" "${cmd[@]}"
