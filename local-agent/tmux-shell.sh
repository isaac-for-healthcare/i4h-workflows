#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# OpenCode shell adapter backed by one persistent tmux session.
set -uo pipefail

SESSION="${I4H_TMUX_SESSION:-i4h_local_agent}"
REPO_ROOT="${I4H_AGENT_REPO_ROOT:-$PWD}"
RUNDIR="${REPO_ROOT}/.run/local-agent-tmux.$(id -u)"
umask 077
mkdir -p "${RUNDIR}"
chmod 700 "${RUNDIR}"

cmd=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        -c|-lc|-ic|-cl|-li|-il) shift; cmd="${1:-}"; shift || true ;;
        -*) shift ;;
        *) cmd="$1"; shift ;;
    esac
done

[[ -z "${cmd}" ]] && exec /usr/bin/env bash -l

# Refuse git that discards uncommitted changes, also behind (, { or !, a wrapper such as env,
# command or sudo, VAR=value, a path to git, or global options such as -C <dir>.
git_start='(^|[;&|])[[:space:]]*([({!][[:space:]]*)*'
git_arg='[^[:space:];&|()]+'
git_assignment='[A-Za-z_][A-Za-z0-9_]*=[^[:space:];&|()]*'
git_simple_wrap="(env|command|exec|nohup|time)([[:space:]]+(-[^[:space:];&|()]*|${git_assignment}))*"
# Consume wrapper option arguments together, so an argument named git is not a command.
git_nice='nice([[:space:]]+((-n|--adjustment)[[:space:]]+[-+]?[0-9]+|--adjustment=[-+]?[0-9]+|-n[-+]?[0-9]+|-[0-9]+|--))*'
git_sudo_value='(-[CDghprtuRT]|--(close-from|chdir|group|host|prompt|role|type|user|chroot|command-timeout))'
git_sudo="sudo([[:space:]]+(${git_sudo_value}[[:space:]]+${git_arg}|-[CDghprtuRT]${git_arg}|--[a-z-]+=${git_arg}|-[ABbEHiknPSsVv]+|--(askpass|background|bell|help|login|non-interactive|preserve-env|preserve-groups|remove-timestamp|reset-timestamp|set-home|shell|stdin|validate|version)|--))*"
git_wrap="((${git_simple_wrap}|${git_nice}|${git_sudo}|${git_assignment})[[:space:]]+)*"
git_word='([^[:space:];&|()]*/)?git'
git_opts="([[:space:]]+(-C|-c|--git-dir|--work-tree|--namespace)[[:space:]]+${git_arg}|[[:space:]]+-[cC]${git_arg}|[[:space:]]+--${git_arg}|[[:space:]]+-[^[:space:];&|()cC-])*"
git_verb='[[:space:]]+((checkout|restore|reset|stash|clean)|switch([[:space:]]+[^[:space:];&|()]+)*[[:space:]]+(-f|--force|--discard-changes))([[:space:];&|)]|$)'
if printf '%s' "${cmd}" | grep -qiE "${git_start}${git_wrap}${git_word}${git_opts}${git_verb}"; then
    echo "tmux-shell: BLOCKED destructive git. Undo changes with targeted file edits." >&2
    exit 1
fi

command -v tmux >/dev/null 2>&1 || { echo "tmux-shell: install tmux" >&2; exit 127; }

# OpenCode may issue shell tools concurrently. One tmux pane cannot safely accept
# interleaved commands, so serialize each complete command while preserving the
# pane's working directory and exported environment between calls.
lock_dir="${RUNDIR}/session.lock.d"
while ! mkdir "${lock_dir}" 2>/dev/null; do
    owner="$(sed -n '1p' "${lock_dir}/owner" 2>/dev/null || true)"
    if [[ -n "${owner}" ]] && ! kill -0 "${owner}" 2>/dev/null; then
        rm -f "${lock_dir}/owner"
        rmdir "${lock_dir}" 2>/dev/null || true
        continue
    fi
    sleep 0.1
done
printf '%s\n' "$$" > "${lock_dir}/owner"
env_file=""
release_lock() {
    [[ -z "${env_file}" ]] || rm -f "${env_file}"
    rm -f "${lock_dir}/owner"
    rmdir "${lock_dir}" 2>/dev/null || true
}
trap release_lock EXIT INT TERM

if ! tmux has-session -t "=${SESSION}" 2>/dev/null; then
    # Keep credentials out of pane text and scrollback. Only the private file's
    # path is sent to tmux; the shell removes the file immediately after loading.
    env_file="$(mktemp "${RUNDIR}/env.XXXXXX")"
    # The vision key arrives only as its file path (NVBug 7074720): the pane never gets the value,
    # even when the caller has it in its environment.
    for variable in I4H_LOCAL_AGENT I4H_WORKFLOWS REPO_ROOT I4H_AGENT_BASE_URL I4H_AGENT_VL_BASE_URL I4H_AGENT_VL_MODEL I4H_AGENT_VL_API_KEY_FILE CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER DISPLAY XAUTHORITY PATH; do
        [[ -n "${!variable:-}" ]] && printf 'export %s=%q\n' "${variable}" "${!variable}" >> "${env_file}"
    done
    # The pane's shell starts from an empty environment, so the env file is all
    # that reaches it: a tmux server copies the environment of whoever started it
    # (this agent, or a user shell that holds other keys) into every pane.
    tmux new-session -d -s "${SESSION}" -x 220 -y 50 -c "${I4H_TMUX_CWD:-$PWD}" \
        'exec env -i HOME="$HOME" USER="$USER" LOGNAME="$LOGNAME" SHELL="$SHELL" TERM="$TERM" LANG="${LANG:-C.UTF-8}" bash --noprofile --norc'
    tmux send-keys -t "=${SESSION}:" 'set +x; export PS1="" PROMPT_COMMAND="" HISTFILE=/dev/null' Enter
    tmux send-keys -t "=${SESSION}:" "source $(printf '%q' "${env_file}"); rm -f $(printf '%q' "${env_file}")" Enter
    sleep 0.3
else
    tmux send-keys -t "=${SESSION}:" C-c 2>/dev/null
    tmux send-keys -t "=${SESSION}:" C-u 2>/dev/null
    sleep 0.15
fi

id="$$.${RANDOM}"
cmd_file="${RUNDIR}/cmd.${id}.sh"
output_file="${RUNDIR}/out.${id}"
rc_file="${RUNDIR}/rc.${id}"
started_file="${RUNDIR}/started.${id}"
printf '%s\n' "${cmd}" > "${cmd_file}"
: > "${output_file}"

runline="touch $(printf '%q' "${started_file}") ; { source $(printf '%q' "${cmd_file}") ; } > $(printf '%q' "${output_file}") 2>&1 ; echo \$? > $(printf '%q' "${rc_file}")"
tmux send-keys -t "=${SESSION}:" "${runline}" Enter

grace="${I4H_TMUX_START_GRACE:-25}"
waited=0
resent=0
while [[ ! -f "${rc_file}" ]]; do
    tmux has-session -t "=${SESSION}" 2>/dev/null || {
        [[ -f "${output_file}" ]] && sed -n '1,200p' "${output_file}"
        echo "tmux-shell: session ended" >&2
        rm -f "${cmd_file}" "${output_file}" "${started_file}"
        exit 1
    }
    if [[ ! -f "${started_file}" ]]; then
        waited=$((waited + 1))
        if (( waited >= grace )); then
            if (( resent == 0 )); then
                tmux send-keys -t "=${SESSION}:" C-u 2>/dev/null
                tmux send-keys -t "=${SESSION}:" "${runline}" Enter
                resent=1
                waited=0
            else
                echo "tmux-shell: command did not execute; resetting session" >&2
                tmux kill-session -t "=${SESSION}" 2>/dev/null
                rm -f "${cmd_file}" "${output_file}" "${started_file}"
                exit 1
            fi
        fi
    fi
    sleep 0.2
done

code="$(sed -n '1p' "${rc_file}" 2>/dev/null || echo 1)"
[[ -f "${output_file}" ]] && sed -n '1,100000p' "${output_file}"
rm -f "${cmd_file}" "${output_file}" "${rc_file}" "${started_file}"
exit "${code:-1}"
