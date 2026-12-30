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

# Refuse git that discards uncommitted changes, also after (, {, !, a reserved word such as then or do or the
# time keyword, behind wrappers such as env, nice or sudo with their options (sudo -Eu root), VAR=value or git's
# global options (-C <dir>), when git or a wrapper is named by a path or after one backslash (\git), and when a
# backslash-newline splits the command or a quoted value or $(...) spans lines.
# A shell word: plain characters, \-escapes, '...', "..." or $'...' strings, and $(...), $((...)) or `...`
# without nesting.
git_plain="[^[:space:];&|()\"'\`\\]"
git_quoted="'[^']*'|\"([^\"\\]|\\\\.)*\"|\\\$'([^'\\]|\\\\.)*'"
# shellcheck disable=SC2016 # $( and backticks are literal in the regex
git_subst='\$\(\(?[^()]*\)?\)|`([^`\]|\\.)*`'
git_unit="(${git_plain}|\\\\.|${git_quoted}|${git_subst})"
git_val="[[:space:]]+${git_unit}+"
# VAR=value, also VAR+=value and VAR[i]=value. env and sudo also take one quoted as a whole: env "PATH=$PATH" ...
git_name='[A-Za-z_][A-Za-z0-9_]*'
git_set="${git_name}(\[[^]]*\])?\+?=${git_unit}*"
git_qset="(\"${git_name}=([^\"\\]|\\\\.)*\"|'${git_name}=[^']*')${git_unit}*"
# A command starts a line or follows ; & |, or a ), } or ]] that then, elif, else, do or { follows.
git_start='(^|[;&|]|([)}]|]])[[:space:]]*((then|elif|else|do)([[:space:]]|\()|\{))[[:space:]]*'
# Before it may come (, {, !, coproc NAME before ( or {, a reserved word, fi, done or esac before then, elif, else
# or do, for NAME do, and the time keyword (-p, --). Reserved words match in any case, like the rest.
git_reserved='if|then|elif|else|do|while|until|coproc|(fi|done|esac)[[:space:]]+(then|elif|else|do)'
git_reserved+="|(for|select)[[:space:]]+${git_name}[[:space:]]+do|time([[:space:]]+(-p|--))*"
git_open="(([({!]|coproc[[:space:]]+${git_name}[[:space:]]*[({]|(${git_reserved})([[:space:]]|\())[[:space:]]*)*"
# A wrapper skips -option and VAR=value words. Its value options also take the next word: alone, at the end
# of a bundle of flags (env -iu FOO) or as a long name, abbreviated as getopt allows (env --uns FOO). They are
# env -u NAME and -C DIR (not -S, whose value is the command), exec -a NAME, nice -n N, and GNU time -f FORMAT
# and -o FILE.
git_opt="[[:space:]]+(-${git_unit}*|${git_set})"
git_env="env(${git_opt}|[[:space:]]+${git_qset}|[[:space:]]+(-[0iv]*[uC]|--[uc][a-z-]*)${git_val})*"
git_exec="exec(${git_opt}|[[:space:]]+-[cl]*a${git_val})*"
git_nice="nice(${git_opt}|[[:space:]]+(-n|--a[a-z-]*)${git_val})*"
git_time="time(${git_opt}|[[:space:]]+(-[apqvV]*[of]|--[of][a-z-]*)${git_val})*"
git_command="(command|nohup)(${git_opt})*"
# sudo (+Aa:BbC:c:D:Eeg:Hh::iKklNnPp:R:r:SsT:t:U:u:Vv in 1.9.15) skips only its own flags, so the user in
# sudo -u git reset is not the command. grep -i cannot tell -a, -h and -p, which take a value, from the flags
# -A, -H and -P, so both readings count. Long names by their shortest unambiguous prefix: flags such as
# --non-interactive or --preserve-env, and value options such as --user, --chdir or --prompt.
git_sudo_flag='[ABbEHiknPSsVv]'
git_sudo_val="-${git_sudo_flag}*[aCDghprtuRT]"
git_sudo_long_flag='--((as|b|e|he|li|no|pre|re|s|v)[a-z-]*|login)'
git_sudo_long_val='--(au|c|g|ho|login-|o|pro|ro|t|u)[a-z-]*'
git_sudo_word="-${git_sudo_flag}+|${git_sudo_val}${git_unit}+|--|--[a-z-]+=${git_unit}*|${git_sudo_long_flag}"
git_sudo_word+="|${git_set}|${git_qset}"
git_sudo="sudo([[:space:]]+(${git_sudo_word})|[[:space:]]+(${git_sudo_val}|${git_sudo_long_val})${git_val})*"
git_wrappers="${git_env}|${git_exec}|${git_nice}|${git_time}|${git_command}|${git_sudo}"
# A path or one backslash may come before a wrapper or git: /usr/bin/env, \time, \git.
git_path='\\?([^[:space:];&|()]*/)?'
git_wrap="((${git_path}(${git_wrappers})|${git_set})[[:space:]]+)*"
git_word="${git_path}git"
# git's global options -C, -c, --git-dir, --work-tree, --namespace, --config-env, --attr-source and
# --shallow-file take the next word (git 2.43 rejects abbreviations of them).
git_opts="([[:space:]]+(-[cC]|--(git-dir|work-tree|namespace|config-env|attr-source|shallow-file))${git_val}"
git_opts+="|[[:space:]]+(-[cC]|--)${git_unit}+|[[:space:]]+-[^[:space:];&|()cC-])*"
git_verb='[[:space:]]+((checkout|restore|reset|stash|clean)|switch([[:space:]]+[^[:space:];&|()]+)*[[:space:]]+(-f|--force|--discard-changes))([[:space:];&|)]|$)'
git_re="${git_start}${git_open}${git_wrap}${git_word}${git_opts}${git_verb}"
# Check the command as written (a comment ends at its newline), then as one line: every backslash-newline joined
# (bash joins them too, except in a comment, inside '...' or after an escaped backslash) and the other newlines
# turned into ;, so a quoted value or $(...) may span lines. The C locale and splitting on IFS keep this and grep
# fast on long commands. grep reads a here-string, not a pipe: grep -q stops reading at the first match, so on a
# long command printf would die of SIGPIPE and pipefail would turn the match into a pass.
git_text="${cmd}"$'\n'"$(
    LC_ALL=C; set -f; IFS=$'\n'
    # shellcheck disable=SC2206 # split on newlines on purpose; set -f stops globbing
    git_lines=(${cmd//$'\\\n'/})
    IFS=';'; printf '%s' "${git_lines[*]}"
)"
if LC_ALL=C grep -qiE "${git_re}" <<< "${git_text}"; then
    echo "tmux-shell: BLOCKED destructive git. Undo changes with targeted file edits." >&2
    exit 1
fi

# Never stop processes by name: other sessions run the same tools (NVBug 7083316, where a live scene was closed
# with pkill -f <scene>). Refuse pkill and killall where a command starts, as for git above, and kill fed by
# pgrep or pidof through a pipe (not ||). Here timeout [-k DURATION] [-s SIGNAL] DURATION is a wrapper too.
kill_timeout="timeout(${git_opt}|[[:space:]]+(-[v]*[ks]|--[ks][a-z-]*)${git_val})*${git_val}"
kill_wrap="((${git_path}(${git_wrappers}|${kill_timeout})|${git_set})[[:space:]]+)*"
kill_name_re="${git_start}${git_open}${kill_wrap}${git_path}(pkill|killall)([[:space:];&|)]|$)"
kill_name_re+='|(pgrep|pidof)[^;&|]*(\|[^;&|]+)*\|[[:space:]]*(xargs([[:space:]]+-[^[:space:];&|]+)*[[:space:]]+)?kill([[:space:];&|)]|$)'
# shellcheck disable=SC2016 # $( and backticks are literal in the regex
kill_name_re+='|(^|[^[:alnum:]_.-])kill[[:space:]][^;&|]*(\$\(|`)[[:space:]]*([^[:space:];&|()]*/)?(pgrep|pidof)([[:space:]]|$)'
if LC_ALL=C grep -qE "${kill_name_re}" <<< "${git_text}"; then
    echo "tmux-shell: BLOCKED stop by name. Stop a live scene with ./local-agent/bridge.sh stop <scene>, a run" \
        "with ./stop.sh <workflow>, and anything else you started with kill <pid>: other sessions run the same tools." >&2
    exit 1
fi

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
snapshot_receipt=""
bake_used=()
release_lock() {
    # The helper records completed snapshots, including one followed by a failing command.
    # A missing/skipped/failed snapshot leaves the user's request available for a retry.
    if [[ -f "${snapshot_receipt}" ]]; then
        for scene in "${bake_used[@]}"; do
            if grep -Fxq -- "$scene" "${snapshot_receipt}"; then
                mv -f "${bridge_dir}/${scene}.bake" "${bridge_dir}/${scene}.baked"
            fi
        done
    fi
    [[ -z "${env_file}" ]] || rm -f "${env_file}"
    [[ -z "${snapshot_receipt}" ]] || rm -f "${snapshot_receipt}"
    [[ -z "${claim_dir:-}" ]] || rmdir "${claim_dir}" 2>/dev/null || true
    rm -f "${lock_dir}/owner"
    rmdir "${lock_dir}" 2>/dev/null || true
}
trap release_lock EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Check authorizations under the same lock as execution, including queued shell calls.
# An edit request changes only the live stage (NVBug 7083316). While a live scene session that
# ./local-agent/bridge.sh started is open, refuse the bake steps (exporting the live stage and resolving its
# authoring facts) until `bridge.sh bake <scene> "<the user's words>"` has recorded that the user asked to bake,
# save or persist. A record covers one bake: once the snapshot helper succeeds, it becomes <scene>.baked, so
# an edit asked for after that bake stays live until the user asks again. bridge.sh start and stop clear both.
bake_re='(live_scene_edit\.py[^;&|]*[[:space:]]export-scene|authoring_info\.py[^;&|]*[[:space:]]snapshot)([[:space:];&|)]|$)'
if LC_ALL=C grep -qE "${bake_re}" <<< "${git_text}"; then
    bridge_dir="${REPO_ROOT}/.run/local-agent-bridge"
    for pid_path in "${bridge_dir}"/*.pid; do
        [[ -s "${pid_path}" ]] || continue
        scene="${pid_path##*/}"
        scene="${scene%.pid}"
        live_pid=""
        read -r live_pid < "${pid_path}" || true
        if [[ ! "${live_pid}" =~ ^[0-9]+$ ]] || ! kill -0 "${live_pid}" 2>/dev/null; then
            continue
        fi
        if [[ -s "${bridge_dir}/${scene}.bake" ]]; then
            bake_used+=("${scene}")
            continue
        fi
        if [[ -s "${bridge_dir}/${scene}.baked" ]]; then
            echo "tmux-shell: BLOCKED bake: scene ${scene} is open live and its last bake request was used by the" \
                "snapshot already taken. Edits made since then stay live: report the live result and wait. Only" \
                "when the user's own message asks again to bake, save or persist, run ./local-agent/bridge.sh" \
                "bake ${scene} \"<their words>\" first." >&2
            exit 1
        fi
        echo "tmux-shell: BLOCKED bake: scene ${scene} is open live and the user has not asked to bake, save or" \
            "persist. An edit request changes only the live stage: report the live result and wait. Only when the" \
            "user's own message asks to bake, save or persist, run ./local-agent/bridge.sh bake ${scene}" \
            "\"<their words>\" first. A request recorded before the session was stopped or restarted ended with that" \
            "session: if this turn's message asks for the bake, repeat the live edits and record it again." >&2
        exit 1
    done
fi

command -v tmux >/dev/null 2>&1 || { echo "tmux-shell: install tmux" >&2; exit 127; }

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
snapshot_receipt="${RUNDIR}/snapshot.${id}"
printf '%s\n' "${cmd}" > "${cmd_file}"
: > "${output_file}"

# After Ctrl-C, bash can drop the first character typed next. Typed out in full, the line then ran as "xport
# I4H_BAKE_SNAPSHOT_RECEIPT=...; ...": the bake succeeded without its receipt, so the user's one request stayed
# open for a second bake (NVBug 7083316). Type one short line after spare spaces: it runs whole or not at all, and
# a line that did not start is typed again below.
run_file="${RUNDIR}/run.${id}.sh"
claim_dir="${RUNDIR}/claim.${id}"
{
    # A slow pane may read both the first line and the one typed again: only the first that starts runs the command.
    printf 'if mkdir %q 2>/dev/null; then\n' "${claim_dir}"
    printf 'export I4H_BAKE_SNAPSHOT_RECEIPT=%q\n' "${snapshot_receipt}"
    # The user's message this command answers, for bridge.sh; the pane outlives the call, so it is set each time;
    # "none" names no message, so it allows nothing, whatever another conversation has said.
    printf 'export I4H_USER_MESSAGE=%q\n' "${I4H_USER_MESSAGE:-none}"
    printf 'touch %q\n' "${started_file}"
    printf '{ source %q ; } > %q 2>&1\n' "${cmd_file}" "${output_file}"
    # shellcheck disable=SC2016 # $? is for the pane's shell
    printf 'echo $? > %q; unset I4H_BAKE_SNAPSHOT_RECEIPT I4H_USER_MESSAGE\nfi\n' "${rc_file}"
} > "${run_file}"
runline="   source $(printf '%q' "${run_file}")"
tmux send-keys -t "=${SESSION}:" "${runline}" Enter

grace="${I4H_TMUX_START_GRACE:-25}"
waited=0
resent=0
while [[ ! -s "${rc_file}" ]]; do
    tmux has-session -t "=${SESSION}" 2>/dev/null || {
        [[ -f "${output_file}" ]] && sed -n '1,200p' "${output_file}"
        echo "tmux-shell: session ended" >&2
        rm -f "${cmd_file}" "${run_file}" "${output_file}" "${started_file}"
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
                rm -f "${cmd_file}" "${run_file}" "${output_file}" "${started_file}"
                exit 1
            fi
        fi
    fi
    sleep 0.2
done

code="$(sed -n '1p' "${rc_file}" 2>/dev/null || echo 1)"
[[ -f "${output_file}" ]] && sed -n '1,100000p' "${output_file}"
rm -f "${cmd_file}" "${run_file}" "${output_file}" "${rc_file}" "${started_file}"
exit "${code:-1}"
