#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Manage one detached live scene session for Local Agent: the scene as an
# IsaacLab-Arena environment in a Kit window, holding still with its timeline
# paused, with Isaac Sim's Python server open for scripts/live_scene_edit.py.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE_DIR="$ROOT/.run/local-agent-bridge"
PORT=8226
STARTUP_TIMEOUT="${I4H_AGENT_BRIDGE_TIMEOUT:-900}"
mkdir -p "$STATE_DIR"

usage() {
    echo "usage: ./local-agent/bridge.sh start <scene> [run-dir] [-- run.sh-options...]" >&2
    echo "       ./local-agent/bridge.sh <status|stop|rundir> <scene>" >&2
    echo "       ./local-agent/bridge.sh bake <scene> \"<the user's words asking to bake, save or persist>\"" >&2
}

validate_workflow() {
    [[ "$1" =~ ^[A-Za-z0-9_.-]+$ ]] || {
        echo "bridge: invalid scene id '$1'" >&2
        exit 2
    }
}

pid_file() { printf '%s/%s.pid\n' "$STATE_DIR" "$1"; }
run_file() { printf '%s/%s.run-dir\n' "$STATE_DIR" "$1"; }
# Present while the model has quoted the user asking to bake, save or persist this session's live edits; the
# Local Agent's shell adapter refuses the bake steps of an open live session without it and, once a snapshot
# step has succeeded, renames it to <scene>.baked so the next bake needs a new request (NVBug 7083316).
bake_file() { printf '%s/%s.bake\n' "$STATE_DIR" "$1"; }
# Present once a stop was refused because the recorded bake had not been taken; the next stop goes ahead.
stop_asked_file() { printf '%s/%s.stop-asked\n' "$STATE_DIR" "$1"; }
# The user message whose stop request the scene's last stop answered.
stopped_file() { printf '%s/%s.stop-message\n' "$STATE_DIR" "$1"; }
apply_file() { printf '%s/%s.apply\n' "$STATE_DIR" "$1"; }
applied_file() { printf '%s/%s.applied\n' "$STATE_DIR" "$1"; }
baked_file() { printf '%s/%s.baked\n' "$STATE_DIR" "$1"; }
# The user message (as the plugin numbered it) that authorized the scene's newest bake.
spent_file() { printf '%s/%s.bake-spent\n' "$STATE_DIR" "$1"; }
message_file() { printf '%s/%s.bake-message\n' "$STATE_DIR" "$1"; }
# The run directory of the scene's newest bake while no verify-bake has finished for it. verify-bake runs in the
# reopened session, which is a session of its own, so the start after that one no longer finds the bake as the
# previous run directory (NVBug 7184853).
unverified_file() { printf '%s/%s.unverified-bake\n' "$STATE_DIR" "$1"; }
has_bake() { [[ -n "$1" && -f "$1/live_scene.json" && -f "$1/bake_request.txt" ]]; }
# Why the bake in run directory $1 is not verified yet, or nothing once verify-bake has finished there. A report
# whose visual_checks is still "pending" was written before the camera captures and is left so when verify-bake
# --check stopped while capturing, so its visual comparison never ran (NVBug 7184853).
bake_unverified() {
    local report="$1/verify_bake.json"
    [[ -f "$report" ]] || { echo "is not verified"; return; }
    python3 - "$report" <<'PYCODE'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        report = json.load(handle)
except (OSError, ValueError):
    print("has an unreadable verify_bake.json")
else:
    if not isinstance(report, dict):
        print("has an unreadable verify_bake.json")
    elif report.get("visual_checks") == "pending":
        print("is not verified (its verify-bake --check stopped before the camera comparison finished)")
    elif report.get("verified") is not True:
        print("is not verified (bounds and fresh camera MATCH verdicts are required; inspect verify_bake.json)")
PYCODE
}

port_ready() {
    PYTHONPATH="$ROOT/common${PYTHONPATH:+:$PYTHONPATH}" python3 - "$PORT" "${1:-}" <<'PYCODE'
import sys
from i4h_common.port_lease import listener_inodes, listener_owned

try:
    ready = listener_owned(int(sys.argv[1]), int(sys.argv[2])) if sys.argv[2] else bool(listener_inodes(int(sys.argv[1])))
except RuntimeError as error:
    print(f"bridge: {error}", file=sys.stderr)
    raise SystemExit(2)
raise SystemExit(0 if ready else 1)
PYCODE
}

managed_pid() {
    local file
    file="$(pid_file "$1")"
    [[ -s "$file" ]] || return 1
    cat "$file"
}

default_run_dir() {
    local workflow="$1" base candidate suffix
    base="$ROOT/runs/$workflow/$(date +%Y%m%d_%H%M%S)"
    candidate="$base"
    suffix=2
    while [[ -e "$candidate" ]]; do
        candidate="${base}_$(printf '%02d' "$suffix")"
        suffix=$((suffix + 1))
    done
    printf '%s\n' "$candidate"
}

remote() {
    local client pinned
    # third_party/setup.sh names the pinned checkout; an upgrade leaves older IsaacSim-* checkouts beside it.
    pinned="$(sed -n 's/^ISAACSIM_SKILLS_DIR="\([^"/]*\)"$/\1/p' "$ROOT/third_party/setup.sh" 2>/dev/null || true)"
    client="$ROOT/third_party/$pinned/skills/isaac-sim-remote/scripts/isaacsim_send.py"
    if [[ -z "$pinned" || ! -f "$client" ]]; then
        client="$(ls "$ROOT"/third_party/IsaacSim-*/skills/isaac-sim-remote/scripts/isaacsim_send.py 2>/dev/null | head -1)"
    fi
    [[ -n "$client" ]] || { echo "bridge: no pinned Isaac Sim remote client; run ./setup.sh" >&2; return 1; }
    python3 "$client" --raw --timeout 10 "$1"
}

env_ready() {
    remote "from i4h_arena.ui.live import current_env; print(current_env() is not None)" 2>/dev/null \
        | grep -q '"output": "True'
}

start_bridge() {
    local workflow="$1" requested_run_dir="${2:-}" pid run_dir log deadline bridge_lock readiness previous unverified
    local bake_dir
    shift 2 || shift $#
    validate_workflow "$workflow"
    exec {bridge_lock}>"$STATE_DIR/$workflow.start.lock"
    flock -n "$bridge_lock" || { echo "bridge: $workflow startup already in progress" >&2; exit 1; }
    if pid="$(managed_pid "$workflow")" && kill -0 "$pid" 2>/dev/null; then
        echo "bridge: $workflow already managed by pid $pid; it still shows the session's live scene. To reopen the" \
            "scene from its sources, run ./local-agent/bridge.sh stop $workflow first" >&2
        exit 1
    fi
    # A new session starts live-only, whatever an earlier session was allowed to bake.
    rm -f "$(bake_file "$workflow")" "$(baked_file "$workflow")" "$(stop_asked_file "$workflow")"
    readiness=0
    port_ready || readiness=$?
    if [[ "$readiness" == 2 ]]; then exit 1; fi
    if [[ "$readiness" == 0 ]]; then
        echo "bridge: port $PORT is already in use by an unmanaged session" >&2
        exit 1
    fi

    if [[ -n "$requested_run_dir" ]]; then
        run_dir="$(realpath -m "$requested_run_dir")"
        case "$run_dir" in
            "$ROOT/runs/$workflow"/*) ;;
            *) echo "bridge: run directory must be under $ROOT/runs/$workflow/" >&2; exit 2 ;;
        esac
    else
        run_dir="$(default_run_dir "$workflow")"
    fi
    mkdir -p "$run_dir"
    log="$run_dir/local-agent-live.log"
    previous="$(cat "$(run_file "$workflow")" 2>/dev/null || true)"
    # The bake to verify: the previous session's when it baked, else the one an earlier start kept.
    if has_bake "$previous"; then
        bake_dir="$previous"
        echo "$bake_dir" > "$(unverified_file "$workflow")"
    else
        bake_dir="$(cat "$(unverified_file "$workflow")" 2>/dev/null || true)"
    fi
    echo "$run_dir" > "$(run_file "$workflow")"
    # A grant to apply the last snapshot stays valid until this launch, so a start that fails before it loses nothing.
    # The message whose bake was applied stays used up in the new session, and an older export is no bake of this one.
    [[ ! -s "$(applied_file "$workflow")" ]] || cp -f "$(message_file "$workflow")" "$(spent_file "$workflow")" 2>/dev/null || true
    rm -f "$(apply_file "$workflow")" "$(applied_file "$workflow")" "$STATE_DIR/$workflow.export"
    # run.sh --live holds the robot still, keeps the episode as long as the session so a
    # reset never undoes an edit, and opens Isaac Sim's Python server.
    setsid "$ROOT/run.sh" "$workflow" --live --run-dir "$run_dir" "$@" >"$log" 2>&1 {bridge_lock}>&- &
    pid=$!
    echo "$pid" > "$(pid_file "$workflow")"
    echo "[bridge] launching scene=$workflow pid=$pid"
    echo "RUN_DIR=$run_dir"

    deadline=$((SECONDS + STARTUP_TIMEOUT))
    while ((SECONDS < deadline)); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "[bridge] FAILED before ready; see $log" >&2
            tail -80 "$log" >&2 || true
            rm -f "$(pid_file "$workflow")"
            exit 1
        fi
        # Without a GPU device Kit opens a dialog and waits for a click that never comes, so the start only ended at
        # the timeout, 15 minutes later, and the agent tried setup.sh and more starts (NVBug 7083316, DGX Spark).
        if grep -qF "Failed to create any GPU devices" "$log"; then
            echo "[bridge] FAILED: Isaac Sim could not create a GPU device; see $log" >&2
            grep -E "cudaErrorMemoryAllocation|Free Memory:" "$log" | tail -2 >&2 || true
            echo "[bridge] Usually the GPU's memory is full, often because the local model server shares the GPU. The" \
                "scene and the environments are fine: do not run setup.sh or edit sources, and another start fails the" \
                "same way until memory is free. Tell the user that no live session could start and why, and that" \
                "local-agent/README.md (Requirements) lists the settings that use less GPU memory." >&2
            stop_bridge "$workflow" || true
            exit 1
        fi
        readiness=0
        port_ready "$pid" || readiness=$?
        if [[ "$readiness" == 2 ]]; then
            stop_bridge "$workflow" || true
            exit 1
        fi
        if [[ "$readiness" == 0 ]] && env_ready; then
            # Paused, Isaac Lab stops stepping physics but keeps the window and
            # the Python server running, so an edit lands on a still scene.
            # Preserve failed responses and require a complete acknowledgement before announcing READY.
            local prepared preparation_status
            preparation_status=0
            prepared="$(remote "from i4h_arena.authoring_joints import prepare_live_authoring; prepare_live_authoring(); print('I4H_AUTHORING_READY')" 2>&1)" || preparation_status=$?
            printf '%s\n' "$prepared" > "$run_dir/authoring_ready.json"
            if [[ "$preparation_status" != 0 ]] || ! python3 -c '
import json, sys
response = json.load(sys.stdin)
sys.exit(0 if response.get("status") == "ok" and response.get("output", "").strip() == "I4H_AUTHORING_READY" else 1)
' <<< "$prepared"; then
                echo "[bridge] FAILED preparing paused initial state; see $run_dir/authoring_ready.json" >&2
                stop_bridge "$workflow" || true
                return 1
            fi
            echo "[bridge] READY — 127.0.0.1:$PORT (timeline paused)"
            echo "[bridge] follow skills/i4h-workflow-scene-edit: one live_scene_edit.py operation per edit, check what" \
                "it shows with capture-camera --check '<rubric>', bake only when the user asks (bridge.sh bake)"
            # NVBug 7184853: the reopen after a bake is where the baked scene is compared with the live one.
            # It is named at every start until a verify-bake has finished for it.
            if [[ "$bake_dir" != "$run_dir" ]] && has_bake "$bake_dir" \
                && unverified="$(bake_unverified "$bake_dir")" && [[ -n "$unverified" ]]; then
                echo "[bridge] the bake in $bake_dir $unverified: run arena/.venv/bin/python" \
                    "scripts/live_scene_edit.py verify-bake --workflow $workflow --snapshot $bake_dir/live_scene.json" \
                    "--check 'Does the reopened scene show the same objects in the same places as the live one?'"
            else
                rm -f "$(unverified_file "$workflow")"
            fi
            return
        fi
        sleep 2
    done

    echo "[bridge] FAILED: readiness timed out after ${STARTUP_TIMEOUT}s; see $log" >&2
    stop_bridge "$workflow" || true
    exit 1
}

# The commands that take a recorded bake, for the messages of bake and stop.
bake_steps() {
    local workflow="$1" run_dir="$2"
    echo "arena/.venv/bin/python scripts/live_scene_edit.py export-scene --workflow $workflow" \
        "--root-path /World/envs/env_0 --output-path $run_dir/live_scene.json &&" \
        "arena/.venv/bin/python scripts/authoring_info.py snapshot $workflow $run_dir/live_scene.json"
}

# The Local Agent recorded a bake and then stopped the session without taking it, three times in one turn, so every
# live edit the user asked to keep was lost (NVBug 7184853, WF-AI-004). The adapter renames the request once a
# snapshot succeeds, so one still here was not taken: refuse the first stop and say what is missing.
check_bake_taken() {
    local workflow="$1" pid run_dir otherwise
    [[ "${I4H_LOCAL_AGENT:-}" == "1" && -s "$(bake_file "$workflow")" && ! -e "$(stop_asked_file "$workflow")" ]] || return 0
    pid="$(managed_pid "$workflow")" && kill -0 "$pid" 2>/dev/null || return 0
    run_dir="$(cat "$(run_file "$workflow")" 2>/dev/null || true)"
    : > "$(stop_asked_file "$workflow")"
    otherwise="repeat this stop: it will run, and report that the edits were discarded."
    [[ ! -s "$STATE_DIR/user-message.txt" || -n "$(stop_request)" ]] ||
        otherwise="leave the session running and tell the user what failed."
    echo "bridge: $workflow was not stopped: the user asked to bake and nothing is saved yet. A stop now loses every" \
        "live edit. Run $(bake_steps "$workflow" "${run_dir:-<run dir>}"). If the bake cannot be done," \
        "$otherwise" >&2
    return 1
}

status_bridge() {
    local workflow="$1" pid
    validate_workflow "$workflow"
    if pid="$(managed_pid "$workflow")" && kill -0 "$pid" 2>/dev/null && port_ready "$pid" && env_ready; then
        echo "bridge: ready scene=$workflow pid=$pid port=$PORT"
        return
    fi
    echo "bridge: not ready scene=$workflow"
    return 1
}

# What the user's message of this turn says about the live session: "stop" when a clause of its own asks to stop it,
# "reopen" when it also asks to open the scene again, or nothing. "Stop near the table", "until I say stop", "stop the
# robot", "Can I stop now?" and any wish to keep it running ask for no stop; a user can always say "Stop." next.
stop_request() {
    python3 - "$STATE_DIR/user-message.txt" <<'PY'
import re
import sys

SESSION = (
    r"(?:it|all|everything|(?:the |this |my )?(?:live |isaac |current |managed )*"
    r"(?:bridge|session|simulator|simulation|sim|scene|app|workflow))"
)
LEAD = (
    r"(?:(?:please|now|just|also|finally|ok(?:ay)?|then|and|afterwards|go ahead|let'?s|(?:can|could|would|will) you|"
    r"(?:i want|i'd like|i would like)(?: you)? to|you (?:can|may|should)) )*"
)
STOP = re.compile(
    rf"^{LEAD}(?:(?:stop|exit|quit)(?: {SESSION})?|(?:close|end|finish|kill|reset|restart|shut ?down) {SESSION}|"
    r"start over|(?:discard|drop|throw away) (?:it|all|everything|(?:the |my |these |those |all )*(?:live |unsaved )*(?:edits|changes)))"
    r"(?: (?:now|here|please|again|cleanly))*(?= (?:when|once|after|afterwards|as soon|at the end|without|for)\b|$)"
)
KEEP = re.compile(r"\b(?:leave|keep)\b[^.!?\n]*\b(?:running|open|alive|up)\b")
REOPEN = re.compile(r"\b(?:re-?open|restart|start (?:it |the \w+ )?again|fresh (?:\w+ )?(?:process|session|simulator))\b")
text = open(sys.argv[1], encoding="utf-8").read().lower().replace("\u2019", "'")
text = re.sub(r"[ \t]+", " ", re.sub(r'["`\\\u201c\u201d]', "", text))
NEGATION = re.compile(r"\b(?:not|never|dont|without|avoid|no (?:need|reason|point))\b|n't\b")
TOUCHES = re.compile(r"\b(?:stop|stopping|quit|exit|close|closing|shut|kill|end)\b")
asked, reopen = False, False
for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
    if sentence.endswith("?") and not re.match(
        r"(?:please )?(?:can|could|would|will) you\b(?!.*\b(?:tell|explain|show|describe|say|know|advise|whether|or keep|if (?:i|we))\b)",
        sentence,
    ):
        continue
    refused = False  # "Don't stop and restart it", "Do not save, stop or restart": the negation reaches over the list
    parts = re.split(r"([.!?;:,]|\b(?:and|but|then|or)\b)", sentence)
    for at, part in enumerate(parts):
        if re.fullmatch(r"[.!?;:]|but|then", part) or (part == "," and "or" not in parts[at:]):
            refused = False
        refused = refused or bool(NEGATION.search(part)) and not STOP.search(part.strip(" -*"))
        if refused and TOUCHES.search(part):
            sys.exit(0)  # a wish not to stop outweighs the rest of the message
        if not refused:
            asked = asked or bool(STOP.search(part.strip(" -*")))
            reopen = reopen or bool(REOPEN.search(part))
if asked and reopen:
    print("reopen")
elif asked and not KEEP.search(text):
    print("stop")
PY
}

# Whether the session holds live edits newer than its snapshot (or than its start, without one).
unsaved_edits() {
    local workflow="$1" since="$STATE_DIR/$1.export"  # the export's receipt, whatever the snapshot is called
    [[ -f "$since" ]] || since="$(cat "$(run_file "$workflow")" 2>/dev/null || true)/live_scene.json"
    if [[ ! -s "$(baked_file "$workflow")" ]]; then
        since="$(pid_file "$workflow")"
    elif [[ ! -f "$since" ]]; then
        return 1
    fi
    [[ "$STATE_DIR/live_edit.stamp" -nt "$since" ]]
}

# WF-AI-078 (NVBug 7184853): the user said to leave the bridge running, the agent stopped it at the end of the turn, and
# every unsaved edit was gone. The next turn baked the empty scene that was left. agent-guidance.md asks to leave the
# session running until the user says stop, so a Local Agent stop needs that when it would lose edits. One request is
# answered by one stop: the edits made after the reopen, and the reopened scene once verified, are kept.
check_stop_asked() {
    local workflow="$1" pid asked bake_dir answered=""
    [[ "${I4H_LOCAL_AGENT:-}" == "1" && -s "$STATE_DIR/user-message.txt" ]] || return 0
    pid="$(managed_pid "$workflow")" && kill -0 "$pid" 2>/dev/null || return 0
    asked="$(stop_request)" || return 0
    if [[ -s "$(stopped_file "$workflow")" ]] && cmp -s "$STATE_DIR/user-message.id" "$(stopped_file "$workflow")"; then
        answered=1
    fi
    if [[ -z "$asked" || -n "$answered" ]] && unsaved_edits "$workflow"; then
        echo "bridge: $workflow was not stopped: it holds live edits that are not saved, and the user did not ask to stop" \
            "now, so a stop would lose them. Leave the session running and say so in your reply; the user can go on" \
            "editing, save, or say stop in the next message." >&2
        return 1
    fi
    bake_dir="$(cat "$(unverified_file "$workflow")" 2>/dev/null || true)"
    if [[ "$asked" != stop && -n "$answered" ]] && has_bake "$bake_dir" && [[ -z "$(bake_unverified "$bake_dir")" ]]; then
        echo "bridge: $workflow was not stopped: this is the scene the user asked to reopen, and its bake is verified. Leave" \
            "it running and say so in your reply." >&2
        return 1
    fi
}

stop_bridge() {
    local workflow="$1" pid baked="" run_dir
    validate_workflow "$workflow"
    if ! pid="$(managed_pid "$workflow")" || ! kill -0 "$pid" 2>/dev/null; then
        # A repeated stop keeps the grant the first one left for the snapshot already taken (below).
        rm -f "$(pid_file "$workflow")" "$(bake_file "$workflow")" "$(baked_file "$workflow")"
        echo "bridge: no managed session for $workflow"
        return
    fi
    # run.sh stops the simulator on SIGTERM and kills it if it has not exited after 20 s.
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 45); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then
        echo "bridge: $workflow did not stop cleanly (pid $pid)" >&2
        return 1
    fi
    [[ -s "$(bake_file "$workflow")" || -s "$(baked_file "$workflow")" ]] && baked=1
    # The snapshot's apply grant outlives the stop: the sources are patched and tested between this stop and the
    # reopen (below). The next start clears it, so it never reaches a later session.
    if [[ "${I4H_LOCAL_AGENT:-}" == "1" && -s "$(bake_file "$workflow")" ]]; then
        echo "bridge: the bake the user asked for was not taken: the live edits of $workflow are discarded and its sources" \
            "are unchanged"
    fi
    rm -f "$(pid_file "$workflow")" "$(bake_file "$workflow")" "$(baked_file "$workflow")" "$(stop_asked_file "$workflow")"
    cp -f "$STATE_DIR/user-message.id" "$(stopped_file "$workflow")" 2>/dev/null || true
    echo "bridge: stopped scene=$workflow"
    run_dir="$(cat "$(run_file "$workflow")" 2>/dev/null || true)"
    if [[ -s "$(apply_file "$workflow")" ]]; then
        echo "bridge: the bake of $workflow is not applied yet: run arena/.venv/bin/python" \
            "scripts/apply_authored_snapshot.py $workflow ${run_dir:-<run dir>}/live_scene.json before the reopen" \
            "(its grant lasts until the next start)"
    fi
    if [[ -n "$baked" && -n "$run_dir" && -f "$run_dir/live_scene.json" ]]; then
        echo "bridge: baked session; once its sources are edited and tested, reopen once with" \
            "./local-agent/bridge.sh start $workflow and run arena/.venv/bin/python scripts/live_scene_edit.py" \
            "verify-bake --workflow $workflow --snapshot $run_dir/live_scene.json --check 'Does the reopened scene show the same objects in the same places as the live one?'"
    fi
}

# Whether the words are one or more whole sentences of the user's message of this turn, which the Local Agent's
# plugin keeps in $STATE_DIR/user-message.txt (NVBug 7083316). The same rule as the plugin's userAskedThis.
user_words() {
    python3 - "$1" "$STATE_DIR/user-message.txt" <<'PY'
import re
import sys

def unescape(text):
    text = re.sub(r"\\([\"'`\\])", r"\1", text)
    return text.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")


def normalize(text):
    return re.sub(r"\s+", " ", re.sub(r'["`]', "", unescape(text).lower())).strip()


NEGATED = re.compile(r"(?:\b(?:do|does|did)n'?t|\b(?:do|does|did) not|\bnot|\bnever|\bno need to|\bwithout)\s*$")

try:
    message = open(sys.argv[2], encoding="utf-8").read()
except OSError:
    sys.exit(1)
asked = re.sub(r"^[\s.,;:!?]+|[\s,;:]+$", "", normalize(sys.argv[1])).rstrip(".!?")
question = sys.argv[1].strip().rstrip("\"'").endswith("?")


def same(words):
    """The user's words, their question mark included: "Save it?" is no "Save it."."""
    return words.rstrip(".!?") == asked and (question or not words.endswith("?"))


raw = unescape(message).strip()
for body in [raw, raw[1:-1]] if len(raw) > 1 and raw[0] == raw[-1] == '"' else [raw]:
    for match in re.finditer(r'"([^"]+)"', body):
        if not NEGATED.search(body[: match.start()].lower().rstrip()) and same(normalize(match.group(1))):
            sys.exit(0)
parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", normalize(message)) if part.strip()]
for first in range(len(parts)):
    span = ""
    for last in range(first, len(parts)):
        span = f"{span} {parts[last]}" if span else parts[last]
        if asked and same(span):
            sys.exit(0)
sys.exit(1)
PY
}

# Whether the words ask to save the scene: a request, not a question, a refusal or a wish to save something else
# ("Do not bake or save it.", "Should we save it?", "Save a screenshot."; NVBug 7083316). The same rule as the
# plugin's asksToPersist; local-agent/opencode-plugin/bake-requests.json holds the cases both are tested with.
# With "message" as second argument: whether the whole message still asks for it, because its last word on saving is
# no refusal ("Save it in your notes. Do not bake the scene.").
asks_to_persist() {
    python3 - "$1" "${2:-}" <<'PY'
import re
import sys

VERB = r"(?:bake|baked|baking|save|saved|saving|persist|persisted|persisting)"
OTHER = (
    r"(?:screen ?shots?|images?|pictures?|photos?|captures?|videos?|recordings?|logs?|reports?|frames?|renders?|"
    r"episodes?|datasets?|demos?|checkpoints?|time|memory|space|energy|nothing)"
)
PREPOSITION = r"(?:in|into|to|onto|from|of|for|with|on|at|under|by|before|after|while|when|once)"
QUESTION = re.compile(r"^(?:should|shall|did|does|is|are|was|were|has|how|why|what|which|who|(?:do|have) (?:we|i|you|they))\b")
POLITE = re.compile(
    r"^(?:please )?(?:can|could|would|will) you\b(?!.*\b(?:tell|explain|show|describe|say|know|advise|whether|or keep|if (?:i|we))\b)"
)
REFUSED = re.compile(
    r"\b(?:not|never|no|without|neither|nor|avoid|skip|instead of|rather than|unless|until|whether|ask|wait|confirm|"
    r"hold off|changed my mind|never ?mind|explain|describe|tell me|show me|i'll|i (?:will|can|may|might|could))\b|n't\b|"
    r"\b(?:dont|cannot)\b|\b(?:stop|pause|hold)\b.*\bbefore\b"
)
KEEPS_FILES = re.compile(
    r"\blive[- ]only\b|\b(?:only|just) live\b|"
    r"\b(?:not|never|don't|without) (?:chang|edit|modify|touch|writ)\w* (?:any |the |any of the )?"
    r"(?:files?|sources?|code|anything|to disk)\b|"
    r"\b(?:leave|keep) (?:the |this |that |my |all )*(?:scene |source )?(?:files?|sources?|code) "
    r"(?:unchanged|untouched|alone|as (?:it|they) (?:is|are))\b|"
    r"\bnothing\b[^.!?\n]*\b(?:written|saved|baked|changed on disk)\b"
)
NOUN = re.compile(r"\b(?:the|a|an|this|that|last|first|second|next|each|every|another) $")
TO_NOTES = re.compile(
    r"^[^,;]*\b(?:in|into|to|for) (?:the |your |my |a |this )?(?:\w+ )?"
    r"(?:notes?|report|log|summary|reply|answer|message|table of results)\b"
)
# What a later request has to name to take back an earlier refusal.
THE_SCENE = re.compile(
    r"^(?: (?:it|this|that|them|these|those|all|everything|now|then|again|please|here)\b|"
    r" (?:the |my |these |those |all |both )*(?:\w+ ){0,2}?(?:scene|edits?|changes?|workflow)\b|\W*$)"
)
DONE = re.compile(r"\b(?:the|a|an|my|our|this|that|last|previously|already|was|were|been|i|we|you|they) $")
ASKS = re.compile(rf"\b{VERB}\b")
# "before" after an article names a thing ("the before screenshot"), elsewhere it starts another part of the sentence
# "this before screenshot", "before and after viewport screenshots", but not "this before taking screenshots"
SHOTS = rf"(?= (?!(?:\w+ing|the|a|an|any|each|every|i|we|you|it)\b)(?:[\w'-]+ ){{0,3}}?{OTHER}\b)"
WORD = rf"(?:(?:copy|copies|set|pair|series|couple) of\b|(?:the|a|an|my|our) (?:before|after)\b|(?:this|that) (?:before|after){SHOTS}|(?!{PREPOSITION}\b)[\w'-]+)"
UNRELATED = re.compile(rf"^(?: {WORD}){{0,4}}? {OTHER}\b")

last_refuses = False
text = sys.argv[1].replace("\u2018", "'").replace("\u2019", "'")
text = re.sub(r"[ \t\r\f\v]+", " ", re.sub(r'["`\u201c\u201d\\]', "", text).lower())
for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
    sentence = re.sub(r"^[\s\-*+.,;:]+", "", sentence).strip()
    sentence = sentence.replace("go ahead and ", "go ahead ").replace("before-and-after", "before and after")
    sentence = re.sub(rf"\bbefore and after{SHOTS}", "both", sentence)
    polite = POLITE.search(sentence)
    if (sentence.endswith("?") and not polite) or QUESTION.search(sentence):
        continue
    if KEEPS_FILES.search(sentence):
        last_refuses = True
        continue
    negated = carried = False  # "do not move the cube or save it", "don't bake, save or persist it"
    for clause in re.split(r"[,;:]|\b(?=(?:but|then|and|or|nor)\b)", sentence):
        clause = clause.strip()
        joined = re.match(r"(?:or|nor)\b", clause)
        first = re.match(rf"(?:(?:and|or|nor) )?{VERB}\b", clause)
        for verb in ASKS.finditer(clause):
            refused = REFUSED.search(clause[: verb.start()]) or (negated and joined) or (carried and first)
            if NOUN.search(clause[: verb.start()]):
                continue
            after = clause[verb.end() :]
            unrelated = UNRELATED.search(after) or TO_NOTES.search(after)
            if refused:
                carried = True
                last_refuses = last_refuses if unrelated or verb[0] in ("baked", "saved", "persisted") else True
            elif not (verb[0] in ("baked", "saved", "persisted") and DONE.search(clause[: verb.start()])) and not (
                unrelated
            ):
                if sys.argv[2] != "message":
                    sys.exit(0)
                last_refuses = last_refuses and not THE_SCENE.search(after)
        if not joined:
            refuses = bool(REFUSED.search(clause))
            carried = carried and (refuses or bool(first))
            negated = refuses or (negated and not re.match(r"(?:but|then|and)\b", clause))
sys.exit(last_refuses if sys.argv[2] == "message" else 1)
PY
}

# Whether verify-bake found the scene's last applied bake different from the live scene. A check that is pending or
# failed to run is no such finding, and a report older than the last apply judged an earlier bake.
bake_failed() {
    local bake_dir
    bake_dir="$(cat "$(unverified_file "$1")" 2>/dev/null || true)"
    [[ -n "$bake_dir" ]] || bake_dir="$(cat "$(run_file "$1")" 2>/dev/null || true)"
    python3 - "$bake_dir/verify_bake.json" "$(applied_file "$1")" "$(spent_file "$1")" 2>/dev/null <<'PY'
import json
import sys
from pathlib import Path

report, *applied = map(Path, sys.argv[1:])
judged = report.stat().st_mtime_ns
newer = all(judged > path.stat().st_mtime_ns for path in applied if path.exists())
sys.exit(not (newer and json.loads(report.read_text(encoding="utf-8")).get("mismatch") is True))
PY
}

# Record that the user's own message asked to bake, save or persist the open session's live edits, so the
# Local Agent may export them once (NVBug 7083316). Under the Local Agent the words must be the user's own
# (user_words); for anyone they must ask for it (asks_to_persist). Kept in the run directory as bake_request.txt.
bake_bridge() {
    local workflow="$1" request="$2" pid run_dir message_id=""
    validate_workflow "$workflow"
    if ! pid="$(managed_pid "$workflow")" || ! kill -0 "$pid" 2>/dev/null; then
        echo "bridge: no managed session for $workflow; there is no live edit to bake" >&2
        exit 1
    fi
    if ! asks_to_persist "$request"; then
        echo "bridge: give the user's own words that ask to bake, save or persist; without them the edits stay live-only" >&2
        exit 2
    fi
    if [[ "${I4H_LOCAL_AGENT:-}" == "1" ]]; then
        if ! user_words "$request" || ! asks_to_persist "$(cat "$STATE_DIR/user-message.txt")" message; then
            echo "bridge: under the Local Agent the bake takes the user's own words from this turn's message, quoted whole" \
                "(one or more of its sentences), and no later sentence may refuse it; this does not hold here, so the edits stay live-only" >&2
            exit 2
        fi
        # One message asks for one bake: once its snapshot was applied, the same message cannot authorize another.
        message_id="$(cat "$STATE_DIR/user-message.id" 2>/dev/null || true)"
        # A bake that verify-bake found wrong may be repaired and saved again under the message that asked for it.
        if [[ -n "$message_id" ]] && ! bake_failed "$workflow" && {
            [[ "$(cat "$(spent_file "$workflow")" 2>/dev/null || true)" == "$message_id" ]] ||
                [[ -s "$(applied_file "$workflow")" \
                    && "$(cat "$(message_file "$workflow")" 2>/dev/null || true)" == "$message_id" ]]
        }; then
            echo "bridge: the bake this message asked for was already applied to $workflow; edits made since then stay" \
                "live until the user asks again. Report the live result and wait" >&2
            exit 2
        fi
        printf '%s\n' "$message_id" > "$(message_file "$workflow")"
    fi
    printf '%s\n' "$request" > "$(bake_file "$workflow")"
    rm -f "$(stop_asked_file "$workflow")"
    run_dir="$(cat "$(run_file "$workflow")" 2>/dev/null || true)"
    if [[ -n "$run_dir" && -d "$run_dir" ]]; then
        printf '%s\n' "$request" > "$run_dir/bake_request.txt"
    fi
    echo "bridge: bake authorized for scene=$workflow by: $request"
    echo "bridge: nothing is saved yet. With the session still open, run $(bake_steps "$workflow" "${run_dir:-<run dir>}")"
}

show_rundir() {
    local workflow="$1" file
    validate_workflow "$workflow"
    file="$(run_file "$workflow")"
    [[ -s "$file" ]] || {
        echo "bridge: no run directory recorded for $workflow" >&2
        exit 1
    }
    cat "$file"
}

command="${1:-}"
workflow="${2:-}"
[[ -n "$command" && -n "$workflow" ]] || {
    usage
    exit 2
}

case "$command" in
    start)
        run_dir_arg=""
        if [[ "$#" -ge 3 && "$3" != "--" ]]; then
            run_dir_arg="$3"
            shift 3
        else
            shift 2
        fi
        if [[ "${1:-}" == "--" ]]; then shift; fi
        start_bridge "$workflow" "$run_dir_arg" "$@"
        ;;
    status)
        [[ "$#" -eq 2 ]] || { usage; exit 2; }
        status_bridge "$workflow"
        ;;
    stop)
        [[ "$#" -eq 2 ]] || { usage; exit 2; }
        check_bake_taken "$workflow"
        check_stop_asked "$workflow"
        stop_bridge "$workflow"
        ;;
    rundir)
        [[ "$#" -eq 2 ]] || { usage; exit 2; }
        show_rundir "$workflow"
        ;;
    bake)
        [[ "$#" -eq 3 ]] || { usage; exit 2; }
        bake_bridge "$workflow" "$3"
        ;;
    *) usage; exit 2 ;;
esac
