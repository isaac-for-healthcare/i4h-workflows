#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

WORKFLOWS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CALLER_CWD="$PWD"  # a relative --run-dir means where the user typed it, as in run.sh and train.sh
cd "$WORKFLOWS_ROOT"
export I4H_WORKFLOWS="$WORKFLOWS_ROOT"

ENV_ID=scissor_pick_and_place
ENV_GIVEN=""
DRY_RUN=0
SKIP_MIMIC=0
SKIP_ANNOTATE=0
SKIP_REPLAY=0
SKIP_VIZ=0
HEADLESS=()
RUN_DIR=""
RECORD_EPISODES="${RECORD_EPISODES:-3}"
MIMIC_EPISODES="${MIMIC_EPISODES:-3}"
FINETUNE_STEPS="${FINETUNE_STEPS:-500}"
FINETUNE_BATCH_SIZE="${FINETUNE_BATCH_SIZE:-32}"
VALIDATE_EPISODES="${VALIDATE_EPISODES:-10}"

usage() {
  cat <<EOF
Usage: scripts/e2e/run.sh [options]

Runs setup -> policy record -> mimic -> annotate/filter -> replay -> convert ->
visualize -> finetune -> validate. The simulator stages run the workflow with
./run.sh: its policy mode under Arena's policy runner, against the policy
server of the workflow's checkpoint, and replay with Isaac Lab's replay_demos.py.

Options:
  --env ENV              workflow name: scissor_pick_and_place (default) or ultrasound_liver_scan
  --run-dir PATH         output directory (relative to the current directory)
  --dry-run              resolve and print every stage without executing it
  --skip-mimic           use policy recordings directly
  --skip-annotate        trust simulator success and skip VLM filtering
  --skip-replay          skip visual replay
  --skip-viz             skip the LeRobot HTML server
  --headless             record and replay without the interactive viewport
                         (checkpoint validation always runs headless)
  -h, --help

Environment:
  RECORD_EPISODES        policy episodes to record (default 3)
  MIMIC_EPISODES         mimic variants generated from the successful recordings (default 3)
  FINETUNE_STEPS         fine-tuning steps (default 500)
  FINETUNE_BATCH_SIZE    fine-tuning batch size (default 32)
  VALIDATE_EPISODES      episodes that validate the fine-tuned checkpoint (default 10)
EOF
}

fail() {
  echo "[e2e] $1" >&2
  usage >&2
  exit 2
}

# An option that takes a value must be followed by one, not by another option.
option_value() {
  local option="$1"
  shift
  if [ $# -eq 0 ] || [ -z "$1" ] || [[ "$1" == -* ]]; then
    fail "$option needs a value"
  fi
}

# The workflow is named once, by --env or by its bare name; naming a second one is an error.
set_env() {
  if [ -n "$ENV_GIVEN" ] && [ "$ENV_GIVEN" != "$1" ]; then
    fail "two workflows given ($ENV_GIVEN and $1); run the pipeline once per workflow"
  fi
  ENV_GIVEN="$1"
  ENV_ID="$1"
}

while (($#)); do
  case "$1" in
    --env) option_value "$@"; set_env "$2"; shift 2 ;;
    --env=*) option_value --env "${1#*=}"; set_env "${1#*=}"; shift ;;
    --run-dir) option_value "$@"; RUN_DIR="$2"; shift 2 ;;
    --run-dir=*) option_value --run-dir "${1#*=}"; RUN_DIR="${1#*=}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --skip-mimic) SKIP_MIMIC=1; shift ;;
    --skip-annotate) SKIP_ANNOTATE=1; shift ;;
    --skip-replay) SKIP_REPLAY=1; shift ;;
    --skip-viz) SKIP_VIZ=1; shift ;;
    --headless) HEADLESS=(--headless); shift ;;
    -h|--help) usage; exit 0 ;;
    -*) fail "unknown option: $1" ;;
    *) set_env "$1"; shift ;;
  esac
done

# The Local Agent may only pass skips granted by a user message. The plugin
# supplies these per invocation; a direct human CLI invocation is itself explicit.
SELECTED_SKIPS=()
for selection in "mimic:$SKIP_MIMIC" "annotate:$SKIP_ANNOTATE" "replay:$SKIP_REPLAY" "visualize:$SKIP_VIZ"; do
  if [[ "${selection#*:}" == 1 ]]; then
    selected="${selection%:*}"
    if [[ "${I4H_LOCAL_AGENT:-}" == 1 && " ${I4H_E2E_AUTHORIZED_SKIPS:-} " != *" $selected "* ]]; then
      fail "skip $selected requires explicit user authorization; no stages ran"
    fi
    SELECTED_SKIPS+=("$selected")
  fi
done

# Each workflow's scene and the policy task its policy mode serves
# (workflows/<specialty>/<workflow>.yaml).
case "$ENV_ID" in
  scissor_pick_and_place)
    SCENE=soarm_scissors
    TASK_ID=gr00t_n15/scissor_pick_and_place
    ;;
  ultrasound_liver_scan)
    SCENE=panda_phantom
    TASK_ID=openpi_pi0/ultrasound_liver_scan
    ;;
  *)
    echo "[e2e] $ENV_ID has no e2e pipeline; supported: scissor_pick_and_place, ultrasound_liver_scan" >&2
    exit 2
    ;;
esac
STACK="${TASK_ID%%/*}"

LIGHT=(env -u VIRTUAL_ENV uv run --project common --no-sync)
META_TEXT=$("${LIGHT[@]}" python - "$TASK_ID" "$SCENE" <<'PY'
import sys
from pathlib import Path

from i4h_common.manifest import load_scene_spec
from i4h_common.training import task_spec

spec = task_spec(sys.argv[1])
scene = load_scene_spec(Path("arena/i4h_arena/scenes/manifest") / f"{sys.argv[2]}.yaml")
# The annotate stage grades against the scene's visible success criterion when it
# declares one; the policy's language prompt may name no end state.
annotate = scene.annotate
prompt = " ".join((spec.prompt or spec.summary).split())
print(spec.embodiment)
print(prompt)
print("1" if spec.trainable else "0")
print((annotate and annotate.criterion) or prompt)
print(",".join(annotate.cameras) if annotate else "")
print(annotate.judge if annotate else "")
print((annotate and annotate.frames) or "")
print(annotate.state if annotate else "")
print((annotate and annotate.min_fraction) or "")
PY
)
readarray -t META <<<"$META_TEXT"

ROBOT="${META[0]}"
TASK_DESCRIPTION="${META[1]}"
TRAINABLE="${META[2]}"
ANNOTATE_CRITERION="${META[3]}"
ANNOTATE_CAMERAS="${META[4]:-}"
ANNOTATE_JUDGE="${META[5]:-}"
ANNOTATE_FRAMES="${META[6]:-}"
ANNOTATE_STATE="${META[7]:-}"
ANNOTATE_MIN_FRACTION="${META[8]:-}"
ANNOTATE_ARGS=(--task "$ANNOTATE_CRITERION")
[ -z "$ANNOTATE_CAMERAS" ] || ANNOTATE_ARGS+=(--camera "$ANNOTATE_CAMERAS")
[ -z "$ANNOTATE_JUDGE" ] || ANNOTATE_ARGS+=(--judge "$ANNOTATE_JUDGE")
[ -z "$ANNOTATE_FRAMES" ] || ANNOTATE_ARGS+=(--frames "$ANNOTATE_FRAMES")
[ -z "$ANNOTATE_STATE" ] || ANNOTATE_ARGS+=(--state "$ANNOTATE_STATE")
[ -z "$ANNOTATE_MIN_FRACTION" ] || ANNOTATE_ARGS+=(--min-fraction "$ANNOTATE_MIN_FRACTION")
ANNOTATE_STATE_NOTE=""
[ -z "$ANNOTATE_STATE" ] || ANNOTATE_STATE_NOTE=" state=\"$ANNOTATE_STATE\" min_fraction=${ANNOTATE_MIN_FRACTION:-default}"

if [ -n "$RUN_DIR" ]; then
  case "$RUN_DIR" in /*) ;; *) RUN_DIR="$CALLER_CWD/$RUN_DIR" ;; esac
else
  RUN_DIR="$WORKFLOWS_ROOT/runs/${ENV_ID}/$(date +%Y%m%d_%H%M%S)"
fi
DATA_DIR="$RUN_DIR/data"
LOG_DIR="$RUN_DIR/logs"
RECORDING="$DATA_DIR/recording.hdf5"
EXPANDED="$DATA_DIR/expanded.hdf5"
FILTERED="$DATA_DIR/filtered.hdf5"
DATASET="$RUN_DIR/lerobot/local/${ENV_ID}_e2e"
CHECKPOINTS="$RUN_DIR/checkpoints"
VERIFY_DIR="$RUN_DIR/validate"
VIZ_STATE="$RUN_DIR/viz-state"
VLLM_CONTAINER="${I4H_ANNOTATOR_VLLM_CONTAINER:-i4h-workflows-annotator-vllm}"
VLLM_OWNED=0
VIZ_STARTED=0
VIZ_HINTED=0

FACTS=""
CURRENT_STAGE=""
stage() {
  CURRENT_STAGE="$1"
  printf '\n========== %s ==========\n' "$1"
  if [[ -n "$FACTS" && "$1" != summary ]]; then
    python3 scripts/e2e/execution.py "$FACTS" stage "$1"
  fi
}
run() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  [ "$DRY_RUN" -eq 1 ] || "$@"
}
# Fail the stage unless at least one episode of the run in $1 succeeded. The 500-step smoke
# checkpoint wins about 40% of its episodes, so 3 episodes would all fail about 1 run in 5.
require_success() {
  printf '+ require a successful episode under %q\n' "$1"
  [ "$DRY_RUN" -eq 1 ] && return
  python3 scripts/e2e/execution.py "$FACTS" validate "$VALIDATE_EPISODES"
}
# The visualizer stays up after the run, for the user to browse the dataset; say how to stop it.
viz_hint() {
  [ "$VIZ_HINTED" -eq 0 ] || return 0
  VIZ_HINTED=1
  local stop_all="(or ./stop.sh $ENV_ID)"
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[e2e] the visualizer stays up after the run; stop it with:" \
      "tools/dataset/scripts/viz.sh --stop --port <port> --state-dir $VIZ_STATE $stop_all"
    return 0
  fi
  local pid_file port
  for pid_file in "$VIZ_STATE"/lerobot-viz.*.pid; do
    [ -f "$pid_file" ] || continue
    port="${pid_file##*/lerobot-viz.}"
    port="${port%.pid}"
    echo "[e2e] visualizer on port $port stays up; stop it with:" \
      "tools/dataset/scripts/viz.sh --stop --port $port --state-dir $VIZ_STATE $stop_all"
  done
}
cleanup() {
  local exit_code=$?
  trap - EXIT INT TERM
  if [[ -n "$FACTS" ]]; then
    # Collect episode counts even when run.sh itself failed before require_success.
    if [[ "$CURRENT_STAGE" == validate ]]; then
      python3 scripts/e2e/execution.py "$FACTS" validate "$VALIDATE_EPISODES" || true
    fi
  fi
  local cleanup_state="Annotator: no stop required (not owned). Simulator/policy servers: stage runner owns teardown; process state not independently checked."
  if [ "$VLLM_OWNED" -eq 1 ]; then
    if tools/annotator/scripts/vllm.sh stop >/dev/null 2>&1; then
      cleanup_state="Annotator: owned container stop succeeded. Simulator/policy servers: stage runner owns teardown; process state not independently checked."
    else
      cleanup_state="Annotator: owned container stop failed; inspect before claiming cleanup. Simulator/policy servers: stage runner owns teardown; process state not independently checked."
    fi
  fi
  if [ "$VIZ_STARTED" -eq 1 ]; then
    viz_hint
    cleanup_state+=" Visualizer: deliberately left running; inspect $VIZ_STATE; stop with ./stop.sh $ENV_ID."
  else
    cleanup_state+=" Visualizer: not started by this run."
  fi
  if [[ -n "$FACTS" ]]; then
    python3 scripts/e2e/execution.py "$FACTS" finish "$exit_code" --cleanup "$cleanup_state" \
      --checkpoint "${CHECKPOINT:-}" || exit_code=1
  fi
  exit "$exit_code"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

cat <<EOF
[e2e] env=$ENV_ID scene=$SCENE stack=$STACK task=$TASK_ID robot=$ROBOT trainable=$TRAINABLE
[e2e] annotate: judge=${ANNOTATE_JUDGE:-terminal} cameras=${ANNOTATE_CAMERAS:-first} criterion="$ANNOTATE_CRITERION"$ANNOTATE_STATE_NOTE
[e2e] run_dir=$RUN_DIR
EOF

if [ "$DRY_RUN" -eq 0 ]; then
  # A retry gets a new directory. Never append to, truncate or replace failed evidence.
  mkdir -p "$(dirname "$RUN_DIR")"
  if ! mkdir "$RUN_DIR"; then
    echo "[e2e] existing run directory preserved: $RUN_DIR; choose a fresh --run-dir" >&2
    exit 2
  fi
  mkdir -p "$DATA_DIR" "$LOG_DIR"
  FACTS="$RUN_DIR/execution.json"
  if [[ "$TRAINABLE" == 0 ]]; then SELECTED_SKIPS+=(finetune validate); fi
  python3 scripts/e2e/execution.py "$FACTS" init --skips "${SELECTED_SKIPS[*]}" \
    --workflow "$ENV_ID" --scene "$SCENE" --stack "$STACK" --task "$TASK_ID" --embodiment "$ROBOT" --trainable "$TRAINABLE"
  exec > >(tee -a "$LOG_DIR/workflow.log") 2>&1
  echo "[e2e] log=$LOG_DIR/workflow.log"
fi

stage setup
run ./setup.sh

stage record
# run.sh starts the checkpoint's policy server, waits for it, and stops it afterwards.
run ./run.sh "$ENV_ID" --policy --episodes "$RECORD_EPISODES" ${HEADLESS[@]+"${HEADLESS[@]}"} \
  --run-dir "$RUN_DIR/record" --record "$RECORDING"

stage mimic
if [ "$SKIP_MIMIC" -eq 1 ]; then
  run cp "$RECORDING" "$EXPANDED"
else
  run uv run --project tools/mimic i4h-mimic "$RECORDING" "$EXPANDED" \
    --episodes "$MIMIC_EPISODES" --include-source --successful-only
fi

stage annotate
if [ "$SKIP_ANNOTATE" -eq 1 ]; then
  run cp "$EXPANDED" "$FILTERED"
else
  if [ "$DRY_RUN" -eq 0 ] && ! docker ps --filter "name=^/${VLLM_CONTAINER}$" --format '{{.ID}}' | grep -q .; then
    VLLM_OWNED=1
  fi
  run tools/annotator/scripts/vllm.sh ensure
  run uv run --project tools/annotator i4h-annotator "${ANNOTATE_ARGS[@]}" \
    offline "$EXPANDED" --write --filter "$FILTERED"
  if [ "$VLLM_OWNED" -eq 1 ]; then
    run tools/annotator/scripts/vllm.sh stop
    VLLM_OWNED=0
  fi
fi

stage replay
# Replay runs without cameras: Arena's registration callback starts Kit before
# Isaac Lab can enable camera rendering.
[ "$SKIP_REPLAY" -eq 1 ] || run ./run.sh "$ENV_ID" --replay "$FILTERED" --episode 0 \
  ${HEADLESS[@]+"${HEADLESS[@]}"} --run-dir "$RUN_DIR/replay"

stage convert
run uv run --project tools/dataset i4h-dataset convert "$FILTERED" "$DATASET" \
  --robot "$ROBOT" --repo-id "local/${ENV_ID}_e2e" --successful-only --task "$TASK_DESCRIPTION"

stage visualize
if [ "$SKIP_VIZ" -eq 0 ]; then
  # Recorded as the workflow, so ./stop.sh <workflow> and ./stop.sh all stop it too.
  run tools/dataset/scripts/viz.sh "$DATASET" --state-dir "$VIZ_STATE" --track "$ENV_ID"
  VIZ_STARTED=1
fi

stage finetune
if [ "$TRAINABLE" -eq 0 ]; then
  echo "[e2e] $TASK_ID is inference-only; skipping finetune and checkpoint validation"
  stage validate
else
  run uv run --project "tasks/$STACK" "i4h-tasks-${STACK//_/-}-train" \
    --task "$TASK_ID" --dataset "$DATASET" --output-dir "$CHECKPOINTS" \
    --max-steps "$FINETUNE_STEPS" --save-steps "$FINETUNE_STEPS" \
    --batch-size "$FINETUNE_BATCH_SIZE"

  if [ "$DRY_RUN" -eq 1 ]; then
    CHECKPOINT="<latest-checkpoint>"
  else
    CHECKPOINT="$(find "$CHECKPOINTS" -type d \( -name 'checkpoint-*' -o -path '*/finetune/*' \) -printf '%T@ %p\n' \
      | sort -nr | awk 'NR == 1 {sub(/^[^ ]+ /, ""); print}')"
    if [ -z "$CHECKPOINT" ]; then
      echo "[e2e] no checkpoint found under $CHECKPOINTS" >&2
      exit 1
    fi
  fi

  stage validate
  run ./run.sh "$ENV_ID" --policy --checkpoint "$CHECKPOINT" --episodes "$VALIDATE_EPISODES" --headless \
    --run-dir "$VERIFY_DIR" --record "$VERIFY_DIR/verify.hdf5"
  require_success "$VERIFY_DIR"
fi

stage summary
if [ "$DRY_RUN" -eq 1 ]; then
  echo "[e2e] dry run: no stages executed"
else
  echo "[e2e] complete: $RUN_DIR"
fi
