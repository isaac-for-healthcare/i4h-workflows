#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
#   ./stop.sh [all]           stop everything this checkout's launchers started
#   ./stop.sh <workflow>      stop that workflow's run.sh runs and its e2e visualizer
#   ./stop.sh rl-<workflow>   stop that workflow's ./train.sh rl run
#
# Only processes recorded under .run/pids.d/ are stopped: run.sh runs with their policy
# servers, train.sh runs (as rl-<workflow>) and e2e visualizers. Each record carries its
# process's start time, and an entry whose PID now belongs to another process is skipped,
# so another session's simulator on the same machine is left alone. Pid files written
# before start times were recorded are reported, not stopped.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$ROOT/common/.venv/bin/python"
[ -x "$PYTHON" ] || PYTHON=python3
exec "$PYTHON" "$ROOT/scripts/run_workflow.py" stop "${1:-all}"
