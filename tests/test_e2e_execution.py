# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the actual driver against bounded external stage stubs, including failures."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


@pytest.fixture
def campaign(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts/e2e").mkdir(parents=True)
    for name in ("run.sh", "execution.py"):
        shutil.copyfile(ROOT / "scripts/e2e" / name, repo / "scripts/e2e" / name)
    (repo / "scripts/e2e/run.sh").chmod(0o755)
    executable(repo / "setup.sh", '#!/bin/sh\nexit "${SETUP_EXIT:-0}"\n')
    executable(
        repo / "run.sh",
        """#!/usr/bin/env python3
import json, os, pathlib, sys
args=sys.argv[1:]
def opt(name): return args[args.index(name)+1]
recording=pathlib.Path(opt('--record')); recording.parent.mkdir(parents=True,exist_ok=True); recording.touch()
if '--checkpoint' in args:
 p=pathlib.Path(opt('--run-dir'))/'outputs/qa/episode_results_rank0.jsonl';p.parent.mkdir(parents=True)
 rows=[{'success':i<int(os.environ.get('WINS','0'))} for i in range(int(os.environ.get('COUNT','10')))]
 p.write_text(''.join(json.dumps(row)+'\\n' for row in rows))
 sys.exit(int(os.environ.get('VALIDATE_EXIT','0')))
sys.exit(int(os.environ.get('RECORD_EXIT','0')))
""",
    )
    executable(
        repo / "bin/uv",
        """#!/usr/bin/env python3
import os,pathlib,sys
args=sys.argv[1:]
if '--project' in args and args[args.index('--project')+1]=='common':
 print('so101_scissors\\nGrip the scissors and put it into the tray\\n1\\nVisible scissors in tray')
elif '--output-dir' in args:
 (pathlib.Path(args[args.index('--output-dir')+1])/'checkpoint-20').mkdir(parents=True)
""",
    )
    env = dict(os.environ, PATH=f"{repo}/bin:" + os.environ["PATH"])
    env.pop("I4H_LOCAL_AGENT", None)
    run_dir = repo / "runs/scissor_pick_and_place/qa"

    def run(**changes):
        return subprocess.run(
            [
                str(repo / "scripts/e2e/run.sh"),
                "--run-dir",
                str(run_dir),
                "--skip-mimic",
                "--skip-annotate",
                "--skip-replay",
                "--skip-viz",
            ],
            env={**env, **changes},
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=15,
        )

    return run, run_dir


@pytest.mark.parametrize("wins,count,code", [(0, 10, 1), (1, 10, 0), (1, 2, 1)])
def test_counts_and_process_exit_determine_the_pipeline_result(campaign, wins, count, code):
    run, run_dir = campaign
    result = run(WINS=str(wins), COUNT=str(count))
    assert result.returncode == code, result.stdout + result.stderr
    facts = json.loads((run_dir / "execution.json").read_text())
    assert facts["exit_status"] == code
    assert facts["status"] == ("passed" if code == 0 else "failed")
    assert facts["validation"]["successes"] == wins
    assert facts["validation"]["episodes"] == count
    assert facts["stages"]["annotate"]["status"] == "skipped"
    assert f"{wins}/{count} validation episodes succeeded" in result.stdout
    assert (run_dir / "logs/workflow.log").exists()


@pytest.mark.parametrize("stage", ["setup", "record", "validate"])
def test_stage_failure_stops_and_preserves_every_artifact(campaign, stage):
    run, run_dir = campaign
    result = run(**{stage.upper() + "_EXIT": "7"})
    assert result.returncode == 7, result.stdout + result.stderr
    facts_path = run_dir / "execution.json"
    facts = json.loads(facts_path.read_text())
    assert facts["status"] == "failed" and facts["exit_status"] == 7
    assert facts["stages"][stage]["status"] == "failed"
    if stage != "validate":
        assert facts["validation"] is None
        assert facts["stages"]["convert"]["status"] == "pending"
    before = facts_path.read_bytes()
    second = run()
    assert second.returncode == 2
    assert "existing run directory preserved" in second.stderr
    assert facts_path.read_bytes() == before


def test_the_runner_refuses_ungranted_local_agent_skips_before_setup(campaign):
    run, run_dir = campaign
    denied = run(I4H_LOCAL_AGENT="1", I4H_E2E_AUTHORIZED_SKIPS="mimic replay visualize")
    assert denied.returncode == 2 and "skip annotate requires explicit user authorization" in denied.stderr
    assert not run_dir.exists()
    permitted = run(I4H_LOCAL_AGENT="1", I4H_E2E_AUTHORIZED_SKIPS="mimic annotate replay visualize", WINS="1")
    assert permitted.returncode == 0, permitted.stdout + permitted.stderr


def test_failed_run_records_completion_details_without_inventing_artifacts(campaign):
    run, run_dir = campaign
    result = run(SETUP_EXIT="7")
    assert result.returncode == 7
    facts = json.loads((run_dir / "execution.json").read_text())
    assert facts["context"] == {
        "workflow": "scissor_pick_and_place",
        "scene": "soarm_scissors",
        "stack": "gr00t_n15",
        "task": "gr00t_n15/scissor_pick_and_place",
        "embodiment": "so101_scissors",
        "trainable": "1",
    }
    assert facts["run_dir"] == str(run_dir)
    assert facts["artifacts"]["datasets"] == []
    assert facts["artifacts"]["verification"] == []
    assert facts["checkpoint"] == ""
    assert "not started" in facts["cleanup"]
    assert "not independently checked" in facts["cleanup"]
