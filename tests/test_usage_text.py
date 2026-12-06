# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shell entry points' --help lists what they accept and exits 0 (NVBug 7035878)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(script: str, *argv: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(ROOT / script), *argv], cwd=ROOT, capture_output=True, text=True, timeout=60, check=False
    )


def test_train_help_names_the_patient_twin_the_endoluminal_profiles_need() -> None:
    shown = _run("train.sh", "--help")
    assert shown.returncode == 0, shown.stderr
    assert "--patient-twin PATH" in shown.stdout


def test_e2e_help_names_each_size_variable_with_its_default() -> None:
    source = (ROOT / "scripts" / "e2e" / "run.sh").read_text()
    defaults = dict(re.findall(r'^([A-Z_]+)="\$\{\1:-(\d+)\}"$', source, re.MULTILINE))
    assert set(defaults) == {
        "RECORD_EPISODES",
        "MIMIC_EPISODES",
        "FINETUNE_STEPS",
        "FINETUNE_BATCH_SIZE",
        "VALIDATE_EPISODES",
    }
    shown = _run("scripts/e2e/run.sh", "--help")
    assert shown.returncode == 0, shown.stderr
    for variable, default in defaults.items():
        assert re.search(rf"^ +{variable} .*\(default {default}\)$", shown.stdout, re.MULTILINE), variable


def test_vllm_help_exits_zero_but_an_unknown_mode_still_fails() -> None:
    for option in ("--help", "-h"):
        shown = _run("tools/annotator/scripts/vllm.sh", option)
        assert shown.returncode == 0, option
        assert shown.stdout.startswith("usage: vllm.sh")
        # NVBug 7035666: the cache mount and the container user are overridable.
        assert "I4H_ANNOTATOR_VLLM_HF_CACHE=" in shown.stdout
        assert "I4H_ANNOTATOR_VLLM_DOCKER_USER=auto" in shown.stdout
    unknown = _run("tools/annotator/scripts/vllm.sh", "restart")
    assert unknown.returncode == 1
    assert unknown.stdout.startswith("usage: vllm.sh")
