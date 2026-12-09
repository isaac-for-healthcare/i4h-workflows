# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A finished N1.7 fine-tune ends with the same `finetuned {task} -> {dir}` line as the other trainers.

``_finetune.run`` used to end in ``sys.exit``, which raised ``SystemExit`` even for exit
code 0, so the line in ``train.main`` was never reached (NVBug 7067620).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from i4h_tasks.gr00t_n17 import _finetune

TASK_ID = "gr00t_n17/catheter_navigation"


def _argv(tmp_path: Path) -> list[str]:
    return ["--task", TASK_ID, "--dataset", str(tmp_path), "--video-backend", "decord", "--output-dir", "out"]


def test_a_successful_run_prints_the_finish_line(tmp_path: Path, monkeypatch, capsys) -> None:
    from i4h_tasks.gr00t_n17.train import main

    monkeypatch.setattr(_finetune, "run", lambda cfg: 0)
    assert main(_argv(tmp_path)) == 0
    assert f"finetuned {TASK_ID} -> out" in capsys.readouterr().out


def test_a_failed_run_returns_its_exit_code_without_the_finish_line(tmp_path: Path, monkeypatch, capsys) -> None:
    from i4h_tasks.gr00t_n17.train import main

    monkeypatch.setattr(_finetune, "run", lambda cfg: 3)
    assert main(_argv(tmp_path)) == 3
    assert "finetuned" not in capsys.readouterr().out


@pytest.mark.parametrize("returncode", [0, 7])
def test_run_returns_the_launcher_exit_code(tmp_path: Path, monkeypatch, returncode: int) -> None:
    # run() pins CUDA_VISIBLE_DEVICES for a one-GPU run; let monkeypatch restore the caller's value.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    script = tmp_path / "gr00t" / "experiment" / "launch_finetune.py"
    script.parent.mkdir(parents=True)
    script.touch()
    monkeypatch.setattr(_finetune, "_groot_root", lambda: tmp_path)
    monkeypatch.setattr(_finetune, "check_video_codecs", lambda *a, **k: None)
    monkeypatch.setattr(_finetune.subprocess, "run", lambda cmd, **k: type("P", (), {"returncode": returncode})())
    cfg = _finetune.TrainConfig(dataset_path=["d"], video_backend="decord")
    assert _finetune.run(cfg) == returncode
