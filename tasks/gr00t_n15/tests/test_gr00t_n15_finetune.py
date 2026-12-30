# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from i4h_tasks.gr00t_n15._finetune import _pin_single_gpu


def test_pin_single_gpu_defaults_to_first_device(monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _pin_single_gpu()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"


def test_pin_single_gpu_preserves_explicit_selection(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    _pin_single_gpu()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"


def test_pin_single_gpu_cuts_a_longer_list(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6,7")
    _pin_single_gpu()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "6"


def _train_argv(*extra: str) -> list[str]:
    return ["--task", "gr00t_n15/scissor_pick_and_place", "--dataset", "lerobot/svla_so101_pickplace", *extra]


def test_a_dry_run_rejects_a_step_count_the_real_run_rejects(monkeypatch) -> None:
    """NVBug 7035864: --dry-run accepted --max-steps 0 and exited 0."""
    from i4h_common import training
    from i4h_tasks.gr00t_n15 import train

    monkeypatch.setattr(training, "resolve_dataset", lambda _d: pytest.fail("a dry run must not resolve datasets"))

    with pytest.raises(SystemExit, match="--max-steps must be >= 1"):
        train.main(_train_argv("--max-steps", "0", "--dry-run"))


def test_a_dry_run_does_not_download_a_hugging_face_dataset(monkeypatch, capsys) -> None:
    from i4h_common import training
    from i4h_tasks.gr00t_n15 import _finetune, train

    # The light test environment has no video decoder; the trainer's own does.
    monkeypatch.setattr(_finetune.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(training, "resolve_dataset", lambda _d: pytest.fail("a dry run must not resolve datasets"))

    assert train.main(_train_argv("--max-steps", "1", "--dry-run")) == 0
    assert "dataset_path = ['lerobot/svla_so101_pickplace']" in capsys.readouterr().out


def test_a_dry_run_says_it_did_not_check_the_dataset(monkeypatch, capsys, tmp_path) -> None:
    """NVBug 7176561: a dry run with a missing dataset path exited 0 and looked like a full check."""
    from i4h_common import training
    from i4h_tasks.gr00t_n15 import _finetune, train

    monkeypatch.setattr(_finetune.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(training, "resolve_dataset", lambda _d: pytest.fail("a dry run must not resolve datasets"))
    missing = str(tmp_path / "qa_missing_dataset")
    argv = ["--task", "gr00t_n15/scissor_pick_and_place", "--dataset", missing, "lerobot/svla_so101_pickplace"]

    assert train.main([*argv, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert f"dataset not checked in a dry run: {missing}\n" in out
    assert "dataset not checked in a dry run: lerobot/svla_so101_pickplace\n" in out
    # The wording QA's WF-TRAIN-011 looks for.
    assert re.search(r"(?i)dataset.*(not|un)\s*(checked|validated|resolved|verified)", out)


def test_multi_gpu_from_train_py_relaunches_train_py_not_the_trainer_file(monkeypatch) -> None:
    """NVBug 7083314: torchrun started _finetune.py with train.py's --task/--dataset and every rank exited 2."""
    from i4h_tasks.gr00t_n15 import _finetune

    argv = _train_argv("--num-gpus", "2")
    monkeypatch.setattr(sys, "argv", ["i4h-tasks-gr00t-n15-train", *argv])
    cfg = _finetune.TrainConfig(dataset_path=["d"], num_gpus=2)

    command = _finetune._torchrun_command(cfg, module="i4h_tasks.gr00t_n15.train")

    assert command[:4] == ["torchrun", "--standalone", "--nproc_per_node=2", "--nnodes=1"]
    assert command[4:6] == ["-m", "i4h_tasks.gr00t_n15.train"]
    assert command[6:] == argv
    # Run directly, the trainer file still relaunches itself with its own arguments.
    assert _finetune._torchrun_command(cfg)[4] == str(Path(_finetune.__file__).absolute())


def test_a_torchrun_rank_trains_instead_of_launching_torchrun_again(monkeypatch) -> None:
    from i4h_tasks.gr00t_n15 import _finetune

    trained = []
    monkeypatch.setenv("IS_TORCHRUN", "1")
    monkeypatch.setattr(_finetune, "_validate", lambda _cfg: None)
    monkeypatch.setattr(_finetune, "_train", trained.append)
    monkeypatch.setattr(_finetune, "_run_torchrun", lambda *a, **k: pytest.fail("a rank must not relaunch"))

    cfg = _finetune.TrainConfig(dataset_path=["d"], num_gpus=2)
    _finetune.run(cfg)

    assert trained == [cfg]


def test_the_torchrun_child_keeps_the_callers_gpu_mask(monkeypatch) -> None:
    """CUDA_VISIBLE_DEVICES=2,3 with --num-gpus 2 must not let the ranks land on physical GPUs 0 and 1."""
    import subprocess

    from i4h_tasks.gr00t_n15 import _finetune

    seen = {}

    def fake_run(command, env):
        seen["env"] = env
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    monkeypatch.setattr(sys, "argv", ["train", "--num-gpus", "2"])
    monkeypatch.setattr(_finetune, "_available_gpus", lambda: 2)
    monkeypatch.setattr(_finetune.subprocess, "run", fake_run)

    cfg = _finetune.TrainConfig(dataset_path=["d"], num_gpus=2)
    assert _finetune._run_torchrun(cfg) == 0
    assert seen["env"]["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert seen["env"]["IS_TORCHRUN"] == "1"
