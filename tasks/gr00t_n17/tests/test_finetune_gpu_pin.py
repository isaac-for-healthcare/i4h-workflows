# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A one-GPU N1.7 fine-tune sees one GPU, as the N1.5 and N1.6 trainers do.

``launch_finetune.py`` runs as a single process. With two GPUs visible, the Hugging
Face Trainer wraps the model in ``nn.DataParallel``, whose replicas have no parameters
for GR00T N1.7's ``device`` property, so the first step raised ``StopIteration``
(NVBug 7049367).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from i4h_tasks.gr00t_n17 import _finetune


@pytest.fixture(autouse=True)
def _no_gpu_choice(monkeypatch) -> None:
    # Set before deleting so monkeypatch records the caller's value, or its absence, and puts
    # it back after the test, including over the value run() sets.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")


def _launch_on_two_gpus(tmp_path: Path, monkeypatch, num_gpus: int) -> tuple[list, list]:
    """Run the fine-tune on a host with two GPUs; return CUDA_VISIBLE_DEVICES at the first query and at launch."""
    script = tmp_path / "gr00t" / "experiment" / "launch_finetune.py"
    script.parent.mkdir(parents=True)
    script.touch()
    monkeypatch.setattr(_finetune, "_groot_root", lambda: tmp_path)
    monkeypatch.setattr(_finetune, "check_video_codecs", lambda *a, **k: None)
    queried, launched = [], []

    def is_available() -> bool:
        queried.append(os.environ.get("CUDA_VISIBLE_DEVICES"))
        return True

    def run(cmd, **kwargs):
        launched.append((kwargs.get("env") or os.environ).get("CUDA_VISIBLE_DEVICES"))
        return type("P", (), {"returncode": 0})()

    monkeypatch.setattr(_finetune.torch.cuda, "is_available", is_available)
    monkeypatch.setattr(_finetune.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(_finetune.subprocess, "run", run)
    cfg = _finetune.TrainConfig(dataset_path=["d"], video_backend="decord", num_gpus=num_gpus)
    assert _finetune.run(cfg) == 0
    return queried, launched


def test_one_gpu_is_pinned_before_the_first_cuda_query(tmp_path: Path, monkeypatch) -> None:
    queried, launched = _launch_on_two_gpus(tmp_path, monkeypatch, num_gpus=1)
    assert queried[0] == "0"
    assert launched == ["0"]


def test_an_explicit_gpu_choice_is_kept(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    _, launched = _launch_on_two_gpus(tmp_path, monkeypatch, num_gpus=1)
    assert launched == ["1"]


def test_a_longer_gpu_list_is_cut_to_one(tmp_path: Path, monkeypatch) -> None:
    # A GPU share on a shared host (CUDA_VISIBLE_DEVICES=6,7) with --num-gpus 1 still raised StopIteration.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6,7")
    queried, launched = _launch_on_two_gpus(tmp_path, monkeypatch, num_gpus=1)
    assert queried[0] == "6"
    assert launched == ["6"]


def test_a_multi_gpu_request_keeps_every_gpu_visible(tmp_path: Path, monkeypatch) -> None:
    _, launched = _launch_on_two_gpus(tmp_path, monkeypatch, num_gpus=2)
    assert launched == [None]
