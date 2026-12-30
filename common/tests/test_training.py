# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import pytest

from i4h_common.training import pin_training_gpus, require_trainable, task_default, train_default


def test_defaults_come_from_the_task_manifest():
    task_id = "gr00t_n16/locomanip_push_cart"
    assert task_default(task_id, "embodiment_tag", "") == "new_embodiment"
    assert train_default(task_id, "output_dir", "") == "/tmp/gr00t_g1_cart"
    assert train_default(task_id, "tune_visual", False) is True


def test_inference_only_task_reports_its_manifest():
    with pytest.raises(SystemExit, match=r"assemble_trocar\.yaml"):
        require_trainable("gr00t_n15/assemble_trocar")


@pytest.mark.parametrize(
    ("chosen", "num_gpus", "left"),
    [
        (None, 1, "0"),
        (None, 2, "0,1"),
        ("1", 1, "1"),
        ("6,7", 1, "6"),  # a GPU share on a shared host (NVBug 7049367)
        ("6, 7, 5", 2, "6,7"),
        ("GPU-aaa,GPU-bbb", 1, "GPU-aaa"),
        ("MIG-GPU-aaa/1/2,MIG-GPU-bbb/1/2", 1, "MIG-GPU-aaa/1/2"),
        ("6,7", 2, "6,7"),
        ("3", 2, "3"),  # too few: the trainer's own check reports it
        ("", 1, ""),  # no GPU at all stays the caller's choice
        ("-1", 1, "-1"),
    ],
)
def test_a_trainer_sees_only_the_gpus_it_was_asked_for(monkeypatch, chosen, num_gpus, left):
    # Set first, so monkeypatch puts the caller's own value back.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    if chosen is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", chosen)
    pin_training_gpus(num_gpus)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == left
