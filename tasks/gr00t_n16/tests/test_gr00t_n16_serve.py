# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What ``serve`` sets up before GR00T's server takes over. Runs without ``gr00t``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from i4h_tasks.gr00t_n16.serve import TASKS, resolve_model_path  # noqa: E402


def test_a_missing_local_checkpoint_is_not_looked_up_on_the_hub(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="no checkpoint"):
        resolve_model_path(str(tmp_path / "checkpoint-1000"), "nvidia/repo", "main")


def test_an_existing_checkpoint_is_served_from_disk(tmp_path) -> None:
    assert resolve_model_path(str(tmp_path), "nvidia/repo", "main") == str(tmp_path)


def test_a_task_without_a_published_checkpoint_needs_one() -> None:
    with pytest.raises(ValueError, match="--model-path"):
        resolve_model_path(None, None, None)


def test_every_served_task_has_a_manifest() -> None:
    manifests = Path(__file__).resolve().parents[1] / "i4h_tasks" / "gr00t_n16" / "manifest"
    assert {path.stem for path in manifests.glob("*.yaml")} == set(TASKS)


# A supplied checkpoint must fit the G1 locomanip task before the server loads it (NVBug 7048344).

G1_STATE = ["left_arm", "right_arm", "left_hand", "right_hand", "waist"]
G1_ACTION = ["left_arm", "right_arm", "left_hand", "right_hand", "base_height_command", "navigate_command"]


def _processor_checkpoint(root: Path, video, state, action) -> Path:
    """GR00T 1.6's ``processor_config.json`` for ``new_embodiment``, as the Rheo checkpoints carry it."""
    import json

    configs = {
        "new_embodiment": {
            "video": {"delta_indices": [0], "modality_keys": list(video)},
            "state": {"delta_indices": [0], "modality_keys": list(state)},
            "action": {"delta_indices": list(range(16)), "modality_keys": list(action)},
        }
    }
    (root / "processor_config.json").write_text(json.dumps({"processor_kwargs": {"modality_configs": configs}}))
    return root


@pytest.fixture
def served(monkeypatch) -> list:
    pytest.importorskip("gr00t")
    from gr00t.eval import run_gr00t_server

    started: list = []
    monkeypatch.setattr(run_gr00t_server, "main", started.append)
    return started


def test_another_robots_checkpoint_is_refused_before_the_server_loads_it(tmp_path, served, capsys) -> None:
    from i4h_tasks.gr00t_n16 import serve

    keys = ["single_arm", "gripper"]
    ckpt = _processor_checkpoint(tmp_path, ["room", "wrist"], keys, keys)

    code = serve.main(["locomanip_push_cart", "--model-path", str(ckpt)])

    err = capsys.readouterr().err
    assert code == 1
    assert f"--checkpoint {ckpt} does not fit gr00t_n16/locomanip_push_cart" in err
    assert "The checkpoint does not match this scene" in err
    assert served == []


def test_a_g1_locomanip_checkpoint_is_served(tmp_path, served) -> None:
    from i4h_tasks.gr00t_n16 import serve

    ckpt = _processor_checkpoint(tmp_path, ["ego_view"], G1_STATE, G1_ACTION)

    assert serve.main(["locomanip_tray_pick_and_place", "--model-path", str(ckpt)]) == 0
    (config,) = served
    assert config.model_path == str(ckpt)
