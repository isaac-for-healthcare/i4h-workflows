# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What ``serve`` sets up before GR00T's server takes over. Runs without ``gr00t``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from i4h_tasks.gr00t_n17.serve import TASKS, register_modalities, resolve_model_path  # noqa: E402


def test_an_unknown_modality_config_names_the_alternatives() -> None:
    """A manifest typo should not surface as a bare ImportError."""
    with pytest.raises(ValueError, match="config_catheter"):
        register_modalities("config_no_such_embodiment")


def test_a_missing_local_checkpoint_is_not_looked_up_on_the_hub(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="no checkpoint"):
        resolve_model_path(str(tmp_path / "checkpoint-1000"))


def test_an_existing_checkpoint_is_served_from_disk(tmp_path) -> None:
    assert resolve_model_path(str(tmp_path)) == str(tmp_path)


def test_every_served_task_has_a_manifest() -> None:
    manifests = Path(__file__).resolve().parents[1] / "i4h_tasks" / "gr00t_n17" / "manifest"
    assert {path.stem for path in manifests.glob("*.yaml")} == set(TASKS)


# A supplied checkpoint must fit the task before the server loads it (NVBug 7048344).


def _processor_checkpoint(root: Path, video, state, action, *, under_processor: bool = False) -> Path:
    """GR00T 1.7's ``processor_config.json`` for ``new_embodiment``, at the root or under ``processor/``."""
    import json

    folder = root / "processor" if under_processor else root
    folder.mkdir(parents=True, exist_ok=True)
    configs = {
        "new_embodiment": {
            "video": {"delta_indices": [0], "modality_keys": list(video)},
            "state": {"delta_indices": [0], "modality_keys": list(state)},
            "action": {"delta_indices": list(range(16)), "modality_keys": list(action)},
        }
    }
    (folder / "processor_config.json").write_text(json.dumps({"processor_kwargs": {"modality_configs": configs}}))
    return root


@pytest.fixture
def served(monkeypatch) -> list:
    """Stub GR00T's server and the patch-embedding fix; register modalities in a fresh registry."""
    pytest.importorskip("gr00t")
    from gr00t.configs.data import embodiment_configs
    from gr00t.eval import run_gr00t_server

    from i4h_tasks.gr00t_n17 import _patch_embed

    started: list = []
    monkeypatch.setattr(run_gr00t_server, "main", started.append)
    monkeypatch.setattr(_patch_embed, "install_linear_patch_embed", lambda: None)
    # One config per tag and process: let this test's import register SO-ARM's afresh.
    monkeypatch.setattr(embodiment_configs, "MODALITY_CONFIGS", {})
    for name in ("i4h_tasks.gr00t_n17.config", "i4h_tasks.gr00t_n17.config_catheter"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return started


def test_another_robots_checkpoint_is_refused_before_the_server_loads_it(tmp_path, served, capsys) -> None:
    from i4h_tasks.gr00t_n17 import serve

    ckpt = _processor_checkpoint(
        tmp_path, ["fluoroscopy"], ["catheter", "carm", "target", "route"], ["catheter", "carm"]
    )

    code = serve.main(["scissor_pick_and_place", "--model-path", str(ckpt)])

    err = capsys.readouterr().err
    assert code == 1
    assert f"--checkpoint {ckpt} does not fit gr00t_n17/scissor_pick_and_place" in err
    assert "cameras: the task sends [room, wrist], the checkpoint was trained on [fluoroscopy]" in err
    assert "The checkpoint does not match this scene" in err
    assert served == []


@pytest.mark.parametrize("under_processor", [False, True], ids=["root", "processor"])
def test_an_so_arm_checkpoint_is_served(tmp_path, served, under_processor) -> None:
    from i4h_tasks.gr00t_n17 import serve

    keys = ["single_arm", "gripper"]
    ckpt = _processor_checkpoint(tmp_path, ["room", "wrist"], keys, keys, under_processor=under_processor)

    assert serve.main(["scissor_pick_and_place", "--model-path", str(ckpt)]) == 0

    (config,) = served
    assert config.model_path == str(ckpt)


def test_an_extra_action_group_is_refused(tmp_path, served) -> None:
    from i4h_tasks.gr00t_n17 import serve

    ckpt = _processor_checkpoint(
        tmp_path, ["room", "wrist"], ["single_arm", "gripper"], ["single_arm", "gripper", "base"]
    )

    assert serve.main(["scissor_pick_and_place", "--model-path", str(ckpt)]) == 1
    assert served == []


def test_a_torchvision_processor_is_refused_without_the_gr00t_h_patch(tmp_path, monkeypatch) -> None:
    pytest.importorskip("gr00t")
    import json

    from gr00t.model.gr00t_n1d7 import image_augmentations

    from i4h_tasks.gr00t_n17.serve import _check_image_transforms

    (tmp_path / "processor_config.json").write_text(json.dumps({"processor_kwargs": {"use_albumentations": False}}))
    assert _check_image_transforms(str(tmp_path)) is None  # the patched checkout
    monkeypatch.delattr(image_augmentations, "ResizeWithPadding")
    assert "ResizeWithPadding" in _check_image_transforms(str(tmp_path))
    (tmp_path / "processor_config.json").write_text(json.dumps({"processor_kwargs": {"use_albumentations": True}}))
    assert _check_image_transforms(str(tmp_path)) is None
