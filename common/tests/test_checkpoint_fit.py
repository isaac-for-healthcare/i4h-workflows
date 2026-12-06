# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether a supplied checkpoint fits the scene, read from the files GR00T itself reads (NVBug 7048344).

The fixture folders reproduce the layouts of the pinned checkpoints: GR00T N1.5's
``experiment_cfg/metadata.json`` (the G1 Trocar and SO-ARM scissors checkpoints), and
GR00T N1.6/N1.7's ``processor_config.json`` with its statistics (SO-ARM scissors N1.7,
the G1 Rheo locomanip checkpoints).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from i4h_common.checkpoint_fit import (
    CHECKPOINT_STATISTICS,
    CheckpointMismatch,
    Modalities,
    gr00t_n15_modalities,
    gr00t_processor_modalities,
    gr00t_trained_groups,
    require_fit,
    strip_prefix,
    tags_in,
)

TAG = "new_embodiment"


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def n15_checkpoint(root: Path, video, state: dict[str, int], action: dict[str, int], tag: str = TAG) -> Path:
    """GR00T 1.5's ``metadata.json``: cameras with resolutions, groups with shapes."""
    camera = {"resolution": [640, 480], "channels": 3, "fps": 30.0}
    group = {"absolute": True, "rotation_type": None, "continuous": True}
    _write(
        root / "experiment_cfg" / "metadata.json",
        {
            tag: {
                "statistics": {},
                "modalities": {
                    "video": {name: camera for name in video},
                    "state": {name: {**group, "shape": [width]} for name, width in state.items()},
                    "action": {name: {**group, "shape": [width]} for name, width in action.items()},
                },
                "embodiment_tag": tag,
            }
        },
    )
    return root


def trocar_n15(root: Path) -> Path:
    arms = {"left_arm": 7, "right_arm": 7, "left_hand": 7, "right_hand": 7}
    return n15_checkpoint(root, ["left_wrist_view", "right_wrist_view", "room_view"], arms, arms)


def scissors_n15(root: Path) -> Path:
    groups = {"single_arm": 5, "gripper": 1}
    return n15_checkpoint(root, ["room", "wrist"], groups, groups)


def processor_checkpoint(
    root: Path,
    video,
    state,
    action,
    *,
    under_processor: bool = False,
    widths: dict[str, dict[str, int]] | None = None,
    fine_tuned: bool = True,
    tag: str = TAG,
) -> Path:
    """GR00T 1.6/1.7's ``processor_config.json`` and statistics, as fine-tuning saves them."""
    folder = root / "processor" if under_processor else root
    _write(
        folder / "processor_config.json",
        {
            "processor_class": "Gr00tN1d7Processor",
            "processor_kwargs": {
                "modality_configs": {
                    tag: {
                        "video": {"delta_indices": [0], "modality_keys": list(video)},
                        "state": {"delta_indices": [0], "modality_keys": list(state)},
                        "action": {"delta_indices": list(range(16)), "modality_keys": list(action)},
                    }
                }
            },
        },
    )
    widths = widths or {}
    stats = {
        modality: {
            group: {"min": [0.0] * width, "max": [1.0] * width, "mean": [0.5] * width}
            for group, width in widths.get(modality, {}).items()
        }
        for modality in ("state", "action")
    }
    if fine_tuned:
        _write(root / CHECKPOINT_STATISTICS, {tag: stats})
    else:
        _write(folder / "statistics.json", {tag: stats})
    return root


def scissors_n17(root: Path, **kwargs) -> Path:
    groups = {"single_arm": 5, "gripper": 1}
    return processor_checkpoint(
        root, ["room", "wrist"], groups, groups, widths={"state": groups, "action": groups}, **kwargs
    )


G1_STATE = ["left_arm", "right_arm", "left_hand", "right_hand", "waist"]
G1_ACTION = ["left_arm", "right_arm", "left_hand", "right_hand", "base_height_command", "navigate_command"]


def rheo_n16(root: Path) -> Path:
    return processor_checkpoint(root, ["ego_view"], G1_STATE, G1_ACTION)


SCISSORS_TASK = Modalities(
    ("room", "wrist"), dict.fromkeys(["single_arm", "gripper"]), dict.fromkeys(["single_arm", "gripper"])
)


def test_prefixes_are_stripped_from_data_config_keys() -> None:
    assert strip_prefix("video.room") == "room"
    assert strip_prefix("action.left_arm") == "left_arm"
    assert strip_prefix("state.gripper") == "gripper"
    assert strip_prefix("gripper") == "gripper"
    assert strip_prefix("annotation.human.task_description") == "annotation.human.task_description"


def test_the_n15_metadata_names_cameras_and_group_widths(tmp_path) -> None:
    found = gr00t_n15_modalities(trocar_n15(tmp_path), TAG)

    assert found.video == ("left_wrist_view", "right_wrist_view", "room_view")
    assert found.action == {"left_arm": 7, "right_arm": 7, "left_hand": 7, "right_hand": 7}


def test_n15_metadata_without_the_tag_is_none_and_the_tags_are_listed(tmp_path) -> None:
    n15_checkpoint(tmp_path, ["room"], {"arm": 6}, {"arm": 6}, tag="gr1")

    assert gr00t_n15_modalities(tmp_path, TAG) is None
    assert tags_in(tmp_path) == ["gr1"]
    with pytest.raises(CheckpointMismatch, match=r"carries tags \[gr1\]"):
        require_fit(
            str(tmp_path), "gr00t_n15/scissor_pick_and_place", None, SCISSORS_TASK, exact=False, tags_found=["gr1"]
        )


def test_a_checkpoint_without_n15_metadata_is_refused(tmp_path) -> None:
    with pytest.raises(CheckpointMismatch, match="metadata.json"):
        gr00t_n15_modalities(tmp_path, TAG)


def test_another_robots_n15_checkpoint_is_refused_naming_every_mismatch(tmp_path) -> None:
    ckpt = trocar_n15(tmp_path)

    with pytest.raises(CheckpointMismatch) as raised:
        require_fit(
            str(ckpt), "gr00t_n15/scissor_pick_and_place", gr00t_n15_modalities(ckpt, TAG), SCISSORS_TASK, exact=False
        )

    message = str(raised.value)
    assert message.startswith(f"--checkpoint {ckpt} does not fit gr00t_n15/scissor_pick_and_place: ")
    assert (
        "cameras: the task sends [room, wrist], "
        "the checkpoint was trained on [left_wrist_view, right_wrist_view, room_view]" in message
    )
    assert (
        "state: the task sends [single_arm, gripper], "
        "the checkpoint reads [left_arm 7, right_arm 7, left_hand 7, right_hand 7]" in message
    )
    assert "actions: the task applies [single_arm, gripper], the checkpoint emits [left_arm 7" in message
    assert "The checkpoint does not match this scene" in message
    assert isinstance(raised.value, ValueError)


def test_extra_n15_metadata_groups_pass_but_a_missing_task_key_fails(tmp_path) -> None:
    """GR00T 1.5 records every dataset group, so the task's keys need only be among them."""
    extra = n15_checkpoint(
        tmp_path / "extra",
        ["room", "wrist", "top"],
        {"single_arm": 5, "gripper": 1, "base": 3},
        {"single_arm": 5, "gripper": 1},
    )
    require_fit(str(extra), "t", gr00t_n15_modalities(extra, TAG), SCISSORS_TASK, exact=False)

    missing = n15_checkpoint(
        tmp_path / "missing", ["room"], {"single_arm": 5, "gripper": 1}, {"single_arm": 5, "gripper": 1}
    )
    with pytest.raises(CheckpointMismatch, match=r"cameras: .*trained on \[room\]") as raised:
        require_fit(str(missing), "t", gr00t_n15_modalities(missing, TAG), SCISSORS_TASK, exact=False)
    assert "actions" not in str(raised.value)


def test_the_scissors_n15_checkpoint_fits_its_task(tmp_path) -> None:
    ckpt = scissors_n15(tmp_path)
    require_fit(str(ckpt), "t", gr00t_n15_modalities(ckpt, TAG), SCISSORS_TASK, exact=False)


@pytest.mark.parametrize("under_processor", [False, True], ids=["root", "processor"])
def test_the_processor_config_is_read_at_the_root_or_under_processor(tmp_path, under_processor) -> None:
    ckpt = scissors_n17(tmp_path, under_processor=under_processor)

    found = gr00t_processor_modalities(ckpt, TAG)

    assert found == Modalities(("room", "wrist"), {"single_arm": 5, "gripper": 1}, {"single_arm": 5, "gripper": 1})
    require_fit(str(ckpt), "gr00t_n17/scissor_pick_and_place", found, SCISSORS_TASK, exact=True)


def test_the_root_processor_config_wins_over_the_subdirectory(tmp_path) -> None:
    scissors_n17(tmp_path)
    processor_checkpoint(tmp_path, ["fluoroscopy"], ["catheter"], ["catheter"], under_processor=True)

    assert gr00t_processor_modalities(tmp_path, TAG).video == ("room", "wrist")


def test_widths_fall_back_to_statistics_json_min_even_when_mean_is_empty(tmp_path) -> None:
    ckpt = processor_checkpoint(
        tmp_path,
        ["room"],
        ["single_arm"],
        ["single_arm", "gripper"],
        widths={"action": {"single_arm": 5, "gripper": 1}},
        fine_tuned=False,
    )
    stats_path = ckpt / "statistics.json"
    stats = json.loads(stats_path.read_text())
    stats[TAG]["action"]["gripper"]["mean"] = []
    stats_path.write_text(json.dumps(stats))

    found = gr00t_processor_modalities(ckpt, TAG)

    assert found.action == {"single_arm": 5, "gripper": 1}
    assert found.state == {"single_arm": None}


def test_the_fine_tuning_statistics_come_before_statistics_json(tmp_path) -> None:
    ckpt = scissors_n17(tmp_path)
    _write(ckpt / "statistics.json", {TAG: {"state": {}, "action": {"single_arm": {"min": [0.0] * 9}}}})

    assert gr00t_processor_modalities(ckpt, TAG).action["single_arm"] == 5


def test_a_checkpoint_without_a_processor_config_is_refused(tmp_path) -> None:
    with pytest.raises(CheckpointMismatch, match="processor_config.json"):
        gr00t_processor_modalities(tmp_path, TAG)


def test_a_processor_without_the_tag_is_none(tmp_path) -> None:
    processor_checkpoint(tmp_path, ["ego_view"], G1_STATE, G1_ACTION, tag="unitree_g1")

    assert gr00t_processor_modalities(tmp_path, TAG) is None
    assert tags_in(tmp_path) == ["unitree_g1"]


def test_an_extra_action_group_fails_the_exact_rule(tmp_path) -> None:
    """N1.6/N1.7 processors record exactly the configured keys; another group means another robot."""
    ckpt = processor_checkpoint(
        tmp_path, ["room", "wrist"], ["single_arm", "gripper"], ["single_arm", "gripper", "base"]
    )

    with pytest.raises(
        CheckpointMismatch,
        match=r"actions: the task applies \[single_arm, gripper\], the checkpoint emits \[single_arm, gripper, base\]",
    ):
        require_fit(
            str(ckpt),
            "gr00t_n17/scissor_pick_and_place",
            gr00t_processor_modalities(ckpt, TAG),
            SCISSORS_TASK,
            exact=True,
        )


def test_the_catheter_checkpoint_is_refused_by_the_scissors_task(tmp_path) -> None:
    ckpt = processor_checkpoint(
        tmp_path,
        ["fluoroscopy"],
        ["catheter", "carm", "target", "route"],
        ["catheter", "carm"],
        widths={"state": {"catheter": 3, "carm": 1, "target": 3, "route": 2}, "action": {"catheter": 3, "carm": 1}},
    )

    with pytest.raises(CheckpointMismatch) as raised:
        require_fit(
            str(ckpt),
            "gr00t_n17/scissor_pick_and_place",
            gr00t_processor_modalities(ckpt, TAG),
            SCISSORS_TASK,
            exact=True,
        )

    message = str(raised.value)
    for part in (
        "cameras:",
        "state:",
        "actions:",
        "[catheter 3, carm 1]",
        str(ckpt),
        "The checkpoint does not match this scene",
    ):
        assert part in message


def test_the_rheo_locomanip_layout_fits_the_g1_task(tmp_path) -> None:
    ckpt = rheo_n16(tmp_path)
    task = Modalities(("ego_view",), dict.fromkeys(G1_STATE), dict.fromkeys(G1_ACTION))

    require_fit(str(ckpt), "gr00t_n16/locomanip_push_cart", gr00t_processor_modalities(ckpt, TAG), task, exact=True)


def test_trained_groups_keep_the_rl_adapters_errors(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="dataset_statistics.json"):
        gr00t_trained_groups(tmp_path, TAG)
    _write(tmp_path / CHECKPOINT_STATISTICS, {"gr1": {}})
    with pytest.raises(ValueError, match=r"records embodiments \['gr1'\]"):
        gr00t_trained_groups(tmp_path, TAG)
