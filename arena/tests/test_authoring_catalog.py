# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

from i4h_arena.assets.authoring_catalog import (
    AUTHORING_ASSETS,
    authoring_asset,
    nearest_rectangle_side,
    spawn_pose_facing_rectangle,
)


def test_known_healthcare_assets_have_canonical_metric_sizes() -> None:
    assert set(AUTHORING_ASSETS) == {
        "franka_ultrasound",
        "g1",
        "scissors",
        "surgical_table",
        "surgical_tray",
        "tweezers",
    }
    for preset in AUTHORING_ASSETS.values():
        assert all(value > 0.0 for value in preset.scale)
        assert all(value > 0.0 for value in preset.canonical_size_m)
        assert preset.bounds_z_m[0] < preset.bounds_z_m[1]


def test_unknown_asset_lists_available_presets() -> None:
    with pytest.raises(KeyError, match="surgical_table"):
        authoring_asset("unknown")


def test_g1_live_preset_carries_the_standard_head_camera() -> None:
    preset = authoring_asset("g1")
    camera = preset.attached_cameras[0]
    embodiment = preset.embodiment

    assert camera.alias == "head"
    assert camera.relative_parent_path == "Asset/head_link"
    assert camera.prim_name == "RobotHeadCam"
    assert camera.resolution == (640, 480)
    assert embodiment is not None
    assert embodiment.registry_name == "g1_locomanip_wbc_joint"
    assert embodiment.manifest_name == "g1"
    assert embodiment.runtime_prim_path == "Robot"
    assert embodiment.dof == 50
    assert not embodiment.gripper
    assert embodiment.camera_aliases == (("head", "robot_head_cam"),)
    assert embodiment.contact_body_names[0] == "pelvis"
    assert len(embodiment.contact_body_names) == len(set(embodiment.contact_body_names))
    assert "left_ankle_roll_link" in embodiment.contact_body_names
    assert "right_hand_thumb_2_link" in embodiment.contact_body_names
    assert "imu_in_pelvis" not in embodiment.contact_body_names


def test_franka_ultrasound_preset_matches_runtime_contract() -> None:
    preset = authoring_asset("franka_ultrasound")
    embodiment = preset.embodiment

    assert preset.physics == "articulation"
    assert embodiment is not None
    assert embodiment.registry_name == "franka_ultrasound"
    assert embodiment.manifest_name == "panda"
    assert embodiment.action_space == "ee_pose"
    assert embodiment.runtime_prim_path == "Robot"
    assert embodiment.dof == 6
    assert embodiment.joint_width == 7
    assert not embodiment.gripper
    assert embodiment.camera_aliases == (("wrist", "wrist_camera"),)


def test_spawn_pose_uses_edge_distance_and_faces_rectangle_center() -> None:
    position, rotation = spawn_pose_facing_rectangle(
        center_xy=(1.0, 2.0),
        half_extents_xy=(0.6, 0.4),
        edge_distance_m=2.0,
        base_z_m=0.8,
        side="-y",
    )

    assert position == pytest.approx((1.0, -0.4, 0.8))
    assert rotation == pytest.approx((0.0, 0.0, 2**-0.5, 2**-0.5))


def test_spawn_pose_rejects_unknown_side() -> None:
    with pytest.raises(ValueError, match="side"):
        spawn_pose_facing_rectangle(
            center_xy=(0.0, 0.0),
            half_extents_xy=(0.5, 0.5),
            edge_distance_m=1.0,
            base_z_m=0.8,
            side="diagonal",
        )


@pytest.mark.parametrize(
    ("point", "side"),
    [((2.719, 0.0), "+x"), ((-3.0, 0.2), "-x"), ((0.1, 2.5), "+y"), ((-0.1, -2.5), "-y")],
)
def test_nearest_side_is_the_edge_the_point_stands_beside(point, side) -> None:
    assert nearest_rectangle_side(center_xy=(0.0, 0.0), half_extents_xy=(0.64, 0.4), point_xy=point) == side


def test_a_robot_beside_the_plus_x_edge_turns_round_to_face_the_table() -> None:
    # NVBug 7184853 (WF-AI-004): G1 left at +x with the identity rotation faced away from the table.
    side = nearest_rectangle_side(center_xy=(0.0, 0.0), half_extents_xy=(0.64, 0.4), point_xy=(2.719, 0.0))
    position, rotation = spawn_pose_facing_rectangle(
        center_xy=(0.0, 0.0), half_extents_xy=(0.64, 0.4), edge_distance_m=2.0, base_z_m=0.0, side=side
    )

    assert position == pytest.approx((2.64, 0.0, 0.0))
    assert rotation == pytest.approx((0.0, 0.0, 1.0, 0.0), abs=1e-12)


def test_nearest_side_rejects_an_empty_rectangle() -> None:
    with pytest.raises(ValueError, match="half_extents_xy"):
        nearest_rectangle_side(center_xy=(0.0, 0.0), half_extents_xy=(0.0, 0.4), point_xy=(1.0, 0.0))
