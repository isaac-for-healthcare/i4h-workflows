# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace

import torch

_IDENTITY = [0.0, 0.0, 0.0, 1.0]
#: The dual-PSM arm 1 after a reset: root at (0.2, 0, 0.15), tool tip 59.3 mm below it.
_ROOT_W = [0.2, 0.0, 0.15]
_TIP_W = [0.2, 0.0, 0.0907]


def _reach_env(
    steps_since_reset: list[int],
    sensor_pos_w: list[float],
    sensor_quat_w: list[float],
    *,
    target_link: str = "psm_tool_tip_link",
    offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> SimpleNamespace:
    """A reach env whose frame sensor reads ``sensor_*`` while the tool-tip link is at ``_TIP_W``."""
    n = len(steps_since_reset)
    link_pose_w = torch.tensor([[[9.0, 9.0, 9.0, *_IDENTITY], [*_TIP_W, *_IDENTITY]]]).repeat(n, 1, 1)
    robot = SimpleNamespace(
        body_names=["psm_base_link", "psm_tool_tip_link"],
        data=SimpleNamespace(
            root_state_w=torch.tensor([[*_ROOT_W, *_IDENTITY, *([0.0] * 6)]]).repeat(n, 1),
            body_link_pose_w=link_pose_w,
        ),
    )
    frame = SimpleNamespace(
        cfg=SimpleNamespace(
            target_frames=[
                SimpleNamespace(
                    prim_path=f"{{ENV_REGEX_NS}}/Robot_1/{target_link}",
                    offset=SimpleNamespace(pos=offset_pos, rot=tuple(_IDENTITY)),
                )
            ]
        ),
        data=SimpleNamespace(
            target_pos_w=torch.tensor([[sensor_pos_w]]).repeat(n, 1, 1),
            target_quat_w=torch.tensor([[sensor_quat_w]]).repeat(n, 1, 1),
        ),
    )
    return SimpleNamespace(
        scene={"robot_1": robot, "ee_frame": frame},
        episode_length_buf=torch.tensor(steps_since_reset),
    )


def _tool_tip(env: SimpleNamespace) -> tuple[torch.Tensor, torch.Tensor]:
    from i4h_arena.tool_pose import tcp_pose_in_root

    return tcp_pose_in_root(env, "ee_frame", "robot_1")


def test_the_tool_tip_before_the_first_newton_step_is_the_links_pose_not_the_unevaluated_sensor() -> None:
    """Newton fills the frame sensor inside the physics step; before it the sensor reads zeros.

    The reach policy held that reading on its first tick: (-0.2, 0, -0.15) with a zero
    quaternion, which kicked both dual-PSM arms and ended in BADQACC on DGX Spark, seed 9.
    """
    unevaluated = _reach_env([0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])

    pos, quat = _tool_tip(unevaluated)

    assert torch.allclose(pos, torch.tensor([[0.0, 0.0, -0.0593]]), atol=1e-6)
    assert torch.allclose(quat, torch.tensor([_IDENTITY]))


def test_the_tool_tip_after_a_step_is_the_frame_sensors_reading() -> None:
    measured = [0.21, 0.0, 0.05]
    env = _reach_env([0, 3], measured, _IDENTITY)

    pos, _ = _tool_tip(env)

    assert torch.allclose(pos[0], torch.tensor([0.0, 0.0, -0.0593]), atol=1e-6), "reset, not stepped: the link"
    assert torch.allclose(pos[1], torch.tensor([0.01, 0.0, -0.1]), atol=1e-6), "stepped: the sensor"


def test_the_tool_tip_before_the_first_step_keeps_the_frames_offset() -> None:
    env = _reach_env([0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], offset_pos=(0.0, 0.0, 0.005))

    pos, _ = _tool_tip(env)

    assert torch.allclose(pos, torch.tensor([[0.0, 0.0, -0.0543]]), atol=1e-6)


def test_a_frame_that_is_not_on_a_robot_link_keeps_the_sensors_reading() -> None:
    env = _reach_env([0], [0.21, 0.0, 0.05], _IDENTITY, target_link="TCP")

    pos, _ = _tool_tip(env)

    assert torch.allclose(pos, torch.tensor([[0.01, 0.0, -0.1]]), atol=1e-6)
