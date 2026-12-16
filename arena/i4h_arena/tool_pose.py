# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tool pose for the ultrasound scan controller."""

from __future__ import annotations

import torch
from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms

from i4h_arena.tensor_utils import to_torch


def _root_pose_w(robot) -> tuple[torch.Tensor, torch.Tensor]:
    root_state_w = to_torch(robot.data.root_state_w)
    return root_state_w[:, :3], root_state_w[:, 3:7]


def _target_frame_pose_w(env, frame_name: str, robot_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """World pose of ``frame_name``'s first target frame, also before an episode's first physics step.

    PhysX reads a frame sensor on demand; Newton evaluates it inside the physics step. Between
    a reset and the episode's first step the Newton sensor still holds what it held before the
    reset: zeros in a fresh process (position 0, quaternion 0 0 0 0), the previous episode's
    last pose after that. Use the refreshed link pose for the first command to avoid a jump.

    Environments that have not stepped since their reset take the pose from the robot link
    the target frame is attached to, with the frame's offset: a reset does refresh the link
    poses. On PhysX the two sources agree. A target that is not one of the robot's links, or
    an environment without a step counter, keeps the sensor's reading.
    """
    frame = env.scene[frame_name]
    pos_w = to_torch(frame.data.target_pos_w)[:, 0, :]
    quat_w = to_torch(frame.data.target_quat_w)[:, 0, :]
    steps_since_reset = getattr(env, "episode_length_buf", None)
    if steps_since_reset is None:
        return pos_w, quat_w
    unstepped = steps_since_reset == 0
    if not unstepped.any():
        return pos_w, quat_w
    robot = env.scene[robot_name]
    target = frame.cfg.target_frames[0]
    link_name = target.prim_path.rsplit("/", 1)[-1]
    if link_name not in robot.body_names:
        return pos_w, quat_w
    link_pose_w = to_torch(robot.data.body_link_pose_w)[:, robot.body_names.index(link_name)]
    link_pos_w, link_quat_w = combine_frame_transforms(
        link_pose_w[:, :3],
        link_pose_w[:, 3:7],
        link_pose_w.new_tensor(target.offset.pos).expand(len(link_pose_w), 3),
        link_pose_w.new_tensor(target.offset.rot).expand(len(link_pose_w), 4),
    )
    unstepped = unstepped.unsqueeze(-1)
    return torch.where(unstepped, link_pos_w, pos_w), torch.where(unstepped, link_quat_w, quat_w)


def tcp_pose_in_root(env, frame_name: str = "ee_frame", robot_name: str = "robot") -> tuple[torch.Tensor, torch.Tensor]:
    """Position and ``xyzw`` orientation of ``frame_name``'s tool tip in ``robot_name``'s root frame."""
    root_pos_w, root_quat_w = _root_pose_w(env.scene[robot_name])
    tcp_pos_w, tcp_quat_w = _target_frame_pose_w(env, frame_name, robot_name)
    return subtract_frame_transforms(root_pos_w, root_quat_w, tcp_pos_w, tcp_quat_w)
