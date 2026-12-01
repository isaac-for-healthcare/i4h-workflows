# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Mounted reset alignment and the controller target that must preserve it."""

import ast
from pathlib import Path

import numpy as np
import pytest

from i4h_arena.medical.mounted_catheter import aligned_home, pose_error


def test_pose_error_uses_shortest_rotation_and_ignores_quaternion_sign():
    pose = np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.6, 0.8])
    opposite = pose.copy()
    opposite[3:] *= -1
    np.testing.assert_allclose(pose_error(pose, opposite), 0.0, atol=1e-14)
    actual = np.r_[pose[:3], 0.0, 0.0, np.sin(0.1), np.cos(0.1)]
    desired = np.r_[pose[:3], 0.0, 0.0, 0.0, 1.0]
    np.testing.assert_allclose(pose_error(actual, desired), [0.0, 0.0, 0.0, 0.0, 0.0, 0.2], atol=1e-14)


def test_alignment_solves_joints_and_horizontal_cart_shift():
    # A rotary mount with a vertical joint: cart translation supplies x/y while
    # the joints must supply height and orientation. FK rounds to production float32.
    def forward(q):
        angle = np.linalg.norm(q[1:])
        quat = np.r_[q[1:] * (np.sin(angle / 2) / angle) if angle else q[1:], np.cos(angle / 2)]
        return np.float32(np.r_[0.4, -0.3, q[0], quat])

    desired = forward(np.array([0.9, 0.2, -0.3, 0.4])).astype(float)
    desired[:2] += [0.08, -0.12]
    home = np.array([0.8, 0.01, -0.01, 0.01])
    before = home.copy()
    q, shift = aligned_home(forward, home, np.full(4, -2.0), np.full(4, 2.0), desired)
    mounted = forward(q).astype(float)
    mounted[:2] += shift
    assert np.linalg.norm(pose_error(mounted, desired)) < 1e-5
    np.testing.assert_array_equal(home, before)
    assert shift.shape == (2,)


def test_alignment_uses_joints_when_cart_clearance_limit_is_active():
    def forward(q):
        return np.r_[0.0, q[1], q[0], 0.0, 0.0, 0.0, 1.0]

    desired = [0.0, 0.12, 0.9, 0.0, 0.0, 0.0, 1.0]
    q, shift = aligned_home(forward, [0.8, 0.0], [0.0, -0.5], [1.0, 0.5], desired, shift_upper=(0.5, 0.03))
    mounted = forward(q)
    mounted[:2] += shift
    assert shift[1] <= 0.03
    assert q[1] >= 0.089
    assert np.linalg.norm(pose_error(mounted, desired)) < 1e-5


def test_unreachable_alignment_fails_instead_of_starting_with_a_misplaced_rod():
    def forward(q):
        return np.r_[0.0, 0.0, q[0], 0.0, 0.0, 0.0, 1.0]

    with pytest.raises(ValueError, match="Cannot align catheter mount"):
        aligned_home(forward, [0.5], [0.0], [1.0], [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0])


def test_numerical_controller_holds_aligned_flange_instead_of_legacy_approach():
    import torch

    from i4h_arena.medical.catheter_drive import HolderApproach

    source = Path(__file__).parents[1] / "i4h_arena/envcfg/endoluminal_navigation/numerical.py"
    node = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "NumericalArmDrivenCatheterAction"
    )
    namespace = {"ArmDrivenCatheterAction": object}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    action = namespace["NumericalArmDrivenCatheterAction"]()
    action._approach = HolderApproach(1.0, 2, device="cpu")
    position = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    orientation = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    action._aim_at_the_introducer(position, orientation, torch.zeros_like(position), torch.ones_like(position))
    action._approach.advance(1.0)
    torch.testing.assert_close(action._approach.command_pos, position)
    torch.testing.assert_close(action._approach.command_quat, orientation)
    action._approach.reset([1])
    moved = position + 1
    action._aim_at_the_introducer(moved, orientation, position, position)
    action._approach.advance(1.0)
    torch.testing.assert_close(action._approach.command_pos[0], position[0])
    torch.testing.assert_close(action._approach.command_pos[1], moved[1])
