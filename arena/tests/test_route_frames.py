# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Independent checks of route roll, bounded turning, and selected history."""

import math

import numpy as np
import pytest
import torch

from i4h_arena.medical.catheter_drive import RouteRailedIntroducer
from i4h_arena.medical.navigation_settling import SavedRows


def matrix(q):
    w, x, y, z = q.double().unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(-1, 3, 3)


def test_authored_roll_and_planar_turn_preserve_material_axis():
    drive = RouteRailedIntroducer(torch.tensor([[0.0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0]]), 2)
    # +Y ninety-degree frame followed by local Z roll .4, w-first.
    c, s = math.cos(0.2), math.sin(0.2)
    seed = torch.tensor([[c, s, c, s]]) / math.sqrt(2)
    drive.seed_orientation(seed.repeat(2, 1))
    drive.advance(torch.tensor([0.15, 0.05]), torch.tensor([0.3, -0.2]), 1.0)
    actual = matrix(drive.root_target()[1]).numpy()
    base = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    swing = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    for i, angle in enumerate((0.7, 0.2)):
        c, s = math.cos(angle), math.sin(angle)
        expected = (swing if i == 0 else np.eye(3)) @ base @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        np.testing.assert_allclose(actual[i], expected, atol=5e-7)


def test_slew_saved_history_and_selected_reset():
    drive = RouteRailedIntroducer(torch.tensor([[0.0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0]]), 2)
    for feed, spin in ((0.15, 0.8), (-0.1, -0.6), (0.1, 2.0)):
        for step in range(45):
            previous = drive.root_target()[1].double().clone()
            drive.advance(torch.full((2,), feed / 0.01 if step == 0 else 0.0), torch.full((2,), spin), 0.01)
            current = drive.root_target()[1].double()
            angle = 2 * torch.acos(
                (torch.nn.functional.normalize(previous, dim=-1) * torch.nn.functional.normalize(current, dim=-1))
                .sum(-1)
                .abs()
                .clamp(0, 1)
            )
            assert float(angle.max()) <= 2 * math.pi * 0.01 + 3e-6
    arrays = [getattr(drive, n) for n in ("_arc_m", "_twist_rad", "_seed", "_seeded", "_orientation")]
    saved = SavedRows(arrays)
    peer = [a[0].clone() for a in arrays]
    drive.reset(torch.tensor([1]))
    saved.restore(torch.tensor([1]))
    for a, (original, snapshot), other in zip(arrays, saved.arrays, peer):
        torch.testing.assert_close(a[1], snapshot[1], rtol=0, atol=0)
        torch.testing.assert_close(a[0], other, rtol=0, atol=0)


def test_near_negative_z_transport_and_reversal_validation():
    route = torch.tensor([[0.0, 0, 0], [0.1, 0, 0], [0.101, 0, -0.1], [0.1, 0, -0.2]])
    drive = RouteRailedIntroducer(route, 1)
    # Every segment frame retains material Y in this planar XZ route.
    np.testing.assert_allclose(matrix(drive._frames[0]).numpy()[:, :, 1], [[0, 1, 0]] * 3, atol=3e-7)
    with pytest.raises(ValueError, match="reversals"):
        RouteRailedIntroducer(torch.tensor([[0.0, 0, 0], [0.1, 0, 0], [0, 0, 0]]), 1)


def test_arm_travel_stop_intersects_route_without_windup():
    drive = RouteRailedIntroducer(torch.tensor([[0.0, 0, 0], [0.1, 0, 0]]), 1, travel_limit_m=0.06)
    for _ in range(10):
        drive.advance(torch.ones(1), torch.zeros(1), 0.1)
    torch.testing.assert_close(drive.depth_m, torch.tensor([0.06]))
    spent, _ = drive.advance(-torch.ones(1), torch.zeros(1), 0.01)
    torch.testing.assert_close(spent, -torch.ones(1))
    torch.testing.assert_close(drive.depth_m, torch.tensor([0.05]))
