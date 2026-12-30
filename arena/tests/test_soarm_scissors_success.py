# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scissors count as placed only between the tray's walls (NVBug 7362892)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from i4h_arena.envcfg.soarm_scissors import success_scissors_in_tray

TRAY = (0.12, 0.25, 0.26)


def _asset(position: tuple[float, float, float]) -> SimpleNamespace:
    return SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([position])))


def _in_tray(x: float, y: float, z: float, tray: tuple[float, float, float] = TRAY) -> bool:
    env = SimpleNamespace(scene={"scissors": _asset((x, y, z)), "tray": _asset(tray)})
    return bool(success_scissors_in_tray(env)[0])


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize(
    ("offset_y", "z"),
    [
        (0.0635, 0.256),  # just past the inner wall face
        (0.065, 0.256),
        (0.071, 0.247),  # on the table against the rim
        (0.079, 0.247),  # on the table beside the tray
        (0.079, 0.267),  # leaning on the rim from outside
    ],
)
def test_scissors_outside_the_long_walls_are_not_placed(side: int, offset_y: float, z: float) -> None:
    assert not _in_tray(TRAY[0], TRAY[1] + side * offset_y, z)


@pytest.mark.parametrize("offset", [(0.0, 0.0), (0.0, 0.0625), (0.0, -0.0625), (0.078, 0.0), (-0.078, 0.0)])
@pytest.mark.parametrize("z", [0.256, 0.274])
def test_scissors_between_the_walls_are_placed(offset: tuple[float, float], z: float) -> None:
    assert _in_tray(TRAY[0] + offset[0], TRAY[1] + offset[1], z)


def test_the_box_follows_the_tray() -> None:
    tray = (TRAY[0] - 0.02, TRAY[1] + 0.03, TRAY[2])
    assert _in_tray(tray[0], tray[1] + 0.0625, 0.256, tray)
    assert not _in_tray(tray[0], tray[1] - 0.0635, 0.256, tray)
