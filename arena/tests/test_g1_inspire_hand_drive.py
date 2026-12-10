# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The G1 Inspire finger drives carry armature (NVBug 7220561).

With ``armature=0`` the finger links' own inertia is the only mass behind a 1000 N m/rad implicit
drive; MJWarp's first non-zero finger target (the first XR hand pose) then returns a non-finite
``qacc`` and every joint of the robot turns NaN. Replaying a recorded ``spread_tablecloth_g1`` XR
demo on the GPU is finite from armature 1e-4 up and non-finite at 0.
"""

from __future__ import annotations

import re

import pytest

pytest.importorskip("isaaclab")


def _configs():
    from i4h_arena.embodiments.tablecloth import G129_CFG_WITH_INSPIRE_HAND, make_g1_29dof_inspire_cfg

    return [G129_CFG_WITH_INSPIRE_HAND, make_g1_29dof_inspire_cfg()]


def _hand_armature(cfg) -> dict[str, float]:
    hands = cfg.actuators["hands"]
    assert isinstance(hands.armature, dict)
    return hands.armature


@pytest.mark.parametrize("index", [0, 1])
def test_every_inspire_finger_drive_has_positive_armature(index):
    cfg = _configs()[index]
    hands = cfg.actuators["hands"]
    armature = _hand_armature(cfg)
    for joint in hands.stiffness:
        values = [v for pattern, v in armature.items() if re.fullmatch(pattern, joint)]
        assert values, f"no armature entry matches {joint}"
        assert all(v > 0.0 for v in values), f"{joint} has armature {values}: a stiff implicit drive on a bare link"
