# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The assemble-trocar stage machine and its success term, against a fake env.

Success is Rheo's stage 4, the test GR00T-N1.5-RL-Rheo-AssembleTrocar was RL-trained and
scored on: both trocars in the placement zone after the insertion stage. The fake env has
no robot, so these cases also show that success no longer reads the hands.
"""

from __future__ import annotations

import inspect
import math
from types import SimpleNamespace

import pytest
import torch

from i4h_arena.envcfg import g1_trocar
from i4h_arena.envcfg.g1_trocar import G1TrocarEnvCfg, task_success_termination, update_task_stage

#: Identity rotation, as Isaac Lab 3 stores quaternions: (x, y, z, w).
UPRIGHT = (0.0, 0.0, 0.0, 1.0)
#: A quarter turn about x: the trocar lies across the other one's axis.
ACROSS = (math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4))
#: Cannula and puncture-device tip offsets along their local z (see ``_trocar_tip_position``).
CANNULA_TIP_Z = 0.064
PUNCTURE_TIP_Z = -0.096387
#: Inside the placement zone (x in [-1.8, -1.4], y in [1.5, 1.8]) and below its 0.9 m ceiling.
PLACED = (-1.6, 1.65, 0.88)
#: PLACED moved just past one bound of the placement zone. The ceiling pose is only 0.01 m over,
#: so the pair's mean height stays below the ceiling and each trocar's height must be checked.
PAST_THE_ZONE = {
    "x_min": (-1.85, 1.65, 0.88),
    "x_max": (-1.35, 1.65, 0.88),
    "y_min": (-1.6, 1.45, 0.88),
    "y_max": (-1.6, 1.85, 0.88),
    "ceiling": (-1.6, 1.65, 0.91),
}
#: Above the 0.85483 m table plus the 0.15 m lift threshold, outside the placement zone.
LIFTED = (-1.6, 2.0, 1.1)
#: The thresholds in force in Rheo v0.7.0's stage machine: its env cfg's lift-reward params,
#: and that reward's default 0.9 m ceiling, which the env cfg did not set.
RHEO_STAGE_THRESHOLDS = {
    "table_height": 0.85483,
    "lift_threshold": 0.15,
    "tip_align_threshold": 0.015,
    "insertion_dist_threshold": 0.05,
    "insertion_angle_threshold": 0.15,
    "placement_x_min": -1.8,
    "placement_x_max": -1.4,
    "placement_y_min": 1.5,
    "placement_y_max": 1.8,
    "placement_z_min": 0.9,
}


class _Scene(dict):
    """Arena scene lookup by name, plus the env origins the placement zone is relative to."""

    def __init__(self, objects: dict, num_envs: int) -> None:
        super().__init__(objects)
        self.env_origins = torch.zeros(num_envs, 3)


class _FakeEnv:
    """The two trocars' root poses; enough for the stage machine and its termination."""

    def __init__(self) -> None:
        self.num_envs = 1
        self.device = "cpu"
        self.common_step_counter = 0
        self.step_dt = 0.02
        cannula = SimpleNamespace(data=SimpleNamespace(root_pos_w=None, root_quat_w=None))
        puncture = SimpleNamespace(data=SimpleNamespace(root_pos_w=None, root_quat_w=None))
        self.scene = _Scene({"trocar_1": cannula, "trocar_2": puncture}, self.num_envs)

    def pose(self, cannula_pos, puncture_pos, cannula_quat=UPRIGHT, puncture_quat=UPRIGHT) -> None:
        self.scene["trocar_1"].data.root_pos_w = torch.tensor([cannula_pos])
        self.scene["trocar_1"].data.root_quat_w = torch.tensor([cannula_quat])
        self.scene["trocar_2"].data.root_pos_w = torch.tensor([puncture_pos])
        self.scene["trocar_2"].data.root_quat_w = torch.tensor([puncture_quat])

    def step(self) -> int:
        self.common_step_counter += 1
        return int(update_task_stage(self)[0])


def _above(base: tuple[float, float, float], dz: float, dy: float = 0.0) -> tuple[float, float, float]:
    return (base[0], base[1] + dy, base[2] + dz)


def _tips_together(cannula_pos: tuple[float, float, float]) -> tuple[float, float, float]:
    """Where an upright puncture device's tip meets the cannula's tip."""
    return _above(cannula_pos, CANNULA_TIP_Z - PUNCTURE_TIP_Z)


def _env_at_stage(stage: int) -> _FakeEnv:
    env = _FakeEnv()
    env._task_stage = torch.tensor([stage])
    return env


def test_full_task_reaches_success_at_placement():
    env = _FakeEnv()
    env.pose(LIFTED, _above(LIFTED, 0.2, dy=0.05))
    assert env.step() == 1
    env.pose(LIFTED, _tips_together(LIFTED))
    assert env.step() == 2
    env.pose(LIFTED, _above(LIFTED, 0.04))
    assert env.step() == 3
    assert not task_success_termination(env)[0]
    # Both trocars upright, side by side in the zone, their centers below the 0.9 m ceiling.
    env.pose(PLACED, _above(PLACED, 0.0, dy=0.04))
    assert env.step() == 4
    assert task_success_termination(env)[0]


def test_a_pair_that_loosened_after_insertion_still_succeeds_when_placed():
    """Rheo's test: insertion counts once; the pair need not stay assembled (here 0.06 m apart)."""
    env = _env_at_stage(3)
    env.pose(PLACED, _above(PLACED, 0.0, dy=0.06))
    assert env.step() == 4
    assert task_success_termination(env)[0]


def test_placing_both_trocars_before_insertion_is_not_success():
    """Both in the zone and below its ceiling, 0.12 m apart: placed, but never inserted."""
    env = _env_at_stage(2)
    env.pose(PLACED, _above(PLACED, 0.0, dy=0.12))
    assert env.step() == 2
    assert not task_success_termination(env)[0]


def test_a_trocar_across_the_other_is_not_inserted():
    """Centers 0.03 m apart but axes 90 degrees apart: no insertion.

    Read as (w, x, y, z), the same quaternion would turn about z and keep the axes parallel,
    so this case also fails if the stage machine misreads Isaac Lab 3's (x, y, z, w) order.
    """
    env = _env_at_stage(2)
    env.pose(LIFTED, _above(LIFTED, 0.03), puncture_quat=ACROSS)
    assert env.step() == 2


@pytest.mark.parametrize("bound", list(PAST_THE_ZONE))
@pytest.mark.parametrize("trocar", ["cannula", "puncture_device"])
def test_a_trocar_past_any_bound_of_the_zone_is_not_placed(trocar, bound):
    """One trocar just past one bound and the other placed: every bound is checked for both trocars."""
    env = _env_at_stage(3)
    if trocar == "cannula":
        env.pose(PAST_THE_ZONE[bound], PLACED)
    else:
        env.pose(PLACED, PAST_THE_ZONE[bound])
    assert env.step() == 3


def test_the_zone_is_relative_to_the_env_origin():
    """Distinct x and y offsets, as on an RL env grid. The pair shifted on one axis only stays
    outside the zone and the pair shifted on both is placed, so each x and y bound must add its
    own axis of the origin."""
    env = _env_at_stage(3)
    env.scene.env_origins = torch.tensor([[6.0, -4.0, 0.0]])
    for dx, dy in [(0.0, 0.0), (6.0, 0.0), (0.0, -4.0)]:
        cannula = (PLACED[0] + dx, PLACED[1] + dy, PLACED[2])
        env.pose(cannula, _above(cannula, 0.0, dy=0.04))
        assert env.step() == 3, f"placed with the pair shifted by ({dx}, {dy})"
    cannula = (PLACED[0] + 6.0, PLACED[1] - 4.0, PLACED[2])
    env.pose(cannula, _above(cannula, 0.0, dy=0.04))
    assert env.step() == 4


def test_stages_never_go_back():
    """Back outside the zone with the lift, tip or insertion condition met again, stage 4 stays."""
    env = _env_at_stage(4)
    env.pose(LIFTED, _above(LIFTED, 0.3))
    assert env.step() == 4
    assert task_success_termination(env)[0]
    env.pose(LIFTED, _tips_together(LIFTED))
    assert env.step() == 4, "tips aligned again outside the zone"
    env.pose(LIFTED, _above(LIFTED, 0.03))
    assert env.step() == 4, "pair re-seated outside the zone"


def test_insertion_needs_the_tips_aligned_first():
    """Coinciding centers count as inserted only once the tips have been aligned (stage 2)."""
    env = _env_at_stage(1)
    env.pose(LIFTED, _above(LIFTED, 0.0))
    assert env.step() == 1


def test_success_term_is_stage_four():
    termination = G1TrocarEnvCfg().get_termination_cfg()
    (criteria,) = termination.success
    (predicate,) = criteria.predicate_sequence
    assert predicate.func is task_success_termination
    assert predicate.params["success_stage"] == 4


def test_stage_thresholds_are_rheos_in_the_reward_params_and_the_defaults():
    """The lift term passes ``_stage_params()``; the other reward terms use the defaults."""
    params = g1_trocar._stage_params()
    defaults = inspect.signature(update_task_stage).parameters
    assert {name: params[name] for name in RHEO_STAGE_THRESHOLDS} == RHEO_STAGE_THRESHOLDS
    assert {name: defaults[name].default for name in RHEO_STAGE_THRESHOLDS} == RHEO_STAGE_THRESHOLDS


@pytest.mark.parametrize("stage", [0, 1, 2, 3])
def test_no_success_before_stage_four(stage):
    env = _env_at_stage(stage)
    env.pose(LIFTED, _above(LIFTED, 0.3))
    assert not task_success_termination(env)[0]
