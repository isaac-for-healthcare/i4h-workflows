# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tray's reset offset is drawn from its authored pose, so it does not add up over resets."""

from __future__ import annotations

from types import SimpleNamespace

import isaaclab.sim.views as views
import pytest
import torch
import warp as wp
from isaaclab.managers import EventTermCfg, SceneEntityCfg

from i4h_arena.envcfg.soarm_scissors import reset_xform_root_pose_uniform

OFFSET_M = 0.005
AUTHORED = torch.tensor([[0.12, 0.25, 0.26], [4.12, 0.25, 0.26], [0.12, 4.25, 0.26]])


class _FrameView:
    """Holds one world pose per env, as the view over the tray prims does."""

    def __init__(self, *_args, **_kwargs) -> None:
        self.positions = AUTHORED.clone()
        self.orientations = torch.tensor([[0.0, 0.0, 0.7071, 0.7071]]).repeat(len(AUTHORED), 1)

    def get_world_poses(self):
        return wp.from_torch(self.positions, dtype=wp.vec3f), wp.from_torch(self.orientations, dtype=wp.vec4f)

    def set_world_poses(self, positions, orientations, indices) -> None:
        ids = wp.to_torch(indices).long()
        self.positions[ids] = wp.to_torch(positions)
        self.orientations[ids] = wp.to_torch(orientations)


@pytest.fixture
def reset_tray(monkeypatch):
    monkeypatch.setattr(views, "FrameView", _FrameView)
    params = {
        "pose_range": {"x": (-OFFSET_M, OFFSET_M), "y": (-OFFSET_M, OFFSET_M)},
        "velocity_range": {},
        "asset_cfg": SceneEntityCfg("tray"),
    }
    tray = SimpleNamespace(cfg=SimpleNamespace(prim_path="/World/envs/env_.*/SurgicalTray"))
    env = SimpleNamespace(scene={"tray": tray}, device="cpu", num_envs=len(AUTHORED))
    term = reset_xform_root_pose_uniform(EventTermCfg(func=reset_xform_root_pose_uniform, params=params), env)
    torch.manual_seed(0)
    return lambda ids: term(env, ids, **params), term._view


def test_the_offset_does_not_add_up_over_resets(reset_tray) -> None:
    reset, view = reset_tray
    offsets = []
    for _ in range(200):
        reset(torch.arange(len(AUTHORED)))
        offsets.append(view.positions - AUTHORED)
    offsets = torch.stack(offsets)
    assert offsets.abs().max() <= OFFSET_M + 1e-6
    assert (offsets[..., :2].amax(0) > 0.9 * OFFSET_M).all(), "every env still uses the whole range in x and y"
    assert (offsets[..., :2].amin(0) < -0.9 * OFFSET_M).all(), "in both directions"
    assert offsets[..., 2].abs().max() == 0


def test_a_partial_reset_moves_only_its_envs(reset_tray) -> None:
    reset, view = reset_tray
    reset([1])
    moved = view.positions.clone()
    assert (moved[1, :2] != AUTHORED[1, :2]).all(), "the selected env gets an offset"
    torch.testing.assert_close(moved[[0, 2]], AUTHORED[[0, 2]])
    for _ in range(100):
        before = view.positions.clone()
        reset([0, 2])
        assert (view.positions[[0, 2], :2] != before[[0, 2], :2]).any(dim=1).all(), "each reset draws a new offset"
        torch.testing.assert_close(view.positions[1], moved[1])
    assert (view.positions - AUTHORED).abs().max() <= OFFSET_M + 1e-6
