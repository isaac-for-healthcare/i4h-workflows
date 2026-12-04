# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Settled resets preserve selected physical history and leave active worlds alone."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from i4h_endoluminal.settling import settle

from i4h_arena.medical.navigation_settling import SavedRows, legacy_rod_arrays


def test_settling_is_bounded_and_requires_two_quiet_windows():
    point = np.zeros((2, 3))
    ticks = []
    history = settle(lambda: ticks.append(1), lambda: point, 0.1)
    assert len(ticks) == 60 and history[-1][0] == pytest.approx(6)

    def moving():
        point[1, 0] += 0.001

    with pytest.raises(RuntimeError, match="did not settle"):
        settle(moving, lambda: point, 0.1, max_seconds=6)
    point[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        settle(lambda: None, lambda: point, 0.1)


def test_legacy_snapshot_restores_vessel_and_rod_history_without_touching_other_world():
    from catheter_vasculature_solver import CathRodSolver, RodConfig, RodGeometryConfig, RodSolverConfig
    from catheter_vasculature_solver.vessel_deformation import (
        CenterlineData,
        CenterlineDynamicsParams,
        CenterlineVesselRuntime,
        build_centerline_tree,
    )

    from i4h_arena.medical.catheter_initialization import initialize_rod_state

    path = np.array([[0.005 * i, 0.0001 * i * i, 0] for i in range(12)], np.float32)
    r = np.full(11, 0.008, np.float32)
    tree = build_centerline_tree(CenterlineData(path[:-1], path[1:], np.zeros(11, np.int32), r, r, r, r))
    vessel = CenterlineVesselRuntime.from_tree(
        tree,
        device="cpu",
        num_envs=2,
        params=CenterlineDynamicsParams(iterations=2),
        catheter_radius=0.0005,
        two_way=True,
    )
    cfg = RodConfig(
        geometry=RodGeometryConfig(num_segments=5, segment_length=0.005),
        solver=RodSolverConfig(num_substeps=1, gravity=(0, 0, 0)),
        device="cpu",
    )
    rod = CathRodSolver(
        cfg,
        num_envs=2,
        floor_z=None,
        centerline_runtime=vessel,
        track_enabled=False,
        collision_enabled=False,
        tip_num_edges=1,
        collision_mesh=None,
        track_start=path[0],
        track_dir=path[1] - path[0],
        track_length=0.025,
        particle_radius=0.0005,
        segment_length=0.005,
    )
    initialize_rod_state(rod, path[:6])
    for _ in range(10):
        rod.step(1 / 120)
    arrays = legacy_rod_arrays(SimpleNamespace(rod=rod, vessel=vessel))
    saved = SavedRows(arrays)
    expected = [x.clone() for x in arrays]
    for _ in range(5):
        rod.step(1 / 120)
    other = [x[0].clone() for x in arrays]
    rod.reset([1])
    saved.restore(torch.tensor([1]))
    for value, snapshot, active in zip(arrays, expected, other):
        torch.testing.assert_close(value[1], snapshot[1], rtol=0, atol=0)
        torch.testing.assert_close(value[0], active, rtol=0, atol=0)
    # The restored history must produce the same next step as an all-world restore.
    rod.step(1 / 120)
    continued = rod.position_array.numpy().reshape(2, 6, 3)[1].copy()
    rod.reset()
    saved.restore(torch.tensor([0, 1]))
    rod.step(1 / 120)
    np.testing.assert_allclose(rod.position_array.numpy().reshape(2, 6, 3)[1], continued, rtol=0, atol=1e-8)


def test_warmup_runs_once_and_selected_reset_never_steps_active_neighbours(monkeypatch):
    import i4h_arena.medical.navigation_settling as module

    identity = object()
    restored = []

    class Start:
        def __init__(self, env):
            self.identity = identity
            self.env = env

        def positions(self):
            return np.zeros((2, 3))

        def capture(self):
            pass

        def restore(self, ids):
            restored.append(ids.tolist())

    monkeypatch.setattr(module, "NavigationStart", Start)

    class Base:
        def _reset_idx(self, ids):
            pass

    class Env(module.SettledNavigationMixin, Base):
        pass

    env = Env()
    env.num_envs = 2
    env.device = "cpu"
    env.cfg = SimpleNamespace(sim=SimpleNamespace(dt=0.1))
    ticks = []
    env.scene = SimpleNamespace(write_data_to_sim=lambda: None, update=lambda dt: None)
    env.sim = SimpleNamespace(step=lambda render: ticks.append(1))
    env._reset_idx(torch.tensor([0, 1]))
    assert len(ticks) == 60
    env._reset_idx(torch.tensor([1]))
    assert len(ticks) == 60 and restored == [[1]]
    identity = object()  # A solver rebuild must not reuse arrays from its predecessor.
    with pytest.raises(RuntimeError, match="all environments"):
        env._reset_idx(torch.tensor([1]))
    env._reset_idx(torch.tensor([0, 1]))
    assert len(ticks) == 120


def test_current_newton_joint_targets_participate_in_selected_restore():
    import warp as wp

    from i4h_arena.medical.navigation_settling import rigid_arrays

    position = wp.array([1.0, 2.0, 3.0, 4.0], dtype=float, device="cpu")
    velocity = wp.array([5.0, 6.0, 7.0, 8.0], dtype=float, device="cpu")
    control = SimpleNamespace(joint_target_q=position, joint_target_qd=velocity)
    data = SimpleNamespace(
        **{
            name: wp.zeros(2, dtype=float, device="cpu")
            for name in ("qacc_warmstart", "qfrc_applied", "xfrc_applied", "ctrl", "act", "time")
        }
    )
    saved = SavedRows(rigid_arrays(None, control, SimpleNamespace(mjw_data=data), 2))
    position.fill_(9.0)
    velocity.fill_(10.0)
    saved.restore([1])
    np.testing.assert_array_equal(position.numpy(), [9.0, 9.0, 3.0, 4.0])
    np.testing.assert_array_equal(velocity.numpy(), [10.0, 10.0, 7.0, 8.0])
