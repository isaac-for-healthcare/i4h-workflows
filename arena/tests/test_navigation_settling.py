# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

    def slowly_moving():
        point[1, 0] += 5e-6

    history = settle(slowly_moving, lambda: point, 0.1)
    assert history[-1][0] == pytest.approx(6)

    def moving():
        point[1, 0] += 2e-5

    with pytest.raises(RuntimeError, match="did not settle"):
        settle(moving, lambda: point, 0.1, max_seconds=6)
    point[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        settle(lambda: None, lambda: point, 0.1)


@pytest.mark.parametrize("track_enabled", [False, True])
@pytest.mark.parametrize("collision_enabled", [False, True])
def test_legacy_snapshot_restores_vessel_and_rod_history_without_touching_other_world(track_enabled, collision_enabled):
    import warp as wp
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
    mesh = wp.Mesh(
        points=wp.array(
            [[-0.1, -0.1, -0.0002], [0.1, -0.1, -0.0002], [0.1, 0.1, -0.0002], [-0.1, 0.1, -0.0002]],
            dtype=wp.vec3,
            device="cpu",
        ),
        indices=wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32, device="cpu"),
    )
    rod = CathRodSolver(
        cfg,
        num_envs=2,
        floor_z=None,
        centerline_runtime=vessel,
        track_enabled=track_enabled,
        collision_enabled=collision_enabled,
        tip_num_edges=3,
        collision_mesh=mesh,
        track_start=path[0],
        track_dir=path[1] - path[0],
        track_length=0.025,
        track_path=path,
        particle_radius=0.0005,
        segment_length=0.005,
    )
    initialize_rod_state(rod, path[:6])
    rod.set_tip_bend(np.array([0.2, -0.25], np.float32))
    for _ in range(10):
        rod.step(1 / 120)
    if collision_enabled:
        assert np.abs(rod.position_array.numpy()[:, 2]).max() > 1e-5, "mesh contact must actually displace the rod"
    from catheter_vasculature_solver.isaaclab_integration.rod_snapshot import RodStateSnapshot

    oracle = RodStateSnapshot(rod)
    oracle.save()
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
    # Independent full physics snapshot includes buffers our selected list may miss.
    continued = []
    for _ in range(10):
        rod.step(1 / 120)
        continued.append([value[1].clone() for value in arrays])
    oracle.restore()
    for expected_step in continued:
        rod.step(1 / 120)
        for value, expected_value in zip(arrays, expected_step):
            torch.testing.assert_close(value[1], expected_value, rtol=0, atol=1e-8)


@pytest.mark.parametrize("started_count", [1, 2])
def test_warmup_runs_once_and_selected_reset_never_steps_active_neighbours(monkeypatch, started_count):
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
        @property
        def reset_env_ids(self):
            return self._reset_env_ids

        def _reset_idx(self, ids):
            self._reset_env_ids = torch.cat((self._reset_env_ids, ids[:started_count]))

    class Env(module.SettledNavigationMixin, Base):
        pass

    env = Env()
    env._reset_env_ids = torch.empty(0, dtype=torch.long)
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
    # Newton's Control always defines joint_f; None when nothing allocated it.
    control = SimpleNamespace(joint_target_q=position, joint_target_qd=velocity, joint_f=None)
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


def test_selected_restore_covers_only_episodes_arena_started(monkeypatch):
    import i4h_arena.medical.navigation_settling as module

    restored = []

    class Start:
        identity = object()

        def __init__(self, env):
            pass

        def positions(self):
            return np.zeros((2, 3))

        def capture(self):
            pass

        def restore(self, ids):
            restored.append(ids.tolist())

    monkeypatch.setattr(module, "NavigationStart", Start)

    class EpisodeLimitedArena:
        """Arena's contract: reset_env_ids accumulates the worlds actually started."""

        allowance = 1

        @property
        def reset_env_ids(self):
            return self._reset_env_ids

        def _reset_idx(self, ids):
            ids = torch.arange(2)[ids] if isinstance(ids, slice) else torch.as_tensor(ids)
            started = ids[: self.allowance]
            self._reset_env_ids = torch.cat((self._reset_env_ids, started))

    class Env(module.SettledNavigationMixin, EpisodeLimitedArena):
        pass

    env = Env()
    env._reset_env_ids = torch.empty(0, dtype=torch.long)
    env.num_envs, env.device = 2, "cpu"
    env.cfg = SimpleNamespace(sim=SimpleNamespace(dt=0.1))
    ticks = []
    env.scene = SimpleNamespace(write_data_to_sim=lambda: None, update=lambda dt: None)
    env.sim = SimpleNamespace(step=lambda render: ticks.append(1))
    # A one-episode budget starts one of two worlds; the batch still settles.
    env._reset_idx(slice(None))
    assert len(ticks) == 60 and restored == []
    env._reset_idx(torch.tensor([0, 1]))
    assert restored == [[0]]
    env.allowance = 0  # budget spent: Arena starts nothing, so nothing is restored
    env._reset_idx(torch.tensor([1]))
    assert restored == [[0]] and len(ticks) == 60


def test_renamed_newton_fields_fail_loudly_instead_of_being_skipped():
    from i4h_arena.medical.navigation_settling import CONTROL_FIELDS, STATE_FIELDS, resolve_fields

    current = SimpleNamespace(joint_target_q="q", joint_target_qd="qd", joint_f=None)
    assert resolve_fields(current, CONTROL_FIELDS) == [("joint_target_q", "q"), ("joint_target_qd", "qd")]
    previous = SimpleNamespace(joint_target_pos="q", joint_target_vel="qd", joint_f="f")
    assert [name for name, _ in resolve_fields(previous, CONTROL_FIELDS)] == [
        "joint_target_pos",
        "joint_target_vel",
        "joint_f",
    ]
    with pytest.raises(AttributeError, match="joint_target_qd"):
        resolve_fields(SimpleNamespace(joint_target_q="q", joint_f=None), CONTROL_FIELDS)
    with pytest.raises(AttributeError, match="body_qd"):
        resolve_fields(SimpleNamespace(body_q=1, body_f=1, joint_q=1, joint_qd=1), STATE_FIELDS)


@pytest.mark.parametrize("accepted", [[], [2]])
def test_finished_worlds_are_not_restored_when_episode_limit_prevents_restart(monkeypatch, accepted):
    import i4h_arena.medical.navigation_settling as module

    identity = object()
    restored = []

    class Start:
        def __init__(self, env):
            self.identity = identity

        def restore(self, ids):
            restored.append(ids.tolist())

    class Base:
        @property
        def reset_env_ids(self):
            return self._reset_env_ids

        def _reset_idx(self, ids):
            # Arena accepted only the last requested world; the first has finished.
            self._reset_env_ids = torch.cat((self._reset_env_ids, torch.tensor(accepted, dtype=torch.long)))

    class Env(module.SettledNavigationMixin, Base):
        num_envs = 3
        device = "cpu"
        _reset_env_ids = torch.tensor([0])  # Already started earlier this tick.

    monkeypatch.setattr(module, "NavigationStart", Start)
    env = Env()
    env._navigation_settled_start = Start(env)
    env._reset_idx(torch.tensor([1, 2]))
    assert restored == ([accepted] if accepted else [])


def test_missing_both_joint_target_aliases_fails_loudly():
    from i4h_arena.medical.navigation_settling import rigid_arrays

    with pytest.raises(AttributeError, match="joint_target_q"):
        rigid_arrays(None, SimpleNamespace(), None, 2)


@pytest.mark.parametrize("track_enabled", [False, True], ids=["free", "track_guidance"])
def test_legacy_snapshot_restores_moving_rod_with_gravity(track_enabled):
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
        # Gravity keeps the rod moving, so a missed history buffer shows up.
        solver=RodSolverConfig(num_substeps=1, gravity=(0, 0, -9.81)),
        device="cpu",
    )
    # Track guidance as navigation runs it: on the seeded route, distal tip free.
    guidance = (
        dict(track_path=path, track_free_distal_edges=2, track_stage="pre", track_stiffness=0.35)
        if track_enabled
        else {}
    )
    rod = CathRodSolver(
        cfg,
        num_envs=2,
        floor_z=None,
        centerline_runtime=vessel,
        track_enabled=track_enabled,
        collision_enabled=False,
        tip_num_edges=3 if track_enabled else 1,
        collision_mesh=None,
        track_start=path[0],
        track_dir=path[1] - path[0],
        track_length=0.025,
        particle_radius=0.0005,
        segment_length=0.005,
        contact_coupling_iterations=4 if track_enabled else 0,
        **guidance,
    )
    initialize_rod_state(rod, path[:6])

    def world(index):
        return rod.position_array.numpy().reshape(2, 6, 3)[index].copy()

    for _ in range(10):
        rod.step(1 / 120)
    arrays = legacy_rod_arrays(SimpleNamespace(rod=rod, vessel=vessel))
    saved = SavedRows(arrays)
    expected = [x.clone() for x in arrays]
    rod.step(1 / 120)
    truth = world(1)  # world 1's real next step from the saved state
    for _ in range(4):
        rod.step(1 / 120)
    other = [x[0].clone() for x in arrays]
    rod.reset([1])
    saved.restore(torch.tensor([1]))
    for value, snapshot, active in zip(arrays, expected, other):
        torch.testing.assert_close(value[1], snapshot[1], rtol=0, atol=0)
        torch.testing.assert_close(value[0], active, rtol=0, atol=0)
    # The restored rows must reproduce the step the saved state really took:
    # anything the list misses would show up here as a different next step.
    rod.step(1 / 120)
    np.testing.assert_allclose(world(1), truth, rtol=0, atol=1e-8)
    # ...which a reset without the restore does not.
    rod.reset([1])
    rod.step(1 / 120)
    assert np.abs(world(1) - truth).max() > 1e-6


@pytest.mark.parametrize("env_ids", [torch.tensor([1]), slice(None), None], ids=["one world", "slice", "none"])
def test_legacy_replay_reset_puts_the_settled_start_back_after_lab_writes_the_recorded_state(monkeypatch, env_ids):
    """A mounted-arm replay starts from the settled rod, not the seed Newton's solver reset leaves (NVBug 7048574).

    Lab's ``reset_to`` runs ``_reset_idx`` (the settled restore), writes the recorded articulation
    state, and ends in ``sim.forward()``. The write marks the worlds for Newton's deferred solver
    reset, which that ``forward`` runs: the rod manager re-seeds the rod. Lab also leaves the
    recorded joint state as the arm's targets.
    """
    from isaaclab.envs import ManagerBasedEnv

    from i4h_arena.envcfg.endoluminal_navigation.legacy import LegacyNavigationEnv

    rod = ["seed", "seed"]
    targets = ["settled", "settled"]
    calls = []

    class Start:
        def restore(self, ids):
            # NavigationStart.restore flushes a pending solver reset, then writes the settled history.
            calls.append(("restore", ids.tolist()))
            for world in ids.tolist():
                rod[world] = "settled"

        def restore_joint_targets(self, ids):
            calls.append(("targets", ids.tolist()))
            for world in ids.tolist():
                targets[world] = "settled"

    def lab_reset_to(self, state, env_ids, seed=None, is_relative=False):
        env_ids = slice(None) if env_ids is None else env_ids
        ids = range(2)[env_ids] if isinstance(env_ids, slice) else env_ids.tolist()
        self._navigation_settled_start.restore(torch.as_tensor(list(ids)))  # _reset_idx
        for world in ids if state["articulation"] else ():  # scene.reset_to, then sim.forward()
            rod[world], targets[world] = "seed", "recorded"
        return f"observed {rod}", {"from": "lab"}

    monkeypatch.setattr(ManagerBasedEnv, "reset_to", lab_reset_to)
    env = LegacyNavigationEnv.__new__(LegacyNavigationEnv)
    env._is_closed = True  # nothing for __del__ to close
    env.scene = SimpleNamespace(num_envs=2)
    env.sim = SimpleNamespace(device="cpu")
    env.extras = {"from": "env"}
    history = []
    env.observation_manager = SimpleNamespace(
        compute=lambda update_history: history.append(update_history) or f"observed {rod}"
    )
    env._navigation_settled_start = Start()
    worlds = [1] if isinstance(env_ids, torch.Tensor) else [0, 1]

    recorded = {"articulation": {"robot": {"joint_position": torch.zeros(1, 9)}}}
    observations, extras = env.reset_to(recorded, env_ids, is_relative=True)
    assert [rod[world] for world in worlds] == ["settled"] * len(worlds)
    assert [targets[world] for world in worlds] == ["settled"] * len(worlds)
    # Once in Lab's own reset, then again after its write, followed by the targets.
    assert calls == [("restore", worlds), ("restore", worlds), ("targets", worlds)]
    # The observations Lab computed saw the re-seeded rod; they are recomputed without a second history entry.
    assert observations == f"observed {rod}" and history == [False] and extras is env.extras

    # Before the first settling there is no start to put back; Lab's result passes through.
    del calls[:]
    env._navigation_settled_start = None
    monkeypatch.setattr(ManagerBasedEnv, "reset_to", lambda *args, **kwargs: ("lab", {}))
    assert env.reset_to(recorded, env_ids) == ("lab", {}) and calls == [] and history == [False]


def test_settled_joint_targets_replace_the_ones_a_state_reset_leaves():
    from i4h_arena.medical.navigation_settling import NavigationStart

    written = {}
    command = SimpleNamespace(
        set_position_index=lambda value, env_ids: written.update(position=(value.tolist(), env_ids.tolist())),
        set_velocity_index=lambda value, env_ids: written.update(velocity=(value.tolist(), env_ids.tolist())),
    )
    start = NavigationStart.__new__(NavigationStart)
    start.env = SimpleNamespace(scene={"robot": SimpleNamespace(actuators=SimpleNamespace(target_command=command))})
    start.joint_targets = (torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.zeros(2, 2))
    start.restore_joint_targets(torch.tensor([1]))
    assert written == {"position": ([[3.0, 4.0]], [1]), "velocity": ([[0.0, 0.0]], [1])}
    # A scene without an arm captured none.
    written.clear()
    start.joint_targets = None
    start.restore_joint_targets(torch.tensor([1]))
    assert written == {}
