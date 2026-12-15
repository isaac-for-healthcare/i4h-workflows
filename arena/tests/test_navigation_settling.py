# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Settled resets preserve selected physical history and leave active worlds alone."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from i4h_endoluminal.settling import settle

from i4h_arena.medical.navigation_settling import SavedRows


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
