# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU probes of the Arena callback and display lifecycle, without importing Kit."""

import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "arena/i4h_arena/envcfg/coupled_poke.py"


def load_node(name, namespace, *, parent=None):
    tree = ast.parse(SOURCE.read_text())
    nodes = (
        tree.body if parent is None else next(node for node in tree.body if getattr(node, "name", None) == parent).body
    )
    node = next(node for node in nodes if getattr(node, "name", None) == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("profile", ["block", "chole"])
@pytest.mark.parametrize("cameras", [False, True])
def test_callback_preserves_builder_composed_observations_and_recorders(profile, cameras):
    camera_group = SimpleNamespace(room=object()) if cameras else None
    observations = SimpleNamespace(policy=object(), camera_obs=camera_group)
    recorders = object()
    cfg = SimpleNamespace(
        observations=observations, recorders=recorders, sim=SimpleNamespace(), viewer=SimpleNamespace()
    )
    authored = SimpleNamespace(
        robot_model="star",
        one_way=False,
        profile=profile,
        teleop=False,
        decimation=2,
        episode_length_s=5.0,
        target_depth=0.003,
        depth_tolerance=0.0015,
        max_depth=0.01,
        max_tool_depth=0.02,
        compute_final_obs=True,
        sim=SimpleNamespace(dt=1 / 60, render_interval=2, gravity=(0, 0, -9.81), physics=object()),
    )
    namespace = dict(
        copy=copy,
        authored=authored,
        ObservationsCfg=SimpleNamespace,
        TerminationsCfg=SimpleNamespace,
        RewardsCfg=SimpleNamespace,
        ActionsCfg=SimpleNamespace,
    )
    configure = load_node("configure", namespace, parent="make_environment")
    assert configure(cfg) is cfg
    assert cfg.observations is observations
    assert cfg.observations.camera_obs is camera_group
    assert cfg.recorders is recorders
    assert cfg.profile == profile


def test_embodiment_installs_action_state_terms_with_and_without_trajectories():
    calls = []
    trajectory = object()

    class Base:
        def get_recorder_term_cfg(self, requested):
            calls.append(requested)
            return trajectory if requested else None

    def action_state_recorders(terms):
        return SimpleNamespace(actions=object(), initial_state=object(), trajectories=terms)

    namespace = dict(EmbodimentBase=Base, action_state_recorders=action_state_recorders)
    cls = load_node("PokeStar", namespace)
    instance = object.__new__(cls)
    for requested in [False, True]:
        result = instance.get_recorder_term_cfg(requested)
        assert result.actions is not None and result.initial_state is not None
        assert result.trajectories is (trajectory if requested else None)
    assert calls == [False, True]


def display_classes():
    class Parent:
        def _reset_idx(self, ids):
            self.positions[ids] = self.rest[ids]

    namespace = dict(
        PokeRuntimeMixin=Parent,
        I4hHostMixin=type("Host", (), {}),
        IsaacLabArenaManagerBasedRLEnv=type("Arena", (), {}),
        RecorderTerm=object,
    )
    env_cls = load_node("CoupledPokeEnv", namespace)
    term_cls = load_node("PokeDisplaySync", namespace)
    return env_cls, term_cls


def test_post_physics_sync_precedes_render_and_selected_auto_reset_observations():
    env_cls, term_cls = display_classes()
    env = object.__new__(env_cls)
    env.rest = np.zeros((2, 4, 3))
    env.positions = np.ones_like(env.rest)
    displayed = np.zeros_like(env.rest)
    env.poke_display = SimpleNamespace(update=lambda: np.copyto(displayed, env.positions))
    term = object.__new__(term_cls)
    term._env = env

    # Lab invokes this public recorder hook after physics and before rendering.
    env.positions += 2
    assert term.record_post_physics_decimation_step() == (None, None)
    np.testing.assert_array_equal(displayed, env.positions)
    untouched = displayed[1].copy()
    env._reset_idx([0])  # automatic and selected resets share this hook
    np.testing.assert_array_equal(displayed[0], env.rest[0])
    np.testing.assert_array_equal(displayed[1], untouched)
    np.testing.assert_array_equal(displayed, env.positions)
    env.positions += 1
    env._reset_idx(slice(None))  # explicit full reset before its render/observations
    np.testing.assert_array_equal(displayed, env.rest)


def test_initialization_reset_is_safe_before_the_display_exists():
    env_cls, _ = display_classes()
    env = object.__new__(env_cls)
    env.positions = np.ones((2, 4, 3))
    env.rest = np.zeros_like(env.positions)
    env.poke_display = None
    env._reset_idx([0])
    np.testing.assert_array_equal(env.positions[0], env.rest[0])
