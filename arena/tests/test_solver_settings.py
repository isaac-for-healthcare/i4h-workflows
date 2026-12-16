# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Solver edits are validated, deferred, prepared, and rolled back on failure."""

import ast
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from i4h_arena.medical.solver_settings import NumericalSolverSettings


def make_settings():
    contact = type("GraphContainment", (), {})()
    contact.iterations = 2
    wall = type("RodPbd", (), {})()
    wall.body, wall.sweeps = SimpleNamespace(name="lumen"), 4
    binding = SimpleNamespace(substeps=1, iterations=32, dt=1 / 120, valid=True)
    prepared = []

    def prepare():
        prepared.append((binding.substeps, binding.iterations, contact.iterations, wall.sweeps))
        if binding.iterations == 99:
            raise RuntimeError("capture failed")

    binding.prepare = prepare
    case = {"sim": {}, "systems": [{"type": "graph_containment"}, {"type": "rod_pbd", "body": "lumen"}]}
    invalidated = []

    def invalidate():
        invalidated.append(True)
        env._navigation_settled_start = None

    def reset():
        invalidated.append("reset")
        return {"position": "fresh"}, env.extras

    env = SimpleNamespace(
        i4h=SimpleNamespace(
            sim=SimpleNamespace(physics=binding),
            physics=binding,
            systems=[contact, wall],
            sync_views=lambda: None,
            solver_cfg=SimpleNamespace(case=case),
        ),
        num_envs=2,
        cfg=SimpleNamespace(decimation=4),
        invalidate_navigation_start=invalidate,
        reset=reset,
        extras={},
        _navigation_settled_start=SimpleNamespace(restore=lambda ids: None),
    )
    return NumericalSolverSettings(env), prepared, invalidated


@pytest.mark.parametrize("error", ["did not settle", "invalid catheter/vessel state during settling"])
def test_failed_settling_restores_case_and_start_with_one_native_reset(error):
    settings, prepared, _ = make_settings()
    env = settings.env
    case = env.i4h.solver_cfg.case
    # Include existing values and unrelated fields; rollback must preserve both.
    case["sim"].update(substeps=1, iterations=32, dt=1 / 120)
    case["systems"][0]["iterations"] = 2
    case["systems"][1]["sweeps"] = 4
    before_case, before_values = deepcopy(case), settings.values()
    restored = []
    previous_start = env._navigation_settled_start
    previous_start.restore = lambda ids: restored.append(ids)
    resets = []

    def reset():
        resets.append(True)
        assert env._navigation_settled_start is None
        assert settings.recover_settling(RuntimeError(error), [0, 1])
        assert env._navigation_settled_start is previous_start
        return {"position": "restored"}, env.extras

    env.reset = reset
    settings.queue(dict(before_values, substeps=2, iterations=1, contact_iterations=1, vessel_sweeps=1))
    assert settings.apply_pending()[0] == {"position": "restored"}
    assert settings.values() == before_values and case == before_case
    assert prepared == [(2, 1, 1, 1), (1, 32, 2, 4)]
    assert restored == [[0, 1]] and len(resets) == 1
    assert settings.revision == 0 and settings.pending is None
    assert settings.status == f"Not applied: {error}"
    assert not settings.recover_settling(RuntimeError("later unrelated failure"), [0])


def test_failed_rollback_is_reported_instead_of_claiming_success():
    settings, _, _ = make_settings()
    settings.queue(dict(settings.values(), iterations=99))
    settings.env.i4h.physics.prepare = lambda: (_ for _ in ()).throw(RuntimeError("device unavailable"))
    with pytest.raises(RuntimeError, match="recovery failed: device unavailable"):
        settings.apply_pending()
    assert settings.revision == 0


def test_settling_failure_completes_native_reset_hooks_once(monkeypatch):
    import i4h_endoluminal.settling as settling

    import i4h_arena.medical.navigation_settling as module

    settings, _, _ = make_settings()
    events = []

    class Arena:
        def _reset_idx(self, ids):
            events.append("episode boundary")
            self.reset_env_ids = torch.arange(self.num_envs)

    class Env(module.SettledNavigationMixin, Arena):
        def reset(self):
            self.reset_env_ids = torch.empty(0, dtype=torch.long)
            self._reset_idx(slice(None))
            events.append("post reset hooks")
            return {"position": "restored"}, self.extras

    env = Env()
    env.__dict__.update({key: value for key, value in vars(settings.env).items() if key != "reset"})
    env.device = "cpu"
    env.cfg.sim = SimpleNamespace(dt=1 / 120)
    env.scene = env.sim = SimpleNamespace()
    env.solver_settings = settings
    settings.env = env
    env.invalidate_navigation_start = lambda: setattr(env, "_navigation_settled_start", None)
    env._navigation_settled_start.restore = lambda ids: events.append(("restore", ids.tolist()))
    monkeypatch.setattr(module, "NavigationStart", lambda env: SimpleNamespace(positions=lambda: None))

    def fail(*args, **kwargs):
        raise RuntimeError("did not settle")

    monkeypatch.setattr(settling, "settle", fail)
    settings.queue(dict(settings.values(), iterations=1))
    assert settings.apply_pending()[0] == {"position": "restored"}
    assert events == ["episode boundary", ("restore", [0, 1]), "post reset hooks"]
    assert settings.values()["iterations"] == 32
    assert settings.status == "Not applied: did not settle"


@pytest.mark.parametrize("guard", ["recording", "episode_limit", "not_settled"])
def test_session_guards_are_rechecked_before_apply(guard):
    settings, prepared, _ = make_settings()
    settings.queue(dict(settings.values(), iterations=8))
    if guard == "recording":
        settings.env.recorder_manager = SimpleNamespace(cfg=SimpleNamespace(recording_enabled=True))
    elif guard == "episode_limit":
        settings.env._episode_limit = 10
    else:
        settings.env._navigation_settled_start = None
    settings.apply_pending()
    assert not prepared and settings.pending is None
    assert settings.status.startswith("Not applied:")
    with pytest.raises(ValueError):
        settings.queue(settings.values())


def navigation_env_type():
    # Exercise the production step method without importing Kit or constructing a scene.
    source = Path(__file__).parents[1] / "i4h_arena/envcfg/endoluminal_navigation/numerical.py"
    tree = ast.parse(source.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "NumericalNavigationEnv")
    node.bases = [ast.Name(id="Base", ctx=ast.Load())]
    node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "step"]

    class Base:
        def step(self, action):
            self.actions.append(action)
            return "normal step"

    namespace = {"Base": Base}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(source), "exec"), namespace)
    return namespace["NumericalNavigationEnv"]


@pytest.mark.parametrize("reset", [True, False])
def test_step_reports_reset_observations_and_discards_only_stale_actions(reset):
    env = object.__new__(navigation_env_type())
    env.actions = []
    env.extras = {"navigation_terminal": "stale", "solver_settings_reset": True}
    env.reward_buf = torch.ones(2)
    env.reset_buf = torch.zeros(2, dtype=torch.bool)
    env.reset_terminated = torch.zeros(2, dtype=torch.bool)
    env.reset_time_outs = torch.ones(2, dtype=torch.bool)
    env.episode_length_buf = torch.zeros(2, dtype=torch.long)
    env.common_step_counter = 41
    env.sim, env.cfg = object(), SimpleNamespace(decimation=4)
    env.i4h = SimpleNamespace(scene=SimpleNamespace(device="cpu"))
    result = ({"position": "fresh"}, env.extras) if reset else None
    env.solver_settings = SimpleNamespace(
        apply_pending=lambda: result,
        timing=SimpleNamespace(measure=lambda *args: nullcontext()),
    )
    outcome = env.step("stale action")
    if reset:
        observations, rewards, terminated, truncated, extras = outcome
        assert observations == {"position": "fresh"}
        assert rewards.tolist() == [0, 0]
        assert terminated.all() and not truncated.any() and env.reset_buf.all()
        assert extras["solver_settings_reset"] and not env.actions
        assert "navigation_terminal" not in extras
        assert env.episode_length_buf.tolist() == [0, 0] and env.common_step_counter == 41
        env.solver_settings.apply_pending = lambda: None
        assert env.step("fresh action") == "normal step"
        assert env.actions == ["fresh action"] and "solver_settings_reset" not in env.extras
    else:
        assert outcome == "normal step" and env.actions == ["stale action"]
        assert "solver_settings_reset" not in env.extras


def test_changes_wait_for_step_boundary_and_prepare_together():
    settings, prepared, invalidated = make_settings()
    values = {"substeps": 2, "iterations": 8, "contact_iterations": 3, "vessel_sweeps": 6}
    settings.queue(values)
    assert settings.values()["substeps"] == 1 and prepared == []
    settings.apply_pending()
    assert settings.values() == values
    assert prepared == [(2, 8, 3, 6)] and invalidated == [True, "reset"]
    assert settings.env.i4h.solver_cfg.case["sim"] == {"substeps": 2, "iterations": 8}
    settings.apply_pending()
    assert len(prepared) == 1
    assert "Physics: 120 Hz | Control: 30 Hz" in settings.readout()
    assert "4.167 ms" in settings.readout()


def test_failed_preparation_restores_all_settings_and_keeps_old_reset_start():
    settings, prepared, invalidated = make_settings()
    before = settings.values()
    settings.queue(dict(before, substeps=2, iterations=99, contact_iterations=3))
    settings.apply_pending()
    assert settings.values() == before
    assert len(prepared) == 2 and invalidated == []
    assert settings.env.i4h.solver_cfg.case["sim"] == {}
    assert "Not applied: capture failed" == settings.status


@pytest.mark.parametrize("value", [0, -1, 33, 1.5, True])
def test_invalid_substeps_never_mutate_physics(value):
    settings, prepared, _ = make_settings()
    with pytest.raises(ValueError, match="Physics substeps"):
        settings.queue(dict(settings.values(), substeps=value))
    assert prepared == [] and settings.pending is None


def test_recording_cannot_mix_solver_configurations():
    settings, prepared, _ = make_settings()
    settings.env.recorder_manager = SimpleNamespace(cfg=SimpleNamespace(recording_enabled=True))
    with pytest.raises(ValueError, match="without recording"):
        settings.queue(dict(settings.values(), iterations=16))
    assert prepared == []


def test_nonrecording_teleop_progress_hook_does_not_block_tuning():
    settings, prepared, _ = make_settings()
    settings.env.recorder_manager = SimpleNamespace(
        active_terms=["progress_hook"], cfg=SimpleNamespace(recording_enabled=False)
    )
    settings.queue(dict(settings.values(), substeps=2))
    settings.apply_pending()
    assert prepared[0][0] == 2


def make_window(settings):
    from i4h_arena.ui.solver_settings_window import SolverSettingsWindow

    class Model:
        def __init__(self, value):
            self.as_int = value

        def set_value(self, value):
            self.as_int = value

    window = object.__new__(SolverSettingsWindow)
    window.settings = settings
    window.models = {key: Model(value) for key, value in settings.values().items()}
    window._revision = settings.revision
    window._readout = SimpleNamespace(text="")
    window._timing = SimpleNamespace(text="")
    window._status = SimpleNamespace(text="")
    return window


def test_episode_reset_preserves_drafts_until_explicit_reload():
    settings, _, _ = make_settings()
    window = make_window(settings)
    window.models["iterations"].set_value(16)
    window.on_scene_reset()
    window.update()
    assert window.models["iterations"].as_int == 16
    assert settings.values()["iterations"] == 32
    window.reload()
    assert window.models["iterations"].as_int == 32


def test_successful_apply_reloads_the_applied_values_after_reset():
    settings, _, _ = make_settings()
    window = make_window(settings)
    window.models["iterations"].set_value(16)
    window.apply()
    settings.env.reset = window.on_scene_reset
    settings.apply_pending()
    # The next UI refresh reflects the applied revision, including when a draft
    # changed again after submission but before the physics step applied it.
    window.models["iterations"].set_value(8)
    window.update()
    assert settings.values()["iterations"] == 16
    assert window.models["iterations"].as_int == 16


def test_failed_apply_keeps_the_draft_available_for_correction():
    settings, _, _ = make_settings()
    window = make_window(settings)
    window.models["iterations"].set_value(99)
    window.apply()
    settings.apply_pending()
    window.update()
    assert settings.values()["iterations"] == 32
    assert window.models["iterations"].as_int == 99
    assert window._status.text == "Not applied: capture failed"


def invalidate_binding(settings):
    """What I4hHostMixin.close and the construction context do: the binding goes invalid and reads raise."""

    class Component(SimpleNamespace):
        def _live(self):
            if not self.sim.physics.valid:
                raise RuntimeError("Physics binding invalidated by stop, hard rebuild, failure or close; bind again")
            return self.sim

        physics = property(lambda self: self._live().physics)
        systems = property(lambda self: self._live().systems)

    binding = settings.env.i4h.physics
    binding.valid, binding.physics = False, binding
    settings.env.i4h = Component(sim=SimpleNamespace(physics=binding, systems=settings.env.i4h.systems))
    return binding


def test_panel_refresh_survives_an_invalidated_solver_binding():
    """Kit refreshes the panel after the env closed its binding; the window must not read through it."""
    settings, _, _ = make_settings()
    window = make_window(settings)
    window.update()
    shown = window._readout.text
    assert shown.startswith("Numerical / Newton")

    binding = invalidate_binding(settings)
    with pytest.raises(RuntimeError, match="Physics binding invalidated"):
        settings.readout()
    settings.status = "closing"
    window.models["iterations"].set_value(16)
    settings.revision += 1  # a reload is due, and must wait as well
    window.update()
    assert window._readout.text == shown and window._status.text == "closing"
    assert window.models["iterations"].as_int == 16 and not settings.live()
    window.reload()
    assert window.models["iterations"].as_int == 16
    # The Apply button reports it instead of raising into Kit's callback.
    window.apply()
    assert settings.pending is None and settings.status == "The solver is not running; nothing to apply."

    # Bound again (a hard rebuild): the panel reads the solver and reloads the active values.
    binding.valid = True
    window.update()
    assert settings.live() and window.models["iterations"].as_int == 32 and window._readout.text == shown


def test_live_refresh_keeps_the_panel_through_an_invalidated_binding(monkeypatch, caplog):
    from i4h_arena.ui import live

    settings, _, _ = make_settings()
    window = make_window(settings)
    closed = []
    window.close = lambda: closed.append(True)
    env = settings.env
    env.sim = SimpleNamespace(is_stopped=lambda: False)
    env.common_step_counter, env.episode_length_buf = 3, torch.tensor([3])
    monkeypatch.setattr(live, "_env", lambda: env)
    monkeypatch.setattr(live, "_windows", [window])
    monkeypatch.setattr(live, "_view", None)
    monkeypatch.setattr(live, "_last_episode_step", None)
    invalidate_binding(settings)
    with caplog.at_level("ERROR", logger="i4h_arena.ui.live"):
        live._refresh(None)
    assert not caplog.records, caplog.text
    assert not closed and live._windows == [window]


def test_a_solver_binding_reports_validity_the_way_the_panel_reads_it():
    """Pins the Numerical Sim attributes NumericalSolverSettings.live reads; a rename fails here, not at close."""
    from i4h_isaaclab.component import I4hComponent
    from i4h_physics.bindings import PhysicsBinding

    component = I4hComponent(solver_cfg=object())
    settings = NumericalSolverSettings(SimpleNamespace(i4h=component))
    assert component.sim is None and not settings.live()
    binding = PhysicsBinding.__new__(PhysicsBinding)
    binding.valid = True
    component.sim = binding
    assert component.physics is binding and settings.live()
    binding.invalidate()
    assert not settings.live()
    with pytest.raises(RuntimeError, match="invalidated"):
        component.physics
