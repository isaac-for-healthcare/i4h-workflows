# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Solver edits are validated, deferred, prepared, and rolled back on failure."""

from types import SimpleNamespace

import pytest

from i4h_arena.medical.solver_settings import NumericalSolverSettings


def make_settings():
    contact = type("GraphContainment", (), {})()
    contact.iterations = 2
    wall = type("RodPbd", (), {})()
    wall.body, wall.sweeps = SimpleNamespace(name="lumen"), 4
    binding = SimpleNamespace(substeps=1, iterations=32, dt=1 / 120)
    prepared = []

    def prepare():
        prepared.append((binding.substeps, binding.iterations, contact.iterations, wall.sweeps))
        if binding.iterations == 99:
            raise RuntimeError("capture failed")

    binding.prepare = prepare
    case = {"sim": {}, "systems": [{"type": "graph_containment"}, {"type": "rod_pbd", "body": "lumen"}]}
    invalidated = []
    env = SimpleNamespace(
        i4h=SimpleNamespace(
            physics=binding,
            systems=[contact, wall],
            sync_views=lambda: None,
            solver_cfg=SimpleNamespace(case=case),
        ),
        num_envs=2,
        cfg=SimpleNamespace(decimation=4),
        invalidate_navigation_start=lambda: invalidated.append(True),
        reset=lambda: invalidated.append("reset"),
    )
    return NumericalSolverSettings(env), prepared, invalidated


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
