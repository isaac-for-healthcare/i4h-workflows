# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kit can refresh a sensor panel during environment teardown."""

import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from i4h_arena.ui import live


@pytest.fixture
def panel(monkeypatch):
    class Environment:
        pass

    env = Environment()
    env._is_closed = False
    env.sim = SimpleNamespace(is_stopped=lambda: False, is_playing=lambda: False)
    env.common_step_counter = 1
    env.episode_length_buf = [1]
    view, window = Mock(), Mock()
    monkeypatch.setattr(live, "_env", weakref.ref(env))
    monkeypatch.setattr(live, "_view", view)
    monkeypatch.setattr(live, "_windows", [window])
    monkeypatch.setattr(live, "_subscription", object())
    monkeypatch.setattr(live, "_last_env_step", None)
    monkeypatch.setattr(live, "_last_episode_step", None)
    return env, view, window


@pytest.mark.parametrize("state", ["stopped", "closed", "collected"])
def test_shutdown_never_reads_sensor_or_episode_buffers(panel, monkeypatch, caplog, state):
    env, view, window = panel
    view.invalidate.side_effect = RuntimeError("Physics binding invalidated")
    del env.episode_length_buf
    if state == "stopped":
        env.sim.is_stopped = lambda: True
    elif state == "closed":
        env._is_closed = True
        del env.sim
    else:
        monkeypatch.setattr(live, "_env", lambda: None)

    live._refresh(None)
    live._refresh(None)

    view.invalidate.assert_not_called()
    window.update.assert_not_called()
    window.close.assert_called_once()
    assert live._subscription is None
    assert not caplog.records


@pytest.mark.parametrize("binding", [None, SimpleNamespace(physics=SimpleNamespace(valid=False))])
def test_invalid_binding_is_not_polled_and_rebinding_restores_refresh(panel, binding, caplog):
    env, view, window = panel
    env.i4h = SimpleNamespace(sim=binding)
    live._refresh(None)
    view.invalidate.assert_not_called()
    window.update.assert_not_called()
    window.close.assert_not_called()
    env.i4h.sim = SimpleNamespace(physics=SimpleNamespace(valid=True))
    live._refresh(None)
    view.invalidate.assert_called_once_with(force=False)
    window.update.assert_called_once()
    assert not caplog.records


def test_paused_panel_refreshes_once_per_step_and_on_reset(panel):
    env, view, window = panel
    live._refresh(None)
    live._refresh(None)
    view.invalidate.assert_called_once_with(force=False)
    assert window.update.call_count == 2
    env.common_step_counter += 1
    env.episode_length_buf = [0]
    live._refresh(None)
    assert view.invalidate.call_count == 3
    window.on_scene_reset.assert_called_once()
    window.close.assert_not_called()


def test_running_sensor_failures_are_still_reported(panel, caplog):
    _, view, window = panel
    view.invalidate.side_effect = RuntimeError("unexpected sensor failure")
    live._refresh(None)
    assert "sensor window refresh failed" in caplog.text
    assert "unexpected sensor failure" in caplog.text
    window.close.assert_called_once()
