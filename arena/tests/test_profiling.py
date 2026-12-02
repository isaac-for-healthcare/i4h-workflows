# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The capture range and its NVTX phases, on CPU.

Neither the capture nor the ranges can be observed here, so with the profiler
and NVTX calls mocked these check which step the capture opens on and which
phase each part of a rollout step is ranged as.
"""

from __future__ import annotations

import sys
import types

import pytest

from i4h_arena import profiling
from i4h_arena.profiling import DEFAULT_WARMUP_STEPS, CaptureRange, captured, instrument, phase


def test_capture_is_disabled_by_default() -> None:
    """The loop calls into this every step, so the default has to cost nothing."""
    capture = CaptureRange()

    assert not capture.enabled
    assert not capture.started


def test_a_disabled_capture_never_opens() -> None:
    capture = CaptureRange(enabled=False, warmup_steps=0)

    for _ in range(5):
        capture.step()

    assert not capture.started


def test_a_disabled_capture_closes_without_a_cuda_call() -> None:
    """Closed from a ``finally``, including on a run that never stepped."""
    CaptureRange().close()


def test_disabled_phases_do_not_touch_nvtx() -> None:
    with phase("tick", enabled=False):
        pass


def test_warmup_defaults_to_the_numerical_sim_convention() -> None:
    assert DEFAULT_WARMUP_STEPS == 20
    assert CaptureRange()._warmup_steps == DEFAULT_WARMUP_STEPS


def test_a_negative_warmup_is_rejected() -> None:
    with pytest.raises(ValueError, match="warmup_steps"):
        CaptureRange(warmup_steps=-1)


def test_requesting_a_capture_without_cuda_fails_at_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rather than after a full run that produced an empty report."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="--nsys-range needs a CUDA device"):
        CaptureRange(enabled=True)


@pytest.fixture
def profiler_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record ``cudaProfilerStart``/``Stop`` instead of calling them."""
    import torch

    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda.profiler, "start", lambda: calls.append("start"))
    monkeypatch.setattr(torch.cuda.profiler, "stop", lambda: calls.append("stop"))
    return calls


@pytest.mark.parametrize("warmup", [0, 1, 3])
def test_the_capture_opens_after_exactly_the_warmup_steps(profiler_calls: list[str], warmup: int) -> None:
    capture = CaptureRange(enabled=True, warmup_steps=warmup)

    for _ in range(warmup):
        capture.open_if_warm()
        assert not capture.started
        capture.step()
    capture.open_if_warm()

    assert capture.started
    assert profiler_calls == ["start"]


def test_the_capture_opens_once_and_closes_once(profiler_calls: list[str]) -> None:
    capture = CaptureRange(enabled=True, warmup_steps=0)

    for _ in range(3):
        capture.open_if_warm()
        capture.step()
    capture.close()
    capture.close()

    assert profiler_calls == ["start", "stop"]
    assert not capture.started


def test_waiting_ticks_do_not_count_as_warmup(profiler_calls: list[str]) -> None:
    """A remote policy polling ``WAITING`` loops without stepping physics."""
    capture = CaptureRange(enabled=True, warmup_steps=2)

    for _ in range(5):
        capture.open_if_warm()
    capture.step()
    capture.open_if_warm()

    assert not capture.started
    assert profiler_calls == []


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch, profiler_calls: list[str]) -> list[str]:
    """Profiler calls and NVTX pushes and pops, in order."""
    import torch

    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda name: profiler_calls.append(f"push {name}"))
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: profiler_calls.append("pop"))
    return profiler_calls


class FakeRecorder:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def record_pre_step(self) -> None:
        self.events.append("pre_step")

    def record_post_step(self) -> None:
        self.events.append("post_step")


class FakeEnv:
    """An environment whose step runs the recorder, as Isaac Lab's does."""

    def __init__(self, events: list[str], fail: bool = False) -> None:
        self.events = events
        self.fail = fail
        self.recorder_manager = FakeRecorder(events)

    @property
    def unwrapped(self) -> FakeEnv:
        return self

    def step(self, action):
        self.recorder_manager.record_pre_step()
        if self.fail:
            raise RuntimeError("step failed")
        self.events.append("physics")
        self.recorder_manager.record_post_step()
        return action


class FakePolicy:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def get_action(self, env, obs):
        self.events.append("inference")
        return obs


def _rollout(env, policy, num_steps, num_episodes) -> None:
    for step in range(num_steps):
        env.step(policy.get_action(env, step))


def test_a_step_ranges_inference_physics_and_recording(events: list[str]) -> None:
    """Deciding an action, applying it and recording it are separable costs."""
    env, policy = FakeEnv(events), FakePolicy(events)
    instrument(env, policy, CaptureRange(enabled=True, warmup_steps=5))

    env.step(policy.get_action(env, 0))

    assert events == [
        "push tick",
        "inference",
        "pop",
        "push env.step",
        "push record",
        "pre_step",
        "pop",
        "physics",
        "push record",
        "post_step",
        "pop",
        "pop",
    ]


def test_the_capture_opens_before_the_tick_it_records(events: list[str]) -> None:
    """Opened after ``tick`` instead, a warmup of zero would miss the first step's tick."""
    env, policy = FakeEnv(events), FakePolicy(events)
    instrument(env, policy, CaptureRange(enabled=True, warmup_steps=0))

    policy.get_action(env, 0)

    assert events[:2] == ["start", "push tick"]


def test_a_failed_step_is_not_counted_as_warmup(events: list[str]) -> None:
    capture = CaptureRange(enabled=True, warmup_steps=1)
    env, policy = FakeEnv(events, fail=True), FakePolicy(events)
    instrument(env, policy, capture)

    with pytest.raises(RuntimeError, match="step failed"):
        env.step(policy.get_action(env, 0))
    policy.get_action(env, 1)

    assert not capture.started
    assert "start" not in events
    assert sum(event.startswith("push") for event in events) == events.count("pop")


def test_a_captured_rollout_opens_after_warmup_and_closes_once(events: list[str]) -> None:
    env, policy = FakeEnv(events), FakePolicy(events)

    captured(_rollout, warmup_steps=2)(env, policy, 4, None)

    ticks = [index for index, event in enumerate(events) if event == "push tick"]
    assert len(ticks) == 4
    assert events.count("start") == events.count("stop") == 1
    assert events[ticks[2] - 1] == "start"
    assert events[-1] == "stop"


def test_a_failed_rollout_still_closes_the_capture(events: list[str]) -> None:
    def failing(env, policy, num_steps, num_episodes):
        policy.get_action(env, 0)
        raise RuntimeError("rollout failed")

    with pytest.raises(RuntimeError, match="rollout failed"):
        captured(failing, warmup_steps=0)(FakeEnv(events), FakePolicy(events), None, 1)

    assert events[0] == "start" and events[-1] == "stop"


def test_main_runs_arenas_policy_runner_with_a_captured_rollout(monkeypatch: pytest.MonkeyPatch) -> None:
    rollout = types.ModuleType(profiling.ROLLOUT)
    rollout.rollout_policy = _rollout
    monkeypatch.setitem(sys.modules, profiling.ROLLOUT, rollout)
    monkeypatch.setenv(profiling.WARMUP_ENV, "7")
    ran: list[tuple[str, str, object]] = []
    monkeypatch.setattr(
        profiling.runpy,
        "run_module",
        lambda name, run_name, alter_sys: ran.append((name, run_name, rollout.rollout_policy)),
    )

    profiling.main()

    assert ran == [(profiling.POLICY_RUNNER, "__main__", rollout.rollout_policy)]
    assert rollout.rollout_policy is not _rollout
    assert rollout.rollout_policy.__wrapped__ is _rollout


def test_shared_phases_are_opt_in_nested_and_restore_after_failure(events):
    with phase("disabled"):
        pass
    assert events == []
    with pytest.raises(RuntimeError), profiling.phases_enabled():
        with phase("catheter.control"):
            with profiling.phases_enabled(False), phase("disabled"):
                pass
            with phase("fluoroscopy.inputs"):
                raise RuntimeError("test")
    with phase("disabled"):
        pass
    assert events == ["push catheter.control", "push fluoroscopy.inputs", "pop", "pop"]


def test_module_entrypoint_uses_canonical_shared_phase_state(monkeypatch):
    """-m must not instrument from a second __main__ copy of the ContextVar."""
    import runpy

    calls = []
    monkeypatch.setattr(profiling, "main", lambda: calls.append(profiling._PHASES_ENABLED))
    monkeypatch.setattr(
        profiling.importlib, "import_module", lambda name: pytest.fail("entrypoint used a second module")
    )
    with pytest.warns(RuntimeWarning, match="found in sys.modules"):
        runpy.run_module("i4h_arena.profiling", run_name="__main__")
    assert calls == [profiling._PHASES_ENABLED]
