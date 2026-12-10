# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Physics timing excludes rendering and sleep and never waits on CUDA events."""

from collections import deque
from types import SimpleNamespace

import pytest

from i4h_arena.medical.physics_timing import PhysicsTiming


class Clock:
    value = 0.0

    def __call__(self):
        return self.value


class Sim:
    def __init__(self, clock, playing=True):
        self.clock, self.playing = clock, playing

    def is_playing(self):
        return self.playing

    def step(self, render=False):
        self.clock.value += 0.002


def control_step(timer, sim, calls=4):
    with timer.measure(sim, SimpleNamespace(is_cuda=False), 4):
        for _ in range(calls):
            sim.step(render=False)
        sim.clock.value += 0.012  # Rendering and observations, outside physics.


def test_cpu_physics_excludes_rendering_and_rate_limiter_sleep():
    clock = Clock()
    sim = Sim(clock)
    timer = PhysicsTiming(clock=clock, warmup_steps=0)
    control_step(timer, sim)
    clock.value += 0.013  # The teleop limiter runs outside env.step.
    control_step(timer, sim)
    sample = timer.samples[-1]
    assert sample["physics_ms"] == pytest.approx(8)
    assert sample["env_ms"] == pytest.approx(20)
    assert sample["interval_s"] == pytest.approx(0.033)
    assert "2.00 ms / physics step" in timer.readout()
    assert "30.3 Hz" in timer.readout()
    assert "step" not in vars(sim)


def test_batched_physics_decimation_is_normalized_per_physics_step():
    clock = Clock()
    timer = PhysicsTiming(clock=clock, warmup_steps=0)
    control_step(timer, Sim(clock), calls=1)
    assert "0.50 ms / physics step" in timer.readout()
    assert "2.00 ms / control step" in timer.readout()


def test_warmup_reset_batches_and_paused_calls_are_excluded():
    clock = Clock()
    sim = Sim(clock)
    timer = PhysicsTiming(clock=clock, warmup_steps=1)
    control_step(timer, sim)
    assert not timer.samples
    control_step(timer, sim, calls=20)
    sim.playing = False
    control_step(timer, sim)
    assert not timer.samples
    sim.playing = True
    control_step(timer, sim)
    assert len(timer.samples) == 1
    timer.reset()
    assert not timer.samples and timer.previous_end is None


def test_exception_restores_the_original_simulation_method():
    clock = Clock()
    sim = Sim(clock)
    timer = PhysicsTiming(clock=clock, warmup_steps=0)
    with pytest.raises(RuntimeError), timer.measure(sim, SimpleNamespace(is_cuda=False), 4):
        sim.step(render=False)
        raise RuntimeError("failed step")
    assert "step" not in vars(sim) and not timer.samples


def test_cuda_results_are_polled_without_synchronizing_and_events_are_reused():
    clock = Clock()
    timer = PhysicsTiming(clock=clock, warmup_steps=0)
    events = [(SimpleNamespace(is_complete=False), SimpleNamespace(is_complete=False)) for _ in range(4)]
    synchronizations = []

    def elapsed(_start, _end, synchronize):
        synchronizations.append(synchronize)
        return 2.0

    timer.backend = SimpleNamespace(
        get_stream=lambda _device: SimpleNamespace(record_event=lambda _event: None),
        get_event_elapsed_time=elapsed,
    )
    timer.pool = deque(events)
    control_step(timer, Sim(clock))
    assert not timer.samples and len(timer.pending) == 1
    assert "waiting" in timer.readout() and synchronizations == []
    for _start, end in events:
        end.is_complete = True
    assert "8.00 ms / control step (CUDA timeline)" in timer.readout()
    assert synchronizations == [False] * 4 and len(timer.pool) == 4
