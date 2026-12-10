# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Physics-only timing around Lab's render-free simulation calls.

CUDA events bracket each simulation call on Warp's device stream, outside the
captured graph. Polling reads only completed events and never synchronizes the
device. An interval includes dispatch gaps, not just the sum of kernel times.
"""

from collections import deque
from contextlib import contextmanager
from time import perf_counter


class PhysicsTiming:
    def __init__(self, *, clock=perf_counter, warmup_steps=5):
        self.clock = clock
        self.warmup_steps = warmup_steps
        self.samples = deque(maxlen=30)
        self.pending = deque()
        self.pool = deque()
        self.backend = None
        self.epoch = 0
        self.steps = 0
        self.previous_end = None

    def reset(self):
        self.epoch += 1
        self.steps = 0
        self.previous_end = None
        self.samples.clear()

    def _initialize_events(self, device, decimation):
        if self.backend is None and device.is_cuda:
            import warp as wp

            self.backend = wp
            self.pool.extend(
                (wp.Event(device, enable_timing=True), wp.Event(device, enable_timing=True))
                for _ in range(2 * decimation)
            )

    def poll(self):
        while self.pending:
            sample, events = self.pending[0]
            if not all(end.is_complete for _start, end in events):
                break
            self.pending.popleft()
            sample["physics_ms"] = sum(
                self.backend.get_event_elapsed_time(start, end, synchronize=False) for start, end in events
            )
            self.pool.extend(events)
            if sample.pop("epoch") == self.epoch and sample.pop("valid"):
                self.samples.append(sample)

    @contextmanager
    def measure(self, sim, device, decimation):
        self.poll()
        self._initialize_events(device, decimation)
        original = sim.step
        override = vars(sim).get("step")
        events = []
        physics_ms = 0.0
        calls = 0
        valid = True

        def step(*args, **kwargs):
            nonlocal calls, valid, physics_ms
            calls += 1
            # Paused steps can wait and pump Kit; exclude them from physics timing.
            valid = valid and sim.is_playing() and not kwargs.get("render", True)
            pair = self.pool.popleft() if self.backend is not None and self.pool else None
            if self.backend is not None and pair is None:
                valid = False
            if pair is not None:
                self.backend.get_stream(device).record_event(pair[0])
            started = self.clock()
            try:
                return original(*args, **kwargs)
            finally:
                physics_ms += 1000 * (self.clock() - started)
                if pair is not None:
                    self.backend.get_stream(device).record_event(pair[1])
                    events.append(pair)

        started = self.clock()
        sim.step = step
        succeeded = False
        try:
            yield
            succeeded = True
        finally:
            if override is None:
                del sim.step
            else:
                sim.step = override
            ended = self.clock()
            interval = ended - self.previous_end if self.previous_end is not None else None
            self.previous_end = ended
            self.steps += 1
            # Automatic settling/reset steps must not inflate ordinary-step samples.
            valid = valid and succeeded and calls in (1, decimation) and self.steps > self.warmup_steps
            sample = {
                "epoch": self.epoch,
                "valid": valid,
                "decimation": decimation,
                "physics_ms": physics_ms,
                "env_ms": 1000 * (ended - started),
                "interval_s": interval if interval is not None and 0 < interval < 1 else None,
            }
            if events:
                self.pending.append((sample, events))
            elif valid and self.backend is None:
                sample.pop("epoch")
                sample.pop("valid")
                self.samples.append(sample)

    def readout(self):
        self.poll()
        if not self.samples:
            return "Physics timing: waiting for steady steps..."
        count = len(self.samples)
        physics = sum(s["physics_ms"] for s in self.samples) / count
        per_step = sum(s["physics_ms"] / s["decimation"] for s in self.samples) / count
        env_ms = sum(s["env_ms"] for s in self.samples) / count
        intervals = [s["interval_s"] for s in self.samples if s["interval_s"] is not None]
        rate = f"{len(intervals) / sum(intervals):.1f} Hz" if intervals else "waiting"
        method = "CUDA timeline" if self.backend is not None else "CPU wall"
        return (
            f"Physics: {per_step:.2f} ms / physics step\n"
            f"Physics: {physics:.2f} ms / control step ({method})\n"
            f"env.step: {env_ms:.2f} ms wall | Actual control: {rate}"
        )
