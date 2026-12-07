# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Nsight Systems capture of a rollout's steady-state steps.

``nsys profile`` over a whole workflow run is dominated by what the run spends
most of its wall clock on, which is Kit booting, assets loading and kernels
compiling on first use. None of that is the per-step cost anyone profiling a
workflow is asking about. ``run.sh --nsys-range`` instead launches IsaacLab-Arena's
policy runner through this module, which brackets the rollout's steps with
``cudaProfilerStart``/``cudaProfilerStop`` so that

    nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
        ./run.sh <workflow> --nsys-range

records only the steps after warmup, and ``--nsys-warmup`` chooses how many
steps warmup is. ``--capture-range-end=stop`` lets the run finish after the
capture closes; nsys's default ends the application in ``cudaProfilerStop``.

The phase ranges exist because the per-step cost has to be *attributed* to be
actionable. A catheter environment steps an XPBD rod against a deformable
vessel and renders fluoroscopy, and the open question for vectorized RL is
which of those dominates -- a kernel timeline alone does not say which phase a
kernel was launched from. The rollout's ``policy.get_action`` is ranged as
``tick``, its ``env.step`` as ``env.step``, and the recorder's hooks inside that
step as ``record``.

Arena's runner is left unchanged: :func:`main` replaces its ``rollout_policy``
before running it. Shared domain phases remain disabled unless that profiled rollout activates them.
"""

from __future__ import annotations

import functools
import importlib
import os
import runpy
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterator

#: Steps skipped before the capture opens. Twenty is the same default the
#: numerical_sim runner uses for its untimed steps, and it is enough to clear
#: first-use kernel compilation and lazy tensor allocation in the task terms.
DEFAULT_WARMUP_STEPS = 20

#: How ``run.sh`` passes ``--nsys-warmup``. Arena's runner rejects arguments it
#: does not know, so the warmup cannot travel on its command line.
WARMUP_ENV = "I4H_NSYS_WARMUP"

POLICY_RUNNER = "isaaclab_arena.evaluation.policy_runner"
ROLLOUT = "isaaclab_arena.evaluation.rollout"

#: Isaac Lab's recorder hooks, which ``env.step`` and its resets call.
RECORDER_HOOKS = ("record_pre_step", "record_post_step", "record_pre_reset", "record_post_reset")


_PHASES_ENABLED = ContextVar("i4h_profiling_phases", default=False)


@contextmanager
def phases_enabled(enabled=True):
    """Scope shared phase instrumentation to an explicitly profiled rollout."""
    token = _PHASES_ENABLED.set(enabled)
    try:
        yield
    finally:
        _PHASES_ENABLED.reset(token)


@contextmanager
def phase(name: str, *, enabled: bool | None = None) -> Iterator[None]:
    """Mark ``name`` as an NVTX range for the duration of the block.

    Disabled, this is a bare yield that costs neither a CUDA call nor an import.
    """
    if enabled is None:
        enabled = _PHASES_ENABLED.get()
    if not enabled:
        yield
        return
    import torch

    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


class CaptureRange:
    """Opens the profiler's capture range once stepping reaches steady state.

    The range is global to the process, as ``cudaProfilerStart`` is, so this
    counts steps across every episode rather than restarting per episode. A run
    that is reset and stepped again stays inside one capture, which is what
    makes episode boundaries visible in the timeline instead of absent from it.
    """

    def __init__(self, *, enabled: bool = False, warmup_steps: int = DEFAULT_WARMUP_STEPS) -> None:
        """
        Args:
            enabled: Whether ``--nsys-range`` was passed. False makes every
                method a no-op.
            warmup_steps: Steps to skip before opening the capture.

        Raises:
            ValueError: ``warmup_steps`` is negative.
            RuntimeError: Profiling was requested without a CUDA device, which
                would otherwise produce an empty report after a full run.
        """
        warmup_steps = int(warmup_steps)
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")
        self._enabled = bool(enabled)
        self._warmup_steps = warmup_steps
        self._steps = 0
        self._started = False
        if self._enabled:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("--nsys-range needs a CUDA device; none is available")

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def started(self) -> bool:
        """Whether the capture range is currently open."""
        return self._started

    def step(self) -> None:
        """Count one completed environment step toward warmup."""
        if not self._enabled or self._started:
            return
        self._steps += 1

    def open_if_warm(self) -> None:
        """Open the capture once ``warmup_steps`` steps have completed.

        Called before each ``tick``, so the capture holds whole steps: the first
        one recorded is step ``warmup_steps + 1``, tick included, and a warmup of
        zero records the first tick.
        """
        if not self._enabled or self._started or self._steps < self._warmup_steps:
            return
        import torch

        torch.cuda.profiler.start()
        self._started = True
        print(f"[i4h] nsys capture range opened after {self._warmup_steps} warmup steps", flush=True)

    def close(self) -> None:
        """Close the capture range if it was opened.

        Idempotent, because the rollout closes this from a ``finally`` and an
        aborted run may have never reached the threshold at all.
        """
        if not self._started:
            return
        import torch

        torch.cuda.profiler.stop()
        self._started = False
        print("[i4h] nsys capture range closed", flush=True)


def instrument(env: Any, policy: Any, capture: CaptureRange) -> None:
    """Range the rollout's phases on these instances and count its steps.

    ``record`` nests inside ``env.step``, because Isaac Lab's recorder runs from
    within the step and its resets.
    """
    get_action, step = policy.get_action, env.step

    def ranged_get_action(*args, **kwargs):
        capture.open_if_warm()
        with phase("tick", enabled=capture.enabled):
            return get_action(*args, **kwargs)

    def ranged_step(*args, **kwargs):
        with phase("env.step", enabled=capture.enabled):
            result = step(*args, **kwargs)
        # Counted after the step returns, so a failed step is not warmup.
        capture.step()
        return result

    policy.get_action = ranged_get_action
    env.step = ranged_step
    recorder = getattr(env.unwrapped, "recorder_manager", None)
    for name in RECORDER_HOOKS:
        hook = getattr(recorder, name, None)
        if hook is not None:
            setattr(recorder, name, _ranged("record", hook, enabled=capture.enabled))


def _ranged(name: str, function: Callable, *, enabled: bool) -> Callable:
    @functools.wraps(function)
    def ranged(*args, **kwargs):
        with phase(name, enabled=enabled):
            return function(*args, **kwargs)

    return ranged


def captured(rollout_policy: Callable, warmup_steps: int) -> Callable:
    """``rollout_policy``, with its steps ranged and captured after warmup."""

    @functools.wraps(rollout_policy)
    def rollout(env, policy, num_steps, num_episodes):
        capture = CaptureRange(enabled=True, warmup_steps=warmup_steps)
        instrument(env, policy, capture)
        try:
            with phases_enabled():
                return rollout_policy(env, policy, num_steps, num_episodes)
        finally:
            # Before Arena closes the environment, so teardown is not reported as stepping cost.
            capture.close()

    return rollout


def main() -> None:
    """Run Arena's policy runner, unchanged apart from a captured rollout."""
    rollout = importlib.import_module(ROLLOUT)
    rollout.rollout_policy = captured(rollout.rollout_policy, int(os.environ.get(WARMUP_ENV, DEFAULT_WARMUP_STEPS)))
    runpy.run_module(POLICY_RUNNER, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    # -m executes this file as __main__. Domain modules import the canonical
    # package name, so use that same module's phase state for the rollout too.
    from i4h_arena.profiling import main as profile_main

    profile_main()
