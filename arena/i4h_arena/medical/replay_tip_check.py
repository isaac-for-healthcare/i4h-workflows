# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare a replayed catheter tip path with the one its recording stored.

Isaac Lab's ``replay_demos.py`` records nothing and its ``--validate_states`` compares only the
scene state, which holds no catheter rod. ``run.sh`` therefore samples the tip of every replayed
navigation episode before each step, the moment ``CatheterDiagnosticsRecorder`` wrote
``diagnostics/tip_world_m`` while recording, and prints how far the replayed path strayed from
the recorded one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPLAY_TIP_TOLERANCE_MM = 0.1
"""How far a replayed tip may stray from the recording on the same checkout, twin and host.

Measured on scripted ``--mode demo`` recordings of both navigation scenes; see the endoluminal
guide's Recording and replay section for the figures behind it.
"""

TIP_DATASET = "diagnostics/tip_world_m"


def _print_replay(text: str) -> None:
    print(f"[replay] {text}", flush=True)


@dataclass
class _Episode:
    name: str
    reference: np.ndarray | None
    tips: list[np.ndarray] = field(default_factory=list)
    reported: bool = False


def tip_deviation_summary(name: str, reference: np.ndarray | None, replayed: np.ndarray) -> str:
    """One line saying how far ``replayed`` strayed from ``reference``, both ``(steps, 3)`` in metres.

    Row ``k`` of each is the tip before action ``k``. Rows where either tip is not finite, which the
    recorder writes before the rod exists, are left out.
    """
    if reference is None:
        return f"{name}: the recording has no {TIP_DATASET}; tip path not checked"
    reference = np.asarray(reference, dtype=np.float64).reshape(-1, 3)
    replayed = np.asarray(replayed, dtype=np.float64).reshape(-1, 3)
    steps = min(len(reference), len(replayed))
    partial = "" if len(replayed) >= len(reference) else f" (replay stopped after {len(replayed)} steps)"
    finite = np.isfinite(reference[:steps]).all(axis=1) & np.isfinite(replayed[:steps]).all(axis=1)
    if not finite.any():
        return f"{name}: no step with a recorded and a replayed tip to compare{partial}"
    deviation_mm = 1000.0 * np.linalg.norm(replayed[:steps] - reference[:steps], axis=1)
    deviation_mm[~finite] = -1.0
    worst = int(np.argmax(deviation_mm))
    largest = float(deviation_mm[worst])
    verdict = (
        "within" if largest <= REPLAY_TIP_TOLERANCE_MM else "OUTSIDE"
    ) + f" the {REPLAY_TIP_TOLERANCE_MM:g} mm replay tolerance"
    return (
        f"{name}: tip deviates at most {largest:.4f} mm from {TIP_DATASET} (step {worst}) "
        f"over {int(finite.sum())} of {len(reference)} recorded steps{partial}, {verdict}"
    )


class ReplayTipCheck:
    """Collects the replayed tip of each environment's current episode and reports each episode once.

    ``replay_demos.py`` loads an episode, resets one environment to its initial state and then steps
    every environment together; :meth:`load`, :meth:`reset` and :meth:`sample` follow those calls.
    An episode is reported once every recorded step has been replayed, or by :meth:`finish`.
    """

    def __init__(self, output: Path | None = None, log: Callable[[str], None] = _print_replay) -> None:
        self.output = output
        self._log = log
        self._pending: tuple[str, np.ndarray | None] | None = None
        self._active: dict[int, _Episode] = {}
        self._replayed: dict[str, np.ndarray] = {}

    def load(self, name: str, reference: Any) -> None:
        """The replay read episode ``name``, whose recorded tips are ``reference`` (or ``None``)."""
        if reference is not None:
            if hasattr(reference, "detach"):
                reference = reference.detach().cpu().numpy()
            reference = np.asarray(reference, dtype=np.float64).reshape(-1, 3)
        self._pending = (name, reference)

    def reset(self, env_ids: Iterable[int]) -> None:
        """Environments ``env_ids`` now hold the episode loaded last; an unrelated reset stops tracking them."""
        pending, self._pending = self._pending, None
        for env_id in env_ids:
            previous = self._active.pop(int(env_id), None)
            if previous is not None:
                self._report(previous)
            if pending is not None:
                self._active[int(env_id)] = _Episode(*pending)

    def sample(self, tips: Any) -> None:
        """Every environment's tip, ``(envs, 3)`` in metres, just before a step applies its action."""
        if not self._active:
            return
        if hasattr(tips, "detach"):
            tips = tips.detach().cpu().numpy()
        tips = np.asarray(tips, dtype=np.float64).reshape(-1, 3)
        for env_id, episode in self._active.items():
            if episode.reported:
                continue
            episode.tips.append(tips[env_id].copy())
            if episode.reference is not None and len(episode.tips) >= len(episode.reference):
                self._report(episode)

    def finish(self) -> None:
        """Report every episode not reported yet, then write the replayed paths if an output is set."""
        for episode in self._active.values():
            self._report(episode)
        self._active.clear()

    def _report(self, episode: _Episode) -> None:
        if episode.reported:
            return
        episode.reported = True
        replayed = np.asarray(episode.tips, dtype=np.float64).reshape(-1, 3)
        self._log(tip_deviation_summary(episode.name, episode.reference, replayed))
        key = episode.name
        suffix = 1
        while key in self._replayed:
            suffix += 1
            key = f"{episode.name}_{suffix}"
        self._replayed[key] = replayed.astype(np.float32)
        if self.output is not None:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            np.savez(self.output, **self._replayed)


def _reference_tips(episode: Any) -> Any:
    data = getattr(episode, "data", None) or {}
    group = data.get("diagnostics") if isinstance(data, dict) else None
    return group.get("tip_world_m") if isinstance(group, dict) else None


def install(output: Path | None) -> ReplayTipCheck:
    """Follow ``replay_demos.py``'s episodes and print each replayed tip path's deviation.

    Wraps Isaac Lab's ``launch_simulation`` so the hooks go in once Kit runs: the dataset handler's
    ``load_episode``, the environment's ``reset_to`` and the RL environment's ``step``. The replay
    script itself is unchanged.
    """
    import isaaclab.app as app  # noqa: PLC0415

    check = ReplayTipCheck(output)
    original_launch = app.launch_simulation

    def hook() -> None:
        from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv  # noqa: PLC0415
        from isaaclab.utils.datasets import HDF5DatasetFileHandler  # noqa: PLC0415

        from i4h_arena.medical.navigation_goal import catheter_tip_world_m  # noqa: PLC0415

        load_episode = HDF5DatasetFileHandler.load_episode
        reset_to = ManagerBasedEnv.reset_to
        step = ManagerBasedRLEnv.step

        def load_and_note(self, episode_name, *args, **kwargs):
            episode = load_episode(self, episode_name, *args, **kwargs)
            if episode is not None:
                check.load(episode_name, _reference_tips(episode))
            return episode

        def reset_and_note(self, state, env_ids=slice(None), *args, **kwargs):
            result = reset_to(self, state, env_ids, *args, **kwargs)
            ids = range(int(self.num_envs))[env_ids] if isinstance(env_ids, slice) else env_ids
            check.reset([int(env_id) for env_id in (ids.tolist() if hasattr(ids, "tolist") else ids)])
            return result

        def sample_and_step(self, action):
            check.sample(catheter_tip_world_m(self))
            return step(self, action)

        HDF5DatasetFileHandler.load_episode = load_and_note
        ManagerBasedEnv.reset_to = reset_and_note
        ManagerBasedRLEnv.step = sample_and_step

    @contextlib.contextmanager
    def launch_simulation(*args, **kwargs):
        with original_launch(*args, **kwargs) as value:
            hook()
            try:
                yield value
            finally:
                check.finish()

    app.launch_simulation = launch_simulation
    return check
