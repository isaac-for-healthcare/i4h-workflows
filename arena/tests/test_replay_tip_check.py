# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The replay tip-path check that run.sh adds to navigation replays (NVBug 7048574)."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from i4h_arena.medical import replay_tip_check
from i4h_arena.medical.replay_tip_check import REPLAY_TIP_TOLERANCE_MM, ReplayTipCheck, tip_deviation_summary


def _path(steps: int) -> np.ndarray:
    return np.stack([np.linspace(0.0, 0.1, steps), np.zeros(steps), np.full(steps, 0.5)], axis=1)


def test_summary_reports_the_largest_deviation_and_its_step() -> None:
    reference = _path(5)
    replayed = reference.copy()
    replayed[3, 1] += 0.037e-3
    line = tip_deviation_summary("demo_0", reference, replayed)
    assert line.startswith("demo_0: tip deviates at most 0.0370 mm from diagnostics/tip_world_m (step 3)")
    assert "over 5 of 5 recorded steps" in line
    assert line.endswith(f"within the {REPLAY_TIP_TOLERANCE_MM:g} mm replay tolerance")


def test_summary_flags_a_deviation_above_the_tolerance() -> None:
    reference = _path(4)
    replayed = reference + np.array([0.0, 0.0, 0.2e-3])
    assert "OUTSIDE the 0.1 mm replay tolerance" in tip_deviation_summary("demo_1", reference, replayed)


def test_summary_skips_unmeasured_rows_and_says_when_a_replay_stopped_early() -> None:
    reference = _path(6)
    reference[0] = np.nan
    line = tip_deviation_summary("demo_0", reference, reference[:4].copy())
    assert "over 3 of 6 recorded steps (replay stopped after 4 steps)" in line
    assert "0.0000 mm" in line


def test_summary_without_recorded_tips() -> None:
    assert tip_deviation_summary("demo_0", None, _path(3)) == (
        "demo_0: the recording has no diagnostics/tip_world_m; tip path not checked"
    )
    nan = np.full((2, 3), np.nan)
    assert "no step with a recorded and a replayed tip" in tip_deviation_summary("demo_0", nan, nan)


def test_check_follows_episodes_per_environment_and_writes_the_replayed_paths(tmp_path) -> None:
    lines: list[str] = []
    output = tmp_path / "replay" / "replay_tip_world_m.npz"
    check = ReplayTipCheck(output, log=lines.append)
    first, second = _path(3), _path(2) + 1.0
    check.sample(np.zeros((2, 3)))  # before any episode: ignored
    check.load("demo_0", torch.as_tensor(first))
    check.reset([0])
    check.load("demo_1", second)
    check.reset(torch.tensor([1]))
    for step in range(3):
        tips = np.stack([first[step], second[min(step, 1)]])
        check.sample(torch.as_tensor(tips))
    # demo_1 ends after its two recorded steps; its idle third step is not compared.
    assert [line.split(":")[0] for line in lines] == ["demo_1", "demo_0"]
    assert all("at most 0.0000 mm" in line and "within" in line for line in lines)
    check.finish()
    assert len(lines) == 2
    saved = np.load(output)
    assert sorted(saved.files) == ["demo_0", "demo_1"]
    np.testing.assert_allclose(saved["demo_0"], first, atol=1e-6)
    assert saved["demo_1"].shape == (2, 3)


def test_finish_reports_an_interrupted_episode_and_a_reset_ends_tracking() -> None:
    lines: list[str] = []
    check = ReplayTipCheck(log=lines.append)
    check.load("demo_0", _path(5))
    check.reset([0])
    check.sample(_path(5)[:1])
    check.reset([0])  # a reset with no newly loaded episode
    check.sample(np.ones((1, 3)))
    assert len(lines) == 1 and "replay stopped after 1 steps" in lines[0]
    check.finish()
    assert len(lines) == 1


def test_install_hooks_follow_replay_demos_calls(monkeypatch, tmp_path) -> None:
    """The hooks see Isaac Lab's load_episode, reset_to and step the way replay_demos.py calls them."""
    import isaaclab.app as app
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler

    import i4h_arena.medical.navigation_goal as navigation_goal

    recorded = _path(3)
    events: list[str] = []

    def load_episode(self, name, device):
        episode = EpisodeData()
        episode.data = {"actions": torch.zeros(3, 4), "diagnostics": {"tip_world_m": torch.as_tensor(recorded)}}
        return episode

    @contextlib.contextmanager
    def launch_simulation(cfg, launcher_args=None):
        events.append("launched")
        yield None
        events.append("closed")

    monkeypatch.setattr(app, "launch_simulation", launch_simulation)
    monkeypatch.setattr(HDF5DatasetFileHandler, "load_episode", load_episode)
    monkeypatch.setattr(ManagerBasedEnv, "reset_to", lambda self, state, env_ids, seed=None, is_relative=False: None)
    monkeypatch.setattr(ManagerBasedRLEnv, "step", lambda self, action: self.advance())
    lines: list[str] = []
    monkeypatch.setattr(replay_tip_check, "_print_replay", lines.append)

    class Env:
        num_envs = 1
        index = 0

        def advance(self):
            self.index += 1

    monkeypatch.setattr(navigation_goal, "catheter_tip_world_m", lambda env: torch.as_tensor(recorded[[env.index]]))
    output = tmp_path / "replay_tip_world_m.npz"
    check = replay_tip_check.install(output)
    check._log = lines.append
    with app.launch_simulation(None, None):
        env = Env()
        episode = HDF5DatasetFileHandler.load_episode(object(), "demo_0", "cpu")
        ManagerBasedEnv.reset_to(env, episode.get_initial_state(), torch.tensor([0], device="cpu"), is_relative=True)
        for _ in range(3):
            ManagerBasedRLEnv.step(env, torch.zeros(1, 4))
    assert events == ["launched", "closed"]
    assert len(lines) == 1 and lines[0].startswith("demo_0: tip deviates at most 0.0000 mm")
    np.testing.assert_allclose(np.load(output)["demo_0"], recorded, atol=1e-6)


@pytest.mark.parametrize("env_ids", [slice(None), [0, 1]])
def test_reset_hook_accepts_the_env_id_forms_reset_to_takes(monkeypatch, env_ids) -> None:
    import isaaclab.app as app
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.utils.datasets import HDF5DatasetFileHandler

    @contextlib.contextmanager
    def launch_simulation(*args, **kwargs):
        yield None

    monkeypatch.setattr(app, "launch_simulation", launch_simulation)
    # The hooks replace these class attributes; monkeypatch restores the originals afterwards.
    monkeypatch.setattr(HDF5DatasetFileHandler, "load_episode", HDF5DatasetFileHandler.load_episode)
    monkeypatch.setattr(ManagerBasedRLEnv, "step", ManagerBasedRLEnv.step)
    monkeypatch.setattr(ManagerBasedEnv, "reset_to", lambda self, state, env_ids, seed=None, is_relative=False: None)
    check = replay_tip_check.install(None)
    seen: list[list[int]] = []
    monkeypatch.setattr(check, "reset", seen.append)
    with app.launch_simulation():
        ManagerBasedEnv.reset_to(SimpleNamespace(num_envs=2), {}, env_ids)
    assert seen == [[0, 1]]


def test_bootstrap_installs_the_check_only_when_the_launcher_asks(monkeypatch, tmp_path) -> None:
    import importlib.util
    import sys
    from pathlib import Path

    import i4h_arena.medical.slang_cuda as cuda

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("bootstrap", root / "scripts/native_fluoro_bootstrap.py")
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    installed: list[Path] = []
    monkeypatch.setattr(cuda, "check_slang_cuda_device", lambda: None)
    monkeypatch.setattr(cuda, "prepare_slang_for_kit", lambda device: None)
    monkeypatch.setattr(replay_tip_check, "install", installed.append)
    monkeypatch.setattr(bootstrap.runpy, "run_path", lambda *args, **kwargs: None)
    monkeypatch.setenv("I4H_FLUORO_DEVICE_REQUEST", "cuda")
    monkeypatch.delenv("I4H_RECORDING_METADATA", raising=False)
    for requested in (None, tmp_path / "replay_tip_world_m.npz"):
        if requested is None:
            monkeypatch.delenv("I4H_REPLAY_TIP_CHECK", raising=False)
        else:
            monkeypatch.setenv("I4H_REPLAY_TIP_CHECK", str(requested))
        monkeypatch.setattr(sys, "argv", ["bootstrap", "replay_demos.py"])
        bootstrap.main()
    assert installed == [tmp_path / "replay_tip_world_m.npz"]


def test_endoluminal_guide_quotes_the_line_a_replay_prints(capsys) -> None:
    import re
    from pathlib import Path

    reference = _path(3)
    replayed = reference.copy()
    replayed[1, 0] += 0.0186e-3
    check = ReplayTipCheck()
    check.load("demo_0", reference)
    check.reset([0])
    for tip in replayed:
        check.sample(tip[None])
    printed = capsys.readouterr().out.strip()
    assert printed.startswith("[replay] demo_0: tip deviates at most 0.0186 mm")
    pattern = r"\d+(?:\.\d+)?".join(re.escape(part) for part in re.split(r"\d+(?:\.\d+)?", printed))
    guide = Path(__file__).resolve().parents[2] / "docs" / "workflows" / "endoluminal-robotics.md"
    quoted = [line for line in guide.read_text().splitlines() if line.startswith("[replay] ")]
    assert quoted, "the guide quotes no replay line"
    for line in quoted:
        assert re.fullmatch(pattern, line), (line, printed)
