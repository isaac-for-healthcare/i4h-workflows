# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The RLinf simulator must report why it failed instead of exiting 0 before becoming ready."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

from i4h_rl import sim_server


class _Exited(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(code)
        self.code = code


def _argv(tmp_path: Path) -> list[str]:
    return [
        "--scene",
        "endoluminal_navigation",
        "--socket",
        str(tmp_path / "sim.sock"),
        "--ready-file",
        str(tmp_path / "simulator.ready"),
        "--num-envs",
        "1",
        "--max-episode-steps",
        "600",
        "--env-spacing",
        "2.0",
        "--presets",
        "physx",
    ]


@pytest.fixture
def fake_kit(monkeypatch):
    """Stand in for Kit, the scene loader, gymnasium and torch; record how the process ends."""
    closed: list[bool] = []
    app = types.SimpleNamespace(close=lambda: closed.append(True))
    isaaclab_app = types.ModuleType("isaaclab.app")
    isaaclab_app.AppLauncher = lambda **kwargs: types.SimpleNamespace(app=app)
    monkeypatch.setitem(sys.modules, "isaaclab", types.ModuleType("isaaclab"))
    monkeypatch.setitem(sys.modules, "isaaclab.app", isaaclab_app)
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))

    scene = types.SimpleNamespace(
        configure_args=lambda args: None,
        gym_spec=lambda: ("Isaac-Endoluminal-v0", types.SimpleNamespace(scene=types.SimpleNamespace())),
    )
    scenes_base = types.ModuleType("i4h_arena.scenes.base")
    scenes_base.load_scene = lambda name, args: scene
    monkeypatch.setitem(sys.modules, "i4h_arena.scenes.base", scenes_base)

    def make(gym_id, **kwargs):
        raise RuntimeError("Failed to create device!")

    gymnasium = types.ModuleType("gymnasium")
    gymnasium.make = make
    monkeypatch.setitem(sys.modules, "gymnasium", gymnasium)

    def exit_now(code: int):
        raise _Exited(code)

    monkeypatch.setattr(os, "_exit", exit_now)
    return closed


def test_an_environment_creation_failure_is_printed_and_exits_non_zero(tmp_path, fake_kit, capsys) -> None:
    with pytest.raises(_Exited) as exited:
        sim_server._serve(_argv(tmp_path))

    assert exited.value.code == 1
    stderr = capsys.readouterr().err
    assert "Traceback" in stderr
    assert "RuntimeError: Failed to create device!" in stderr
    # Closing Kit first would end the process with status 0 before any of this was reported.
    assert fake_kit == []
    assert not (tmp_path / "simulator.ready").exists()
    assert not (tmp_path / "sim.sock").exists()


def _launch_kwargs(monkeypatch, tmp_path: Path, capabilities: list[str]) -> dict:
    """The keyword arguments sim_server gives AppLauncher on a machine whose GPUs report ``capabilities``."""
    seen: dict = {}

    def launcher(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop after launch")

    isaaclab_app = types.ModuleType("isaaclab.app")
    isaaclab_app.AppLauncher = launcher
    monkeypatch.setitem(sys.modules, "isaaclab", types.ModuleType("isaaclab"))
    monkeypatch.setitem(sys.modules, "isaaclab.app", isaaclab_app)
    monkeypatch.setattr(sim_server, "_gpu_compute_capabilities", lambda: capabilities)
    with pytest.raises(RuntimeError, match="stop after launch"):
        sim_server.main([*_argv(tmp_path), "--enable-cameras"])
    return seen


@pytest.mark.parametrize("capabilities", [["10.3"], ["10.0"], ["12.0", "10.3"]])
def test_kit_starts_without_the_dl_denoiser_on_a_compute_10_gpu(monkeypatch, tmp_path, capabilities) -> None:
    kwargs = _launch_kwargs(monkeypatch, tmp_path, capabilities)

    assert kwargs["kit_args"] == "--/rtx-transient/dldenoiser/enabled=false"
    assert kwargs["enable_cameras"] is True


@pytest.mark.parametrize("capabilities", [["8.9"], ["9.0"], ["12.0"], ["12.1"], ["8.9", "12.0"], []])
def test_kit_keeps_the_dl_denoiser_on_other_gpus_and_without_nvidia_smi(monkeypatch, tmp_path, capabilities) -> None:
    kwargs = _launch_kwargs(monkeypatch, tmp_path, capabilities)

    assert "kit_args" not in kwargs


def test_nvidia_smi_failing_reads_as_no_gpu(monkeypatch) -> None:
    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(sim_server.subprocess, "run", missing)

    assert sim_server._gpu_compute_capabilities() == []
    assert sim_server._needs_dl_denoiser_off() is False
