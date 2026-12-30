# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SO-ARM keyboard holds its joint targets inside the joint limits.

A key held against a joint stop used to keep adding steps to the target, so the opposite
key had to undo all of them before the joint moved again (NVBug 7096990).
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

SO_ARM_EMBODIMENT = Path(__file__).resolve().parents[1] / "i4h_arena/embodiments/so_arm.py"
LIMITS_DEG = ((-10.0, 10.0),) * 5 + ((-10.0, 100.0),)


class _Se3Keyboard:
    """Returns the command the test sets: [x, y, z, roll, pitch, yaw, gripper]."""

    command = np.zeros(7, dtype=np.float32)

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def advance(self) -> torch.Tensor:
        return torch.from_numpy(type(self).command.copy())

    def reset(self) -> None:
        pass


@pytest.fixture
def so_arm(monkeypatch):
    """so_arm.py imported against stand-ins for the Isaac Lab classes it subclasses."""

    @dataclasses.dataclass
    class DeviceCfg:
        sim_device: str = "cpu"

    class DeviceBase:
        def __init__(self, retargeters=None) -> None:
            self.retargeters = retargeters

    devices = types.ModuleType("isaaclab.devices")
    devices.Se3Keyboard, devices.Se3KeyboardCfg = _Se3Keyboard, lambda **kwargs: kwargs
    device_base = types.ModuleType("isaaclab.devices.device_base")
    device_base.DeviceBase, device_base.DeviceCfg = DeviceBase, DeviceCfg
    utils = types.ModuleType("isaaclab.utils")
    utils.configclass = dataclasses.dataclass
    for name, module in {
        "isaaclab": types.ModuleType("isaaclab"),
        "isaaclab.devices": devices,
        "isaaclab.devices.device_base": device_base,
        "isaaclab.utils": utils,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    name = "i4h_arena.devices.so_arm"
    previous = sys.modules.pop(name, None)
    try:
        yield importlib.import_module(name)
    finally:
        # The module built on the fakes must not outlive the test: drop it, and put back any
        # real one that was loaded before, so later tests import against their own classes.
        sys.modules.pop(name, None)
        if previous is not None:
            sys.modules[name] = previous


def _keyboard(so_arm, limits=LIMITS_DEG):
    cfg = so_arm.SoArmKeyboardCfg(
        home_joint_pos_rad=(0.0,) * 6, step_rad=0.1, joint_pos_limit_range_deg=limits, sim_device="cpu"
    )
    return so_arm.SoArmKeyboard(cfg)


def test_a_key_held_past_the_limit_does_not_wind_the_target_up(so_arm) -> None:
    keyboard = _keyboard(so_arm)
    _Se3Keyboard.command = np.array([1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    for _ in range(1000):
        held = keyboard.advance()
    assert held[0].item() == pytest.approx(np.deg2rad(10.0), abs=1e-5)

    _Se3Keyboard.command = np.array([-1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    assert keyboard.advance()[0].item() < held[0].item(), "the opposite key moves the joint at once"


def test_without_limits_the_keyboard_steps_as_before(so_arm) -> None:
    keyboard = _keyboard(so_arm, limits=())
    _Se3Keyboard.command = np.array([1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    for _ in range(100):
        out = keyboard.advance()
    assert out[0].item() == pytest.approx(10.0, abs=1e-3)


@pytest.mark.parametrize("joint", range(5))
@pytest.mark.parametrize("direction", [-1, 1])
def test_contact_blocked_joint_reverses_without_unwinding(so_arm, monkeypatch, joint, direction):
    # The joint stays at zero despite input: contact blocks it before any hard limit.
    names = list(reversed(so_arm.get_robot_config("so101").joint_names))
    robot = types.SimpleNamespace(
        data=types.SimpleNamespace(joint_pos=torch.zeros((1, 6))),
        find_joints=lambda requested, preserve_order: ([names.index(n) for n in requested], requested),
    )
    monkeypatch.setattr(so_arm.live, "current_env", lambda: types.SimpleNamespace(scene={"robot": robot}))
    tensors = types.ModuleType("i4h_arena.tensor_utils")
    tensors.to_torch = lambda value: value
    monkeypatch.setitem(sys.modules, "i4h_arena.tensor_utils", tensors)
    keyboard = _keyboard(so_arm)
    _Se3Keyboard.command = np.zeros(7, dtype=np.float32)
    _Se3Keyboard.command[joint] = direction
    for _ in range(1000):
        held = keyboard.advance()
    band = keyboard.cfg.max_tracking_error_rad
    assert held[joint].item() == pytest.approx(direction * band), "the held key uses the whole band, and no more"

    _Se3Keyboard.command[joint] = -direction
    assert keyboard.advance()[joint].item() * direction < 0, "the first reverse command crosses the measured pose"


def test_feedback_uses_joint_names_and_preserves_a_stationary_hold(so_arm, monkeypatch):
    names = list(reversed(so_arm.get_robot_config("so101").joint_names))
    measured = {name: 0.01 * index for index, name in enumerate(reversed(names))}
    robot = types.SimpleNamespace(
        data=types.SimpleNamespace(joint_pos=torch.tensor([[measured[n] for n in names]])),
        find_joints=lambda requested, preserve_order: ([names.index(n) for n in requested], requested),
    )
    monkeypatch.setattr(so_arm.live, "current_env", lambda: types.SimpleNamespace(scene={"robot": robot}))
    tensors = types.ModuleType("i4h_arena.tensor_utils")
    tensors.to_torch = lambda value: value
    monkeypatch.setitem(sys.modules, "i4h_arena.tensor_utils", tensors)
    keyboard = _keyboard(so_arm)
    _Se3Keyboard.command = np.zeros(7, dtype=np.float32)
    # Small existing errors are holding targets, not a request to drift with measurements.
    expected = keyboard.advance().numpy()
    np.testing.assert_array_equal(keyboard.advance().numpy(), expected)
    _Se3Keyboard.command[0] = 2  # one step past the band
    output = keyboard.advance().numpy()
    assert output[0] == pytest.approx(keyboard.cfg.max_tracking_error_rad)
    np.testing.assert_array_equal(output[1:5], expected[1:5])


def _arm_drive_and_step() -> tuple[dict[str, float], float]:
    """The arm drive's gains and the control step [s], read from the embodiment without Isaac Lab."""
    tree = ast.parse(SO_ARM_EMBODIMENT.read_text())
    drives = [
        value
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values, strict=True)
        if isinstance(key, ast.Constant) and key.value == "arm_joints" and isinstance(value, ast.Call)
    ]
    assert len(drives) == 1, "one arm_joints actuator"
    names = ("effort_limit_sim", "stiffness", "damping")
    gains = {word.arg: float(ast.literal_eval(word.value)) for word in drives[0].keywords if word.arg in names}

    def assigned(target: str) -> float:
        values = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == target
        ]
        assert len(values) == 1, f"one assignment of {target}"
        return float(eval(compile(ast.Expression(values[0]), str(SO_ARM_EMBODIMENT), "eval"), {}))

    return gains, assigned("env_cfg.sim.dt") * assigned("env_cfg.decimation")


def test_the_band_leaves_the_arm_drive_its_full_effort(so_arm, monkeypatch) -> None:
    """A narrower band caps the pull below the effort limit, and the arm cannot lift what it holds (NVBug 7362891)."""
    keyboard_cfg = {}
    monkeypatch.setattr(so_arm, "Se3KeyboardCfg", lambda **kwargs: keyboard_cfg.update(kwargs))
    cfg = so_arm.SoArmKeyboardCfg(home_joint_pos_rad=(0.0,) * 6)
    so_arm.SoArmKeyboard(cfg)
    gains, step_s = _arm_drive_and_step()
    fastest = max(keyboard_cfg["pos_sensitivity"], keyboard_cfg["rot_sensitivity"]) * cfg.step_rad / step_s

    pull = gains["stiffness"] * cfg.max_tracking_error_rad - gains["damping"] * fastest
    assert pull >= gains["effort_limit_sim"]
