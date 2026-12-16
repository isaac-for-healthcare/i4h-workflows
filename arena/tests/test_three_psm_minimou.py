# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the MiniMou action path without Kit, USB hardware or the vendor library."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from i4h_arena.devices import three_psm_minimou as mm
from i4h_arena.scenes.three_psm_chole import ThreePsmCholeScene


class Handle:
    position = (0, 0, 0, 1)
    orientation = (0, 0, 0, 1)
    opening = 1.0
    connected = 0

    def set_ff_enable(self, enabled):
        self.enabled = enabled

    def perform_update(self):
        assert self.enabled is False

    def get_position(self):
        return self.position

    def get_orientation(self):
        return self.orientation

    def get_tool_pos(self):
        return self.opening

    def get_handle_connection_state(self):
        return self.connected

    def get_handle_opening_value(self):
        return 0.25


@pytest.fixture
def sdk(monkeypatch):
    manager = SimpleNamespace(devices=[Handle(), Handle()])
    release = Mock()
    monkeypatch.setitem(sys.modules, "follou_sdk.devices.minimou", SimpleNamespace(MiniMou=Handle))
    monkeypatch.setitem(
        sys.modules, "follou_sdk.manager", SimpleNamespace(acquire_manager=lambda: manager, release_manager=release)
    )

    def init(device, cfg, retargeters):
        device.cfg = cfg
        device._buttons = {}
        device._callbacks = {}
        device.reset()

    monkeypatch.setattr(mm.ThreePSMKeyboard, "__init__", init)
    return manager.devices, release


def make_device(dual=False):
    cfg = SimpleNamespace(sim=SimpleNamespace(device="cpu"))
    ThreePsmCholeScene.configure_env_cfg(None, cfg)
    name = "three_psm_minimou_dual" if dual else "three_psm_minimou"
    from isaaclab.utils.configclass import instantiate

    return instantiate(cfg.teleop_devices.devices[name])


def test_single_pose_units_sign_and_velocity_limits(sdk):
    handle = sdk[0][0]
    device = make_device()
    first = device.advance()
    assert first.shape == (24,) and first.dtype == torch.float32 and not first.any()
    handle.position = (1, 2, -1, 1)
    handle.orientation = (0, 0, np.sin(0.005), np.cos(0.005))
    handle.opening = 0.25
    action = device.advance().reshape(3, 8)
    np.testing.assert_allclose(action[0], [-0.3, 0.3, 0.6, 0, 0, 0.5, 0.75, 0], atol=1e-6)
    assert not action[1:].any()
    handle.position = (50, 50, 50)
    handle.orientation = (1, 0, 0, 0)
    row = device.advance()[:8]
    assert row[:3].norm().item() == pytest.approx(1)
    assert row[3:6].norm().item() == pytest.approx(1)
    handle.orientation = (-1, 0, 0, 0)
    assert not device.advance()[:6].any()


def test_single_hook_requires_release_after_switch_clutch_pause_and_loss(sdk):
    handle = sdk[0][0]
    device = make_device()
    device.advance()
    handle.opening = 0
    assert device.advance()[6] == 1
    device._press("2")
    handle.position = (50, 50, 50)
    assert device.advance().sum() == 1
    assert device.advance()[14] == 1
    device._press("3")
    for interruption in ("clutch", "pause", "disconnect"):
        assert device.advance()[23] == 0
        assert device.advance()[23] == 0
        handle.opening = 1
        assert device.advance()[23] == 0
        handle.opening = 0
        assert device.advance()[23] == 1
        if interruption == "clutch":
            device._active = lambda key: True
            assert device.advance()[23] == 0
            device._active = lambda key: False
        elif interruption == "pause":
            device._press("SPACE")
            assert device.advance()[23] == 0
            device._press("SPACE")
        else:
            handle.connected = -1
            assert device.advance()[23] == 0
            handle.connected = 0
        handle.position = (0, 0, 0)
        assert device.advance().sum() == 2  # both grasps retained
    device._press("R")
    assert device.selected == 0 and not device.advance().any()


def test_dual_independent_grips_motion_recovery_swap_and_cleanup(sdk):
    (left, right), release = sdk
    device = make_device(dual=True)
    device.advance()
    left.connected = 1
    right.opening = 0.5
    left.position = (1, 0, 0)
    right.position = (-1, 0, 0)
    action = device.advance().reshape(3, 8)
    np.testing.assert_allclose(action[:2, 0], [-0.3, 0.3])
    np.testing.assert_allclose(action[:2, 6], [0.75, 0.5])
    assert not action[2].any()
    left.connected = 0
    right.opening = 1
    assert device.advance().sum() == 0.75
    left.connected = 1
    left.position = (90, 0, 0)
    assert device.advance().sum() == 0.75
    device._press("X")
    assert device.advance().sum() == 0.75
    assert device.advance()[14] == 0.75
    device.close()
    device.close()
    release.assert_called_once_with()


@pytest.mark.parametrize("bad", [(0, 0, 0, 0), (0, np.nan, 0, 1)])
def test_bad_quaternion_holds_and_reanchors(sdk, bad):
    handle = sdk[0][0]
    device = make_device()
    device.advance()
    handle.orientation = bad
    assert not device.advance().any()
    handle.position = (10, 0, 0)
    handle.orientation = (0, 0, 0, 1)
    assert not device.advance().any()


def test_missing_second_device_releases_manager(sdk):
    devices, release = sdk
    devices.pop()
    with pytest.raises(RuntimeError, match="found 1"):
        make_device(dual=True)
    release.assert_called_once_with()


def test_missing_sdk_is_optional_until_device_creation(monkeypatch):
    monkeypatch.setitem(sys.modules, "follou_sdk.devices.minimou", None)
    with pytest.raises(RuntimeError, match="uv pip install"):
        mm._open_devices(1)


@pytest.mark.parametrize("dual", [False, True])
def test_panel_takes_control_and_clutches_before_resuming(sdk, dual):
    from i4h_arena.devices.three_psm_panel import ThreePSMPanel

    device = make_device(dual)
    panel = object.__new__(ThreePSMPanel)
    panel.device = device
    panel.view = SimpleNamespace(action=np.zeros((3, 8), dtype=np.float32))
    panel.pause = Mock()
    panel.mapping = Mock()
    panel.selection = Mock()
    device.panel = panel
    device.advance()
    panel.select(1)
    panel.grip(1)
    assert device.paused
    panel.motion(0, -1)
    cmd = device.advance().reshape(3, 8)
    assert cmd[1, 0] == -1 and cmd[1, 6] == 1
    panel.select(2)
    panel.motion(7, 1)
    cmd = device.advance().reshape(3, 8)
    assert cmd[1, 0] == 0 and cmd[2, 7] == 1
    device._active = lambda key: True
    assert device.advance()[23] == 0
    device._active = lambda key: False
    panel.toggle_pause()
    assert not device.paused and not panel.view.action.any()
    assert not device.advance().reshape(3, 8)[:, :6].any()
    reset = Mock()
    device.add_callback("R", reset)
    panel.reset()
    reset.assert_called_once()
    panel.window = Mock()
    device.close()
    panel.window.destroy.assert_called_once()


@pytest.mark.parametrize("dual", [False, True])
def test_dropdown_routes_handle_motion_grip_and_hook(sdk, dual):
    from i4h_arena.devices.three_psm_panel import ThreePSMPanel

    handles, _ = sdk
    device = make_device(dual)
    assert device.selected == int(dual)
    hand = handles[int(dual)]
    panel = object.__new__(ThreePSMPanel)
    panel.device = device
    panel.view = SimpleNamespace(action=np.zeros((3, 8), dtype=np.float32))
    panel.pause = Mock()
    panel.mapping = Mock()
    panel.selection = Mock()
    panel.window = Mock()
    device.panel = panel
    device.advance()
    panel.select(2)
    hand.opening = 0.0
    hand.position = (50, 0, 0)
    assert not device.advance().reshape(3, 8)[2].any()
    hand.position = (51, 0, 0)
    if dual:
        handles[0].position = (-1, 0, 0)
    cmd = device.advance().reshape(3, 8)
    assert cmd[2, 0].item() == pytest.approx(-0.3)
    assert not cmd[2, 7] and not cmd[1].any()
    if dual:
        assert cmd[0, 0].item() == pytest.approx(0.3)
    hand.opening = 1.0
    device.advance()
    hand.opening = 0.0
    assert device.advance()[23] == 1
    panel.select(0)
    assert not device.advance()[23]
    hand.position = (52, 0, 0)
    if dual:
        handles[0].position = (-2, 0, 0)
    cmd = device.advance().reshape(3, 8)
    assert cmd[0, 0].item() == pytest.approx(-0.3) and cmd[0, 6] == 1
    if dual:
        assert cmd[1, 0].item() == pytest.approx(0.3)
    device._press("2")
    panel.selection.get_item_value_model().set_value.assert_called_with(1)
    device.reset()
    assert device.selected == int(dual)
    device.close()
