# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Input-only MiniMou devices for the three PSM world-velocity action."""

import logging

import numpy as np
import torch
from isaaclab.devices.device_base import DeviceBase
from isaaclab.utils import configclass
from scipy.spatial.transform import Rotation

from .three_psm_keyboard import ThreePSMKeyboard, ThreePSMKeyboardCfg

logger = logging.getLogger(__name__)


@configclass
class ThreePSMMiniMouCfg(ThreePSMKeyboardCfg):
    class_type: type[DeviceBase] | str = "{DIR}.three_psm_minimou:ThreePSMMiniMou"
    dual: bool = False
    motion_gain: float = 1.0


def _open_devices(count):
    try:
        from follou_sdk.devices.minimou import MiniMou
        from follou_sdk.manager import acquire_manager, release_manager
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "MiniMou requires the local Follou SDK and native library. "
            "Run uv pip install --python arena/.venv/bin/python /path/to/follou-sdk"
        ) from exc

    manager = acquire_manager()
    try:
        devices = [d for d in manager.devices if isinstance(d, MiniMou)]
        for device in devices:
            # The SDK constructor queues force feedback on. Override before the first update.
            device.set_ff_enable(False)
            # Prime the stream. The first SDK frame contains an all-zero quaternion.
            device.perform_update()
        if len(devices) < count:
            raise RuntimeError(f"Expected {count} MiniMou, found {len(devices)}. Check USB and serial access.")
        return devices[:count], release_manager
    except BaseException:
        release_manager()
        raise


def _bounded(vector):
    return vector / max(1.0, np.linalg.norm(vector))


class _Hand:
    """Track one physical handle. Drop motion during invalid reads and never catch up after clutch."""

    def __init__(self, device, index):
        self.index = index
        self.device = device
        self.handle_connected = False
        self.previous = None
        self.tracking = None

    def _read(self):
        self.device.perform_update()
        connection = self.device.get_handle_connection_state()
        if connection < 0 or (self.handle_connected and not connection):
            raise ValueError("handle disconnected")
        self.handle_connected = connection > 0
        opening = self.device.get_handle_opening_value() if self.handle_connected else self.device.get_tool_pos()
        x, y, z = self.device.get_position()[:3]
        quat = self.device.get_orientation()
        if not np.isfinite([x, y, z, opening, *quat]).all() or np.linalg.norm(quat) < 1e-8:
            raise ValueError("invalid pose or opening")
        # SDK positions are left-handed mm. Mirror X and rotate +90 degrees about X.
        # The SDK's XYZW orientation already has that basis after the position-frame correction.
        return np.array([-x, -z, y]) * 0.001, Rotation.from_quat(quat), np.clip(1.0 - opening, 0, 1)

    def sample(self, clutch):
        try:
            position, rotation, grip = self._read()
        except Exception as exc:  # noqa: BLE001 - hold on vendor I/O errors and reanchor on recovery
            if self.tracking is not False:
                logger.warning("MiniMou %d tracking unavailable, holding instrument: %s", self.index, exc)
            self.tracking = False
            self.previous = None
            return None
        if self.tracking is not True:
            print(f"MiniMou {self.index} tracking active", flush=True)
        self.tracking = True
        previous = self.previous
        self.previous = None if clutch else (position, rotation)
        if clutch or previous is None:
            return None
        last_position, last_rotation = previous
        return position - last_position, (rotation * last_rotation.inv()).as_rotvec(), grip


class ThreePSMMiniMou(ThreePSMKeyboard):
    """Reuse the Kit keyboard subscription and Isaac Lab recorder callbacks for auxiliary controls."""

    _keys = ("LEFT_CONTROL",)

    def __init__(self, cfg, retargeters=None):
        self._release = None
        super().__init__(cfg, retargeters)
        devices, self._release = _open_devices(2 if cfg.dual else 1)
        self.hands = [_Hand(device, i) for i, device in enumerate(devices)]
        print(self, flush=True)

    def __str__(self):
        mapping = "1/2/3 select right handle instrument, X swap handles" if self.cfg.dual else "1/2/3 select arm"
        return f"Three PSM MiniMou: {mapping}, Left Ctrl clutch, Space pause, R reset, Enter accept demo"

    def close(self):
        release, self._release = getattr(self, "_release", None), None
        try:
            if release is not None:
                release()
        finally:
            super().close()

    def _reanchor(self):
        self.energy_armed = False
        for hand in getattr(self, "hands", ()):
            hand.previous = None

    def reset(self):
        self.paused = False
        super().reset(selected=int(self.cfg.dual))
        self._reanchor()

    def _press(self, key):
        if key == "R":
            self.reset()
        elif key == "SPACE":
            self.paused = not self.paused
            if self.panel is not None:
                self.panel.sync()
            print("MiniMou input paused" if self.paused else "MiniMou input resumed", flush=True)
            self._reanchor()
        elif self.cfg.dual and key == "X":
            self.hands.reverse()
            print(f"MiniMou left handle {self.hands[0].index}, right handle {self.hands[1].index}", flush=True)
            self._reanchor()
        elif key in ("1", "2", "3"):
            self.select_arm(int(key) - 1)

    def select_arm(self, index):
        previous = self.selected
        super().select_arm(index)
        # Reanchor every hand whose target changed. Keep an unaffected left hand tracking.
        if self.cfg.dual and previous != 0 and index != 0:
            self.hands[1].previous = None
            self.energy_armed = False
        else:
            self._reanchor()

    def arm_for_hand(self, index):
        if self.cfg.dual and index == 0:
            return 1 if self.selected == 0 else 0
        return self.selected

    def advance(self):
        command = np.zeros((3, 8), dtype=np.float32)
        clutch = self._active("LEFT_CONTROL")
        for index, hand in enumerate(self.hands):
            arm = self.arm_for_hand(index)
            sample = hand.sample(clutch or self.paused)
            if sample is None:
                if arm == 2:
                    self.energy_armed = False
                continue
            delta, angle, grip = sample
            # ThreePSMEnv integrates normalized velocities at 30 Hz, with 0.1 m/s and 0.6 rad/s limits.
            command[arm, :3] = _bounded(delta * self.cfg.motion_gain * (30.0 / 0.1))
            command[arm, 3:6] = _bounded(angle * (30.0 / 0.6))
            if arm < 2:
                self.grip[arm] = grip
            else:
                if grip < 0.2:
                    self.energy_armed = True
                command[2, 7] = float(self.energy_armed and grip >= 0.8)
        if self.panel is not None and self.paused and not clutch:
            command[:] = self.panel.view.action
        command[:, 6] = self.grip
        return torch.as_tensor(command.ravel(), device=self.cfg.sim_device)
