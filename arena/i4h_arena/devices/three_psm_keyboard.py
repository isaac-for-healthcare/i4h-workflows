# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keyboard device for the three PSM action contract."""

import logging
import time
import weakref

import torch
from isaaclab.devices.device_base import DeviceBase, DeviceCfg
from isaaclab.utils import configclass

logger = logging.getLogger(__name__)


@configclass
class ThreePSMKeyboardCfg(DeviceCfg):
    class_type: type[DeviceBase] | str = "{DIR}.three_psm_keyboard:ThreePSMKeyboard"
    key_hold_ttl_s: float = 0.5


class ThreePSMKeyboard(DeviceBase):
    """Select arms with 1/2/3; motion keys are velocities, not position targets."""

    def __init__(self, cfg, retargeters=None):
        super().__init__(retargeters)
        import carb
        import omni.appwindow

        self.cfg = cfg
        self._callbacks = {}
        self._input = carb.input.acquire_input_interface()
        self._keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self._buttons = {
            key: getattr(carb.input.KeyboardInput, key)
            for key in ("W", "S", "A", "D", "Q", "E", "U", "O", "I", "K", "J", "L", "LEFT_SHIFT", "RIGHT_SHIFT")
            if hasattr(carb.input.KeyboardInput, key)
        }
        self.reset()
        self._subscription = self._input.subscribe_to_keyboard_events(
            self._keyboard, lambda event, *args, obj=weakref.proxy(self): obj._on_event(event, *args)
        )

    def __del__(self):
        if getattr(self, "_subscription", None) is not None:
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._subscription)
            self._subscription = None

    def __str__(self):
        return "Three PSM keyboard: 1/2/3 arm; WASDQE move; UO IK JL rotate; F/V grip; Shift hook; R reset; Enter accept demo"

    def reset(self):
        self.selected = 0
        self.grip = [0.0, 0.0, 0.0]
        self._held = {}

    def add_callback(self, key, func):
        self._callbacks[key] = func

    def _active(self, key):
        button = self._buttons.get(key)
        if button is not None:
            try:
                return bool(self._input.get_keyboard_value(self._keyboard, button))
            except Exception as exc:  # noqa: BLE001
                self._buttons.clear()
                logger.warning(
                    "Keyboard polling failed; using keyboard events with a %.2f s hold timeout: %s",
                    self.cfg.key_hold_ttl_s,
                    exc,
                )
        return key in self._held and time.monotonic() - self._held[key] <= self.cfg.key_hold_ttl_s

    def advance(self):
        command = torch.zeros((3, 8), dtype=torch.float32, device=self.cfg.sim_device)
        active = self._active
        pairs = (("W", "S"), ("D", "A"), ("E", "Q"), ("O", "U"), ("K", "I"), ("L", "J"))
        for axis, (positive, negative) in enumerate(pairs):
            command[self.selected, axis] = float(active(positive)) - float(active(negative))
        command[:, 6] = torch.tensor(self.grip, device=command.device)
        if self.selected == 2:
            command[2, 7] = float(active("LEFT_SHIFT") or active("RIGHT_SHIFT"))
        return command.flatten()

    def _on_event(self, event, *args):
        import carb

        key = str(getattr(event.input, "name", event.input)).rsplit(".", maxsplit=1)[-1].removeprefix("KEY_").upper()
        types = carb.input.KeyboardEventType
        if event.type in (types.KEY_PRESS, types.KEY_REPEAT):
            self._held[key] = time.monotonic()
        elif event.type == types.KEY_RELEASE:
            self._held.pop(key, None)
        if event.type == types.KEY_PRESS:
            if key in ("1", "2", "3"):
                self.selected = int(key) - 1
                self._held.clear()
            elif key in ("F", "V") and self.selected < 2:
                self.grip[self.selected] = float(key == "F")
            elif key == "R":
                self.reset()
            if key in self._callbacks:
                self._callbacks[key]()
        return True
