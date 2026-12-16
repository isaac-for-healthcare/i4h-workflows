# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit scripted input for qualifying Isaac Lab's unmodified recording loop.

Use as --external_callback navigation_qualification_device.register with scripts/
on PYTHONPATH. I4H_QUALIFICATION_ACTIONS names a finite float32 (steps, 4) NPY
sequence. Exhaustion fails the run; only the normal success predicate exports it.
"""

import os

import numpy as np
import torch
from isaaclab.devices.device_base import DeviceBase


class ScriptedNavigationDevice(DeviceBase):
    def __init__(self, cfg, retargeters=None):
        super().__init__(retargeters)
        self.cfg = cfg
        self.actions = np.load(os.environ["I4H_QUALIFICATION_ACTIONS"], allow_pickle=False)
        if (
            self.actions.dtype != np.float32
            or self.actions.ndim != 2
            or self.actions.shape[1] != 4
            or len(self.actions) == 0
            or not np.isfinite(self.actions).all()
        ):
            raise ValueError("qualification actions must be finite float32 (steps, 4)")
        self.callbacks = {}
        self.reset()

    def __str__(self):
        return f"Scripted navigation qualification input ({len(self.actions)} steps)"

    def reset(self):
        self.index = 0

    def add_callback(self, key, func):
        self.callbacks[key] = func

    def advance(self):
        if self.index == 0 and "START" in self.callbacks:
            self.callbacks["START"]()
        if self.index >= len(self.actions):
            raise RuntimeError("qualification input exhausted before successful recording")
        value = torch.tensor(self.actions[self.index], device=self.cfg.sim_device)
        self.index += 1
        return value


def register():
    """Inject input only in the explicitly selected qualification process."""
    from isaaclab_arena.environments.isaaclab_interop import environment_registration_callback

    from i4h_arena.devices import catheter

    catheter.CatheterKeyboard = ScriptedNavigationDevice
    return environment_registration_callback()
