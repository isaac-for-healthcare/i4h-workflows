# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SO-ARM 101 teleoperation as Isaac Lab devices: the keyboard, and a leader arm on serial.

The scene declares both under ``teleop_devices``, so Isaac Lab's ``record_demos.py
--teleop_device keyboard`` or ``--teleop_device so101_leader`` drives the arm. Each
produces the six absolute joint targets the SO-ARM's joint-position actions take.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from isaaclab.devices import Se3Keyboard, Se3KeyboardCfg
from isaaclab.devices.device_base import DeviceBase, DeviceCfg
from isaaclab.utils import configclass

from i4h_arena.articulation_utils import joint_indices
from i4h_arena.ui import live
from i4h_common.config import get_robot_config

_JAW_OPEN = 0.35
_JAW_CLOSED = -0.16


@configclass
class SoArmKeyboardCfg(DeviceCfg):
    """Keyboard joint control: the six Cartesian keys step the five arm joints, ``K`` toggles the jaw."""

    home_joint_pos_rad: tuple[float, ...] = ()
    """Joint targets the arm starts from and returns to on reset."""

    step_rad: float = 0.02
    """Joint step per keyboard tick [rad]."""

    max_tracking_error_rad: float = 0.12
    """Maximum arm target lead or lag relative to measured joints during teleoperation [rad].

    The lead is also what the arm drive pulls with. Full effort at the fastest key speed (wrist
    keys, 0.18 rad/s) needs (effort limit + damping * speed) / stiffness = (5.2 + 20 * 0.18) / 80
    = 0.11 rad. At 0.05 rad the shoulder stalled with the scissors in the jaw.
    """

    joint_pos_limit_range_deg: tuple[tuple[float, float], ...] = ()
    """Per-joint (low, high) limits [deg] the targets are held inside, arm joints first.

    Without them a key held against a joint stop keeps adding steps to the target, and the
    opposite key must undo all of them before the joint moves again.
    """

    sensitivity: float = 1.0
    class_type: type[DeviceBase] | str = "{DIR}.so_arm:SoArmKeyboard"


class SoArmKeyboard(DeviceBase):
    """Isaac Lab's SE(3) keyboard read as joint steps: its first five values move the five arm joints."""

    def __init__(self, cfg: SoArmKeyboardCfg, retargeters: list | None = None):
        super().__init__(retargeters)
        self.cfg = cfg
        if not np.isfinite(cfg.max_tracking_error_rad) or cfg.max_tracking_error_rad <= 0:
            raise ValueError("max_tracking_error_rad must be positive and finite")
        self._keyboard = Se3Keyboard(
            Se3KeyboardCfg(pos_sensitivity=0.05 * cfg.sensitivity, rot_sensitivity=0.15 * cfg.sensitivity)
        )
        self._home = np.asarray(cfg.home_joint_pos_rad, dtype=np.float32)
        self._targets = self._home.copy()
        self._arm_names = get_robot_config("so101").joint_names[:5]
        limits = np.deg2rad(np.asarray(cfg.joint_pos_limit_range_deg, dtype=np.float32)).reshape(-1, 2)
        self._low, self._high = limits[:5, 0], limits[:5, 1]

    def __str__(self) -> str:
        return f"SO-ARM keyboard: {self._keyboard}"

    def reset(self) -> None:
        self._keyboard.reset()
        self._targets = self._home.copy()

    def add_callback(self, key: str, func: Callable) -> None:
        self._keyboard.add_callback(key, func)

    def advance(self) -> torch.Tensor:
        command = self._keyboard.advance().detach().cpu().numpy().reshape(-1)
        delta = command[:5] * self.cfg.step_rad
        measured = self._measured_arm()
        if measured is not None:
            # A reversal must act from the actual pose, even when contact stopped the joint
            # before its hard limit. Merely clamping at the limit leaves this backlog intact.
            reverse = delta * (self._targets[:5] - measured) < 0
            self._targets[:5] = np.where(reverse, measured, self._targets[:5])
        self._targets[:5] += delta
        if measured is not None:
            band = self.cfg.max_tracking_error_rad
            self._targets[:5] = np.clip(self._targets[:5], measured - band, measured + band)
        if self._low.size == 5:
            self._targets[:5] = np.clip(self._targets[:5], self._low, self._high)
        self._targets[5] = _JAW_OPEN if command[6] > 0 else _JAW_CLOSED
        return torch.from_numpy(self._targets.copy()).to(self.cfg.sim_device)

    def _measured_arm(self) -> np.ndarray | None:
        """Isaac Lab creates devices without an env; the startup event registers it here."""
        env = live.current_env()
        if env is None:
            return None
        from i4h_arena.tensor_utils import to_torch  # noqa: PLC0415

        robot = env.scene["robot"]
        indices = joint_indices(robot, self._arm_names)
        return to_torch(robot.data.joint_pos)[0, indices].detach().cpu().numpy()


@configclass
class SoArmLeaderCfg(DeviceCfg):
    """An SO-ARM 101 leader arm streaming comma-separated joint degrees over serial."""

    port: str = "/dev/ttyACM1"
    robot: str = "so101"
    """Robot descriptor holding the leader calibration (``arena/i4h_arena/embodiments/manifest``)."""

    class_type: type[DeviceBase] | str = "{DIR}.so_arm:SoArmLeader"


class SoArmLeader(DeviceBase):
    """The follower mirrors the leader: leader degrees mapped to sim radians by the robot's calibration.

    The calibration lives with the robot descriptor, not in this driver, because the
    dataset converter needs the same numbers.
    """

    def __init__(self, cfg: SoArmLeaderCfg, retargeters: list | None = None):
        super().__init__(retargeters)
        import serial  # noqa: PLC0415

        self.cfg = cfg
        self._robot = get_robot_config(cfg.robot)
        self._home = np.asarray(self._robot.home_joint_pos_rad, dtype=np.float32)
        self._targets = self._home.copy()
        try:
            self._serial = serial.Serial(cfg.port, baudrate=1_000_000, timeout=0.0)
        except Exception as exc:  # noqa: BLE001 - name the cable, whatever pyserial raised
            raise RuntimeError(f"cannot open the SO-ARM leader on {cfg.port}: {exc}. Check the cable.") from exc

    def __str__(self) -> str:
        return f"SO-ARM leader on {self.cfg.port}"

    def reset(self) -> None:
        pass

    def add_callback(self, key: str, func: Callable) -> None:
        pass

    def advance(self) -> torch.Tensor:
        # Non-blocking: no new line this step keeps the last targets.
        line = self._serial.readline()
        if line:
            try:
                degrees = np.asarray([float(value) for value in line.decode().strip().split(",")], dtype=np.float32)
            except (UnicodeDecodeError, ValueError):
                degrees = None
            if degrees is not None and degrees.size == self._home.size:
                self._targets = self.to_sim(degrees)
        return torch.from_numpy(self._targets.copy()).to(self.cfg.sim_device)

    def to_sim(self, leader_deg: np.ndarray) -> np.ndarray:
        """Leader degrees to sim radians, using the robot descriptor's calibration."""
        extra = self._robot.extra.get("so101_leader", {})
        signs = extra.get("sim_signs_by_joint", {})
        radians = np.deg2rad(leader_deg)
        for index, joint in enumerate(self._robot.joint_names):
            radians[index] *= float(signs.get(joint, 1.0))
        wrist_baseline = float(extra.get("wrist_flex_baseline_deg", 0.0))
        if wrist_baseline and "wrist_flex" in self._robot.joint_names:
            radians[self._robot.joint_index("wrist_flex")] -= np.deg2rad(wrist_baseline)
        return (radians + self._home).astype(np.float32)
