# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rule-based approach, grasp and lift for the dVRK PSM lift scenes.

Per env: hold the measured tool tip, wait for the object to settle and snapshot its
pose, approach a standoff above it, descend onto it, close the jaw, then lift. The
scene's success term ends the episode once the object is high enough; its time-out or
drop term ends it otherwise. A phase that has not converged within its settle budget
keeps commanding its goal until the episode ends; the policy logs a warning naming the
phase, its error and tolerance once it is 1 s late, when the object did not settle, and
when a lift leaves the object behind.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import gymnasium as gym
import torch
from isaaclab.utils.math import subtract_frame_transforms
from isaaclab_arena.assets.register import register_policy
from isaaclab_arena.policy.policy_base import PolicyBase, PolicyCfg

from i4h_arena.envcfg._surgical import tcp_pose_in_root
from i4h_arena.policies._cartesian import arms_of, ease_pose
from i4h_arena.tensor_utils import to_torch

logger = logging.getLogger("i4h_arena.policies.lift")

REST, LOCATE, APPROACH, DESCEND, GRASP, LIFT = range(6)
_PHASES = ("rest", "locate", "approach", "descend", "grasp", "lift")

#: How late a moving phase may arrive before the policy warns that it stalled [s].
_STALL_WARNING_S = 1.0
#: The lift check: this long into LIFT, a tool that rose more than ``_LIFT_TOOL_RISE_M``
#: while the object rose less than ``_LIFT_OBJECT_RISE_M`` has lost its grasp.
_LIFT_CHECK_S = 0.5
_LIFT_TOOL_RISE_M = 0.03
_LIFT_OBJECT_RISE_M = 0.01
#: An object counts as settled when its speed is below ``_SETTLE_SPEED_MS``, or when it has
#: stayed within ``_SETTLE_DISTANCE_M`` of one point for ``_SETTLE_STILL_S``. The second test
#: lets contact jitter on an object at rest, which can keep its speed up, count as rest.
_SETTLE_SPEED_MS = 0.01
_SETTLE_DISTANCE_M = 0.001
_SETTLE_STILL_S = 0.2


@dataclass
class CartesianLiftPolicyCfg(PolicyCfg):
    rest_s: float = 0.5
    """Time the arm holds its measured pose while the object settles [s]."""

    settle_timeout_s: float = 1.0
    """Longest wait for the object to settle (linear speed below 1 cm/s, or within 1 mm of one point
    for 0.2 s) before snapshotting it [s]. With it, the longest schedule (rest, settle, approach,
    descend, grasp, lift) is 4.5 s and fits the lift scenes' 5 s time-out: on x86 a needle that
    never counts as settled is lifted at step 207-208 of 250, against 232-233 with 1.5 s. A resting
    needle (x86, seeds 0-19, PhysX and Newton) is settled on the first locate step and never waits."""

    standoff_m: float = 0.05
    """Height of the approach pose above the object [m]."""

    approach_s: float = 1.0
    descend_s: float = 0.6
    grasp_s: float = 0.4

    jaw_close: float = -0.16
    """Jaw action while grasping; negative closes the binary jaw."""

    lift_m: float = 0.10
    lift_s: float = 1.0

    position_tolerance: float = 0.04
    """Distance at which an approach or descent counts as arrived [m]. The organ bed uses 0.07."""


@register_policy
class CartesianLiftPolicy(PolicyBase[CartesianLiftPolicyCfg]):
    """Approach, descend, grasp and lift the scene's ``object`` with the first IK arm."""

    name = "i4h_cartesian_lift"

    def __init__(self, config: CartesianLiftPolicyCfg):
        super().__init__(config)
        self._phase: torch.Tensor | None = None

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if self._phase is None:
            return
        ids = slice(None) if env_ids is None else env_ids
        self._phase[ids] = REST
        self._tick[ids] = 0
        self._warned[ids] = -1
        self._still_ticks[ids] = -1

    def get_action(self, env: gym.Env, observation) -> torch.Tensor:
        env = env.unwrapped
        cfg = self.config
        arm = arms_of(env)[0]
        n = env.num_envs
        if self._phase is None:
            self._phase = torch.full((n,), REST, dtype=torch.long, device=env.device)
            self._tick = torch.zeros(n, dtype=torch.long, device=env.device)
            self._command = torch.zeros(n, 7, device=env.device)
            self._object = torch.zeros(n, 7, device=env.device)
            self._start = torch.zeros(n, 7, device=env.device)
            self._goal = torch.zeros(n, 7, device=env.device)
            # The last phase each env warned about (-1: none). Phases only increase,
            # so ``_warned < phase`` means "not yet warned in this phase".
            self._warned = torch.full((n,), -1, dtype=torch.long, device=env.device)
            self._lift_obj_z = torch.zeros(n, device=env.device)
            # Ticks the object has stayed within _SETTLE_DISTANCE_M of _still_pos (-1: no point yet).
            self._still_ticks = torch.full((n,), -1, dtype=torch.long, device=env.device)
            self._still_pos = torch.zeros(n, 3, device=env.device)

        dt = env.step_dt
        tcp = torch.cat(tcp_pose_in_root(env, arm.frame, arm.robot), dim=-1)
        self._tick += 1
        done = torch.zeros(n, dtype=torch.bool, device=env.device)

        rest = self._phase == REST
        self._command[rest] = tcp[rest]
        done |= rest & (self._tick * dt >= cfg.rest_s)

        locate = self._phase == LOCATE
        watch = rest | locate
        if watch.any():
            obj_pos = to_torch(env.scene["object"].data.root_pos_w)
            # Distance from the point the object last stayed near, and the time since it was there.
            moved = (obj_pos - self._still_pos).norm(dim=-1)
            span = (self._still_ticks + 1) * dt
            restart = watch & ((self._still_ticks < 0) | (moved > _SETTLE_DISTANCE_M))
            self._still_pos[restart] = obj_pos[restart]
            self._still_ticks[restart] = 0
            self._still_ticks[watch & ~restart] += 1
        if locate.any():
            speed = to_torch(env.scene["object"].data.root_lin_vel_w).norm(dim=-1)
            still = self._still_ticks >= max(1, round(_SETTLE_STILL_S / dt))
            settled = (speed < _SETTLE_SPEED_MS) | still
            timed_out = self._tick * dt >= cfg.settle_timeout_s
            located = locate & (settled | timed_out)
            pos, quat = self._object_in_root(env, arm.robot)
            self._object[located] = torch.cat([pos, quat], -1)[located]
            done |= located
            warn = located & ~settled
            if warn.any():
                for i in warn.nonzero().flatten().tolist():
                    logger.warning(
                        "lift: object did not settle within %.1f s (speed %.3f m/s, moved %.4f m in the last %.2f s); "
                        "snapshotting it anyway",
                        cfg.settle_timeout_s,
                        float(speed[i]),
                        float(moved[i]),
                        float(span[i]),
                    )
                self._warned[warn] = LOCATE

        moving = (self._phase == APPROACH) | (self._phase == DESCEND) | (self._phase == LIFT)
        entering = moving & (self._tick == 1)
        if entering.any():
            standoff = torch.zeros(n, 7, device=env.device)
            standoff[:, 2] = cfg.standoff_m
            lift = torch.zeros(n, 7, device=env.device)
            lift[:, 2] = cfg.lift_m
            goal = torch.where(
                (self._phase == APPROACH).unsqueeze(-1),
                self._object + standoff,
                torch.where((self._phase == DESCEND).unsqueeze(-1), self._object, tcp + lift),
            )
            goal[:, 3:] = torch.where((self._phase == LIFT).unsqueeze(-1), tcp[:, 3:], self._object[:, 3:])
            self._start[entering] = tcp[entering]
            self._goal[entering] = goal[entering]
            entering_lift = entering & (self._phase == LIFT)
            if entering_lift.any():
                self._lift_obj_z[entering_lift] = self._object_in_root(env, arm.robot)[0][entering_lift, 2]
        if moving.any():
            duration = torch.full((n,), cfg.lift_s, device=env.device)
            duration[self._phase == APPROACH] = cfg.approach_s
            duration[self._phase == DESCEND] = cfg.descend_s
            steps = (duration / dt).round().clamp_min(1.0)
            alpha = self._tick.float() / steps
            pos, quat = ease_pose(self._start[:, :3], self._start[:, 3:], self._goal[:, :3], self._goal[:, 3:], alpha)
            self._command[moving] = torch.cat([pos, quat], -1)[moving]
            error = (tcp[:, :3] - self._goal[:, :3]).norm(dim=-1)
            arrived = error < cfg.position_tolerance
            # Lift is the last phase: the success term, not arrival, ends it.
            done |= moving & (self._phase != LIFT) & (alpha >= 1.0) & arrived
            late = self._tick * dt >= steps * dt + _STALL_WARNING_S
            warn = moving & (self._phase != LIFT) & ~arrived & late & (self._warned < self._phase)
            if warn.any():
                for i in warn.nonzero().flatten().tolist():
                    logger.warning(
                        "lift: %s has not arrived %.1f s after its schedule: error %.3f m > tolerance %.3f m "
                        "(tcp %s, goal %s)",
                        _PHASES[int(self._phase[i])],
                        _STALL_WARNING_S,
                        float(error[i]),
                        cfg.position_tolerance,
                        _fmt(tcp[i, :3]),
                        _fmt(self._goal[i, :3]),
                    )
                self._warned[warn] = self._phase[warn]
            check = (self._phase == LIFT) & (self._tick == max(1, round(_LIFT_CHECK_S / dt))) & (self._warned < LIFT)
            if check.any():
                tool_rise = tcp[:, 2] - self._start[:, 2]
                object_rise = self._object_in_root(env, arm.robot)[0][:, 2] - self._lift_obj_z
                warn = check & (tool_rise > _LIFT_TOOL_RISE_M) & (object_rise < _LIFT_OBJECT_RISE_M)
                if warn.any():
                    for i in warn.nonzero().flatten().tolist():
                        logger.warning(
                            "lift: tool rose %.3f m in %.1f s but the object rose %.3f m; the grasp is not holding it",
                            float(tool_rise[i]),
                            _LIFT_CHECK_S,
                            float(object_rise[i]),
                        )
                    self._warned[warn] = LIFT

        grasp = self._phase == GRASP
        done |= grasp & (self._tick >= max(1, round(cfg.grasp_s / dt)))

        action = torch.zeros(n, env.action_manager.total_action_dim, device=env.device)
        action[:, arm.pose] = self._command
        if arm.jaw is not None:
            action[:, arm.jaw] = torch.where(self._phase >= GRASP, cfg.jaw_close, 1.0)

        self._phase[done] += 1
        self._tick[done] = 0
        return action

    @staticmethod
    def _object_in_root(env, robot: str) -> tuple[torch.Tensor, torch.Tensor]:
        """The scene object's pose in the arm's root frame."""
        obj = env.scene["object"].data
        root = env.scene[robot].data
        return subtract_frame_transforms(
            to_torch(root.root_pos_w),
            to_torch(root.root_quat_w),
            to_torch(obj.root_pos_w),
            to_torch(obj.root_quat_w),
        )


def _fmt(vector: torch.Tensor) -> str:
    return "(" + ", ".join(f"{float(v):.3f}" for v in vector) + ")"
