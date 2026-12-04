# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Prepare one quiet episode start per solver binding, including vessel and arm history."""

from __future__ import annotations

import numpy as np
import torch
import warp as wp


class SavedRows:
    """Explicit per-world tensors, copied only for the worlds being reset."""

    def __init__(self, arrays):
        self.arrays = [(value, value.clone()) for value in arrays]

    def restore(self, ids):
        for destination, source in self.arrays:
            destination[ids] = source[ids]


def rows(array, envs):
    value = wp.to_torch(array)
    if len(value) % envs:
        raise ValueError("settled reset requires uniformly replicated world rows")
    return value.reshape(envs, -1, *value.shape[1:])


def legacy_rod_arrays(handle):
    """Owned state read on the next step; scratch rebuilt by the solver is omitted."""
    rod = handle.rod
    ws = rod._bws if rod._bws is not None else rod._ws
    arrays = [
        rows(getattr(ws, name), rod.num_envs)
        for name in (
            "positions",
            "predicted_positions",
            "velocities",
            "forces",
            "orientations",
            "predicted_orientations",
            "prev_orientations",
            "angular_velocities",
            "torques",
            "lambda_sum",
            "rest_darboux",
        )
    ]
    vessel = handle.vessel
    if vessel is not None:
        arrays += [rows(getattr(vessel.rod, name), rod.num_envs) for name in ("x", "p", "v", "q", "u", "omega")]
        arrays += [rows(getattr(vessel, name), rod.num_envs) for name in ("_contact_depth", "_contact_count")]
    return arrays


def rigid_arrays(state, control, rigid, envs):
    arrays = []
    for container, names in (
        (state, ("body_q", "body_qd", "body_f", "joint_q", "joint_qd")),
        (control, ("joint_target_q", "joint_target_qd", "joint_target_pos", "joint_target_vel", "joint_f")),
    ):
        for name in names:
            value = getattr(container, name, None)
            if value is not None:
                arrays.append(rows(value, envs))
    for name in ("qacc_warmstart", "qfrc_applied", "xfrc_applied", "ctrl", "act", "time"):
        arrays.append(wp.to_torch(getattr(rigid.mjw_data, name)))
    return arrays


class NavigationStart:
    def __init__(self, env):
        self.numerical = hasattr(env, "i4h")
        self.env = env
        if self.numerical:
            self.binding = env.i4h.physics
            self.identity = self.binding
        else:
            from .newton_catheter_physics import require_active_handle

            self.handle = require_active_handle()
            self.identity = self.handle.rod
        self.saved = None
        self.legacy_rigid_state = None

    def positions(self):
        if self.numerical:
            self.env.i4h.sync_views()
            wp.synchronize_device(self.binding.scene.device)
            return self.binding.scene.q.numpy().reshape(self.env.num_envs, -1, 3)
        wp.synchronize_device(self.handle.rod.position_array.device)
        arrays = [self.handle.rod.position_array.numpy()]
        if self.handle.vessel is not None:
            arrays.append(self.handle.vessel.rod.x.numpy())
        return np.concatenate([a.reshape(self.env.num_envs, -1, 3) for a in arrays], axis=1)

    def capture(self):
        env = self.env
        arrays = []
        if self.numerical:
            self.saved = (self.binding.model.state(), self.binding.model.control())
            env.i4h.save(*self.saved)
            env.i4h.sync_views()
            coupled = self.binding.coupled
            if coupled is not None:
                arrays += rigid_arrays(self.binding.state, self.binding.control, coupled.rigid, env.num_envs)
                feedback = getattr(coupled, "feedback_state", None)
                if feedback is not None:
                    arrays += [rows(array, env.num_envs) for array in feedback().values()]
        else:
            from isaaclab_newton.physics import NewtonManager

            arrays += legacy_rod_arrays(self.handle)
            if self.handle.spec.rigid_bodies_enabled:
                from catheter_vasculature_solver.isaaclab_integration.coupled_manager import (
                    NewtonCoupledMJWarpXPBDRodManager,
                )

                manager = NewtonCoupledMJWarpXPBDRodManager
                rigid = manager._rigid_solver
                arrays += rigid_arrays(None, NewtonManager.get_control(), rigid, env.num_envs)
                current = NewtonManager.get_state_0()
                self.legacy_rigid_state = {
                    name: rows(getattr(current, name), env.num_envs).clone()
                    for name in ("body_q", "body_qd", "body_f", "joint_q", "joint_qd")
                    if getattr(current, name, None) is not None
                }
                coupler = manager._coupler
                if coupler is not None:
                    arrays += [
                        rows(getattr(coupler, name), env.num_envs)
                        for name in (
                            "_coupling_forces",
                            "_previous",
                            "_env_forces",
                            "_env_previous",
                            "_proximal_wrench",
                        )
                    ]
        # Include the host route limiter and authored-roll latch, including the
        # external-pose numerical workflow that does not own these in Warp State.
        for term in env.action_manager._terms.values():
            rail = getattr(term, "_rail", None)
            if rail is not None:
                arrays += [getattr(rail, name) for name in ("_arc_m", "_twist_rad", "_seed", "_seeded", "_orientation")]
        self.rigid_pose = None
        if "robot" in env.scene.articulations:
            robot = env.scene["robot"]
            self.rigid_pose = (robot.data.joint_pos.torch.clone(), robot.data.joint_vel.torch.clone())
        self.arrays = SavedRows(arrays)

    def restore(self, ids):
        env = self.env
        if self.rigid_pose is not None:
            position, velocity = self.rigid_pose
            env.scene["robot"].write_joint_state_to_sim(position[ids], velocity[ids], env_ids=ids)
        # Flush Lab's deferred reset before restoring physical solver history.
        env.sim.forward()
        self.arrays.restore(ids)
        if self.legacy_rigid_state is not None:
            from isaaclab_newton.physics import NewtonManager

            # Newton swaps its current/next buffers. Restore the canonical
            # current state to both, independently of the swap parity.
            for state in (NewtonManager.get_state_0(), NewtonManager.get_state_1()):
                for name, saved in self.legacy_rigid_state.items():
                    rows(getattr(state, name), env.num_envs)[ids] = saved[ids]
        if self.numerical:
            env.i4h.order_inputs()
            env.i4h.restore(*self.saved, env_ids=ids)
            env.i4h.sync_views()
        else:
            from isaaclab_newton.physics import NewtonManager

            from .catheter_initialization import publish_reset_state

            wp.synchronize_device(self.handle.rod.position_array.device)
            publish_reset_state(
                self.handle.rod,
                self.handle.particle_range,
                (NewtonManager.get_state_0(), NewtonManager.get_state_1()),
                ids,
            )
            if self.handle.vessel is not None:
                self.handle.vessel.update_surface()
        env.scene["catheter"]._refresh_positions()


class SettledNavigationMixin:
    """Warm only the first whole-batch reset; later selected resets never step neighbours."""

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        ids = torch.arange(self.num_envs, device=self.device)[env_ids] if isinstance(env_ids, slice) else env_ids
        if len(ids) == 0:
            return
        candidate = NavigationStart(self)
        start = getattr(self, "_navigation_settled_start", None)
        if start is not None and start.identity is candidate.identity:
            start.restore(ids)
            return
        if len(torch.unique(ids)) != self.num_envs:
            raise RuntimeError("initial settling after construction/rebuild requires resetting all environments")
        from i4h_endoluminal.settling import settle

        dt = float(self.cfg.sim.dt)

        def step():
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt)

        def report(seconds, movement):
            print(f"[catheter settling] {seconds:.0f}s: {movement * 1000:.6f} mm/step", flush=True)

        # No env.step(): actions, rewards, episode counters and recorders do not advance.
        self.navigation_settling_history = settle(step, candidate.positions, dt, report=report)
        candidate.capture()
        self._navigation_settled_start = candidate
