# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare one quiet episode start per solver binding, including vessel and arm history."""

from __future__ import annotations

import logging

import numpy as np
import torch
import warp as wp

_LOGGER = logging.getLogger(__name__)

#: Newton state fields a settled restore carries.
STATE_FIELDS = (("body_q",), ("body_qd",), ("body_f",), ("joint_q",), ("joint_qd",))
#: Newton control fields. Each group lists the Newton 1.9.0rc1 name first and
#: the name it replaced second; one of them must exist.
CONTROL_FIELDS = (("joint_target_q", "joint_target_pos"), ("joint_target_qd", "joint_target_vel"), ("joint_f",))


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


def resolve_fields(container, groups):
    """``(name, array)`` for each alias group of ``container``, failing loudly on a rename.

    Every group must name an attribute the container has, so a field renamed
    upstream raises here instead of silently leaving the restore incomplete.
    An attribute that exists but holds ``None`` is a buffer the model did not
    allocate (no bodies or no joints) and is skipped.
    """
    resolved = []
    for group in groups:
        found = False
        for name in group:
            if not hasattr(container, name):
                continue
            found = True
            value = getattr(container, name)
            if value is not None:
                resolved.append((name, value))
                break
        if not found:
            raise AttributeError(
                f"{type(container).__name__} has none of {group}; the settled reset would silently "
                "skip this field, so update the alias list for the installed Newton"
            )
    return resolved


def legacy_rod_arrays(handle):
    """Owned state read on the next step; scratch rebuilt by the solver is omitted.

    Physics' ``RodStateSnapshot`` walks the solver instead of listing arrays,
    but restores whole arrays and attribute bindings for every world at once.
    A selected reset must leave the other worlds' rows untouched mid-episode,
    so this lists the per-world rows. test_navigation_settling checks that the
    list reproduces the next step exactly, with and without track guidance.
    """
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
    for container, groups in ((state, STATE_FIELDS), (control, CONTROL_FIELDS)):
        # The legacy manager keeps its state outside this call (``state=None``).
        if container is not None:
            arrays += [rows(value, envs) for _, value in resolve_fields(container, groups)]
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
                    name: rows(value, env.num_envs).clone() for name, value in resolve_fields(current, STATE_FIELDS)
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
        # Terms without a route have no rail; that absence is not a rename.
        rails = (getattr(term, "_rail", None) for term in env.action_manager._terms.values())
        self.rails = [rail for rail in rails if rail is not None]
        for rail in self.rails:
            arrays += [getattr(rail, name) for name in ("_arc_m", "_twist_rad", "_seed", "_seeded", "_orientation")]
        self.rigid_pose = None
        self.joint_targets = None
        if "robot" in env.scene.articulations:
            robot = env.scene["robot"]
            self.rigid_pose = (robot.data.joint_pos.torch.clone(), robot.data.joint_vel.torch.clone())
            # Lab's own targets: every write_data_to_sim copies them over the control arrays saved above.
            command = robot.actuators.target_command
            self.joint_targets = (command.position.torch.clone(), command.velocity.torch.clone())
        self.arrays = SavedRows(arrays)

    def restore_joint_targets(self, ids):
        """Give the arm back the joint targets it settled with.

        Lab's ``reset_to`` leaves the recorded joint positions and velocities as the targets. The
        arm action commands positions only, so the recorded velocity would stay the velocity
        target for the whole episode, and the joint velocities a settled start holds are not zero.
        """
        if self.joint_targets is None:
            return
        position, velocity = self.joint_targets
        command = self.env.scene["robot"].actuators.target_command
        command.set_position_index(value=position[ids], env_ids=ids)
        command.set_velocity_index(value=velocity[ids], env_ids=ids)

    def restore(self, ids):
        env = self.env
        if self.rigid_pose is not None:
            position, velocity = self.rigid_pose
            env.scene["robot"].write_joint_state_to_sim(position[ids], velocity[ids], env_ids=ids)
        # Flush Lab's deferred reset before restoring physical solver history.
        env.sim.forward()
        self.arrays.restore(ids)
        for rail in self.rails:
            rail.request_seed()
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
    """Warm only the first whole-batch reset; later selected resets never step neighbours.

    The first whole-batch reset after construction or a solver rebuild steps
    the simulation, with controls at their reset values, for at least six and
    at most thirty simulated seconds (720 to 3,600 physics steps at 1/120 s)
    before returning, and raises if the catheter and vessel do not settle.
    Progress is logged at INFO under this module's logger. Later resets
    restore the saved start without stepping.
    """

    def invalidate_navigation_start(self):
        """Prepare a fresh start on the next whole-batch reset after solver tuning."""
        self._navigation_settled_start = None

    def _reset_idx(self, env_ids):
        # Arena's episode limit can start fewer episodes than were requested and
        # resets only those worlds; its reset_env_ids accumulates them per step.
        arena = hasattr(self, "reset_env_ids")
        before = len(self.reset_env_ids) if arena else 0
        super()._reset_idx(env_ids)
        requested = (
            torch.arange(self.num_envs, device=self.device)[env_ids]
            if isinstance(env_ids, slice)
            else torch.as_tensor(env_ids, device=self.device)
        )
        ids = self.reset_env_ids[before:] if arena else requested
        if len(ids) == 0:
            return
        candidate = NavigationStart(self)
        start = getattr(self, "_navigation_settled_start", None)
        if start is not None and start.identity is candidate.identity:
            start.restore(ids)
            return
        # Settling steps every world, so nothing may be mid-episode. Worlds the
        # episode limit left unstarted are idle and settle with the rest.
        if len(torch.unique(requested)) != self.num_envs:
            raise RuntimeError("initial settling after construction/rebuild requires resetting all environments")
        from i4h_endoluminal.settling import settle

        dt = float(self.cfg.sim.dt)

        def step():
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt)

        def report(seconds, movement):
            _LOGGER.info("catheter settling: %.0f s simulated, peak %.6f mm/step", seconds, movement * 1000)

        _LOGGER.info("catheter settling: preparing the episode start (one-time, up to 30 s simulated)")
        # No env.step(): actions, rewards, episode counters and recorders do not advance.
        try:
            self.navigation_settling_history = settle(step, candidate.positions, dt, report=report)
            candidate.capture()
        except Exception as error:
            settings = getattr(self, "solver_settings", None)
            if settings is None or not settings.recover_settling(error, ids):
                raise
            return
        self._navigation_settled_start = candidate
