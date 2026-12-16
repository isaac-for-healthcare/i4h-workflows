# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Align a mounted catheter without changing its patient-frame starting curve."""

from __future__ import annotations

import numpy as np


def pose_error(actual, desired):
    """Translation and shortest rotation vector for xyzw poses."""
    a, b = np.asarray(actual, dtype=float), np.asarray(desired, dtype=float)
    aq, bq = a[3:] / np.linalg.norm(a[3:]), b[3:] / np.linalg.norm(b[3:])
    vector = bq[3] * aq[:3] - aq[3] * bq[:3] - np.cross(aq[:3], bq[:3])
    scalar = np.dot(aq, bq)
    if scalar < 0:
        vector, scalar = -vector, -scalar
    length = np.linalg.norm(vector)
    rotation = vector * (2 * np.arctan2(length, scalar) / length) if length > 1e-12 else 2 * vector
    return np.r_[a[:3] - b[:3], rotation]


def aligned_home(forward, home, lower, upper, desired, shift_lower=(-0.5, -0.5), shift_upper=(0.5, 0.5)):
    """Solve home joints and horizontal cart displacement with its height/heading fixed.

    ``forward`` evaluates only scratch FK and returns the flange-mounted root.
    The bounded minimum-norm update keeps the solution near the configured home.
    """
    count = len(home)
    x = np.r_[home, 0.0, 0.0]
    low, high = np.r_[lower, shift_lower], np.r_[upper, shift_upper]

    def residual(value):
        pose = np.asarray(forward(value[:count]), dtype=float).copy()
        pose[:2] += value[count:]
        return pose_error(pose, desired)

    for _ in range(100):
        error = residual(x)
        if np.linalg.norm(error[:3]) < 8e-6 and np.linalg.norm(error[3:]) < 8e-6:
            return x[:count], x[count:]
        epsilon = 0.002  # Resolve float32 FK above roundoff, including joints near zero.
        basis = np.eye(count + 2) * epsilon
        jacobian = np.column_stack([(residual(x + row) - residual(x - row)) / (2 * epsilon) for row in basis])
        delta = np.linalg.lstsq(jacobian, -error, rcond=1e-5)[0]
        free = ~(((x <= low + 1e-8) & (delta < 0)) | ((x >= high - 1e-8) & (delta > 0)))
        if not free.all():
            delta[:] = 0
            delta[free] = np.linalg.lstsq(jacobian[:, free], -error, rcond=1e-5)[0]
        delta *= min(1.0, 0.15 / max(np.max(np.abs(delta)), 1e-12))
        for scale in (1.0, 0.5, 0.25, 0.125):
            candidate = np.clip(x + scale * delta, low, high)
            if np.linalg.norm(residual(candidate)) < np.linalg.norm(error):
                x = candidate
                break
        else:
            break
    raise ValueError(f"Cannot align catheter mount within joint/cart limits: pose error {residual(x)}")


def align_mounted_arm(env, env_ids):
    """Restore the selected arm/mount first, then its patient-aligned rod state."""
    import newton
    import torch
    import warp as wp

    robot = env.scene["robot"]
    binding = env.i4h.physics
    model = binding.model
    cached = getattr(env, "_mounted_arm_alignment", None)
    if cached is None or cached[0] is not model:
        control = next(s for s in env.i4h.systems if s.id == "catheter_control")
        names = [f"panda_joint{i}" for i in range(1, 8)]
        joint_ids, _ = robot.find_joints(names, preserve_order=True)
        joint_world, body_world = model.joint_world.numpy(), model.body_world.numpy()
        scratch = model.state()
        original = binding.state.joint_q.numpy().copy()
        mounts = env.cfg.sim.physics.solver_cfg.mounts["catheter"]["offset"]
        root = robot.data.root_link_pose_w.torch.clone()
        targets = robot.data.default_joint_pos.torch.clone()
        variants = control.rod.body.variant_of_env
        starts, orientations = control.track_start.numpy(), control.base_orientation.numpy()
        table_cfg, cart_cfg = env.scene["patient_table"].cfg, env.scene["arm_cart"].cfg
        for world in range(env.num_envs):
            joints = [
                next(
                    i
                    for i, label in enumerate(model.joint_label)
                    if joint_world[i] == world and str(label).endswith("/" + name)
                )
                for name in names
            ]
            hand = next(
                i
                for i, label in enumerate(model.body_label)
                if body_world[i] == world and str(label).endswith("/panda_hand")
            )
            q_ids, d_ids = model.joint_q_start.numpy()[joints], model.joint_qd_start.numpy()[joints]
            mount = mounts["per_env"][world] if isinstance(mounts, dict) else mounts
            offset = wp.transform(wp.vec3(*mount[0]), wp.quat(*mount[1]))
            desired = np.r_[starts[variants[world]], orientations[variants[world]]]

            def forward(q):
                value = original.copy()
                value[q_ids] = q
                scratch.joint_q.assign(value)
                newton.eval_fk(model, scratch.joint_q, scratch.joint_qd, scratch)
                pose = scratch.body_q.numpy()[hand]
                mounted = wp.transform(wp.vec3(*pose[:3]), wp.quat(*pose[3:])) * offset
                return np.r_[np.array(mounted.p), np.array(mounted.q)]

            base_y, table_y = float(root[world, 1]), table_cfg.init_state.pos[1]
            clearance = (table_cfg.spawn.size[1] + cart_cfg.spawn.size[1]) / 2 + 0.01
            shift_lower, shift_upper = [-0.5, -0.5], [0.5, 0.5]
            if base_y < table_y:
                shift_upper[1] = min(0.5, table_y - clearance - base_y)
            else:
                shift_lower[1] = max(-0.5, table_y + clearance - base_y)
            q, shift = aligned_home(
                forward,
                targets[world, joint_ids].cpu().numpy(),
                model.joint_limit_lower.numpy()[d_ids] + 0.01,
                model.joint_limit_upper.numpy()[d_ids] - 0.01,
                desired,
                shift_lower,
                shift_upper,
            )
            root[world, :2] += torch.as_tensor(shift, device=robot.device, dtype=root.dtype)
            targets[world, joint_ids] = torch.as_tensor(q, device=robot.device, dtype=targets.dtype)
        env._mounted_arm_alignment = (model, root, targets)
        from i4h_arena.embodiments.franka_catheter import place_arm_carts

        cart = env.scene["arm_cart"].cfg.init_state.pos
        positions = [(float(row[0]), float(row[1]), float(cart[2])) for row in root[:, :3].cpu().numpy()]
        place_arm_carts(env, None, positions)
    _, root, targets = env._mounted_arm_alignment
    robot.write_root_link_pose_to_sim_index(root_pose=root[env_ids], env_ids=env_ids)
    robot.write_joint_position_to_sim_index(position=targets[env_ids], env_ids=env_ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(targets[env_ids]), env_ids=env_ids)
    robot.set_joint_position_target_index(target=targets[env_ids], env_ids=env_ids)
    env.sim.forward()
    env.i4h.reset(env_ids)
    env.i4h.initialize_particle_history(env_ids)
