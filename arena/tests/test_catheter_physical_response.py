# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Physical reference cases on the maintained numerical catheter solver."""

import math
from dataclasses import dataclass

import numpy as np
import pytest
import warp as wp
from i4h_host.composition import load_case
from i4h_physics.systems.base import System

from i4h_arena.envcfg.endoluminal_navigation.numerical import component_configuration
from i4h_arena.medical.catheter_spec import CatheterRodSpec


@wp.kernel
def point_load(q: wp.array2d(dtype=wp.vec3), mass: wp.array2d(dtype=float), force: wp.vec3, dt: float, last: int):
    world = wp.tid()
    q[world, last] = q[world, last] + force * mass[world, last] * (dt * dt)


@dataclass(eq=False)
class PointLoad(System):
    body: str = "catheter"
    force: tuple = (0.0, 0.0, 0.0)

    def substep_start(self, scene, dt, s, substeps):
        body = scene.body(self.body)
        wp.launch(
            point_load,
            dim=scene.envs,
            inputs=[scene.field("q", body), scene.field("inv_mass", body), wp.vec3(*self.force), dt, body.count - 1],
            device=scene.device,
        )


def native_rod(edges, length, radius, envs=1, dt=0.01, force=None):
    spec = CatheterRodSpec(
        device="cpu",
        num_envs=envs,
        num_segments=edges,
        length_m=length,
        radius_m=radius,
        vessel_enabled=False,
        gravity_world=(0.0, 0.0, 0.0),
        tip_length_m=min(0.025, length / 4),
    )
    cfg = component_configuration(spec)
    if force is not None:
        cfg.systems.append(dict(type="point_load", body="catheter", force=force))
    # The retained elastic reference used RodSolverConfig.newton_iterations=4.
    # Match that reference here; production no-vessel scene budgets are separate.
    sim = load_case(
        dict(
            sim={**cfg.sim, "device": "cpu", "envs": envs, "dt": dt, "iterations": 4},
            assets=cfg.assets,
            systems=cfg.systems,
        ),
        loaders=cfg.loaders,
        systems={**cfg.systems_registry, "point_load": PointLoad},
    )
    return (
        sim,
        next(s for s in sim.systems if s.id == "rod"),
        next(s for s in sim.systems if s.id == "catheter_control"),
    )


@pytest.mark.parametrize("edges", [20, 40])
def test_cantilever_matches_beam_deflection_and_root_load(edges):
    length, radius, force = 0.1, 0.0005, 1e-5
    sim, rod, control = native_rod(edges, length, radius, force=(0.0, force, 0.0))
    for _ in range(1000):
        sim.step()
    ei = 1e9 * 0.1 * math.pi * radius**4 / 4
    tip = sim.scene.field("q", rod.body).numpy()[0, -1]
    assert tip[1] == pytest.approx(force * length**3 / (3 * ei), rel=0.03)
    wrench = -np.r_[control.impulse.numpy()[0, 0], control.moment.numpy()[0, 0]] / sim.dt**2
    np.testing.assert_allclose(wrench[:3], [0.0, force, 0.0], rtol=0.03, atol=1e-8)
    np.testing.assert_allclose(wrench[3:], np.cross(tip, [0.0, force, 0.0]), rtol=0.03, atol=1e-9)


@pytest.mark.parametrize("envs", [1, 3])
def test_twist_transmits_a_pure_couple_even_when_root_force_is_zero(envs):
    from i4h_endoluminal.systems.rods.catheter_control import root_hold

    length, radius, angle, dt = 0.01, 0.0005, 0.1, 0.01
    sim, rod, control = native_rod(2, 2 * length, radius, envs=envs, dt=dt)
    sim.step()
    q0 = wp.quat(0.0, math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4))
    q1 = wp.mul(wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), angle), q0)
    frames = np.tile(np.array([list(q0), list(q1), list(q1)], np.float32), (envs, 1))
    rod.frame_pred.assign(frames)
    rod.iteration(sim.scene, dt, 0, 1)
    gj = (1e9 / 2.6) * 0.4 * math.pi * radius**4 / 2
    multipliers = np.zeros((envs, 2, 6), np.float32)
    multipliers[:, 0, 5] = -(dt**2) * (4 * gj / length) * math.sin(angle / 2)
    rod.lambda_sum.assign(multipliers.ravel())
    control.impulse.zero_()
    control.moment.zero_()
    wp.launch(
        root_hold,
        dim=envs,
        inputs=[rod.lambda_sum, rod.jacobian_rot, 2],
        outputs=[control.impulse, control.moment],
        device="cpu",
    )
    result = -np.column_stack((control.impulse.numpy()[:, 0], control.moment.numpy()[:, 0])) / dt**2
    np.testing.assert_allclose(result[:, :3], 0.0, atol=1e-12)
    np.testing.assert_allclose(result[:, 3], gj / length * math.sin(angle), rtol=1e-5)
    np.testing.assert_allclose(result[:, 4:], 0.0, atol=1e-10)


def test_global_linear_solve_matches_independent_dense_system():
    sim, rod, _ = native_rod(120, 0.3, 0.0005)
    rng = np.random.default_rng(28)
    q = sim.scene.field("q", rod.body)
    value = q.numpy()
    value[:, 1:] += rng.normal(0, 1e-5, value[:, 1:].shape).astype(np.float32)
    q.assign(value)
    sim.step()
    count = 120
    diagonal = rod.diag_blocks.numpy().reshape(count, 6, 6).astype(np.float64)
    off = rod.offdiag_blocks.numpy().reshape(count, 6, 6).astype(np.float64)
    matrix = np.zeros((count * 6, count * 6))
    for edge in range(count):
        row = slice(edge * 6, (edge + 1) * 6)
        matrix[row, row] = diagonal[edge]
        if edge:
            previous = slice((edge - 1) * 6, edge * 6)
            matrix[previous, row] = off[edge]
            matrix[row, previous] = off[edge].T
    expected = np.linalg.solve(matrix, rod.rhs.numpy().astype(np.float64))
    np.testing.assert_allclose(rod.delta_lambda.numpy(), expected, rtol=5e-5, atol=1e-11)
