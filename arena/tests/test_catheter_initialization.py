# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Initial frames and selected resets checked against the maintained CPU rod."""

import numpy as np
import pytest
from i4h_host.composition import load_case
from scipy.spatial.transform import Rotation

from i4h_arena.envcfg.endoluminal_navigation.numerical import component_configuration
from i4h_arena.medical.catheter_initialization import rod_frames_along_polyline
from i4h_arena.medical.catheter_spec import CatheterRodSpec, rest_darboux_along_polyline


def rod_case(points, envs=1, **kwargs):
    edges = len(points) - 1
    pitch = np.linalg.norm(points[1] - points[0])
    spec = CatheterRodSpec(
        device="cpu",
        num_envs=envs,
        num_segments=edges,
        length_m=edges * pitch,
        origin_world_m=tuple(points[0]),
        track_direction_world=tuple((points[1] - points[0]) / pitch),
        initial_path_world_m=tuple(map(tuple, points)),
        vessel_enabled=False,
        **kwargs,
    )
    cfg = component_configuration(spec)
    sim = load_case(
        dict(sim={**cfg.sim, "device": "cpu", "envs": envs}, assets=cfg.assets, systems=cfg.systems),
        loaders=cfg.loaders,
        systems=cfg.systems_registry,
    )
    return sim, next(s for s in sim.systems if s.id == "rod")


@pytest.mark.parametrize("direction", [(1, 0, 0), (0, 1, 0), (0, 0, -1), (1, 2, -3)])
def test_arbitrary_straight_pose_satisfies_constraints_and_survives_a_step(direction):
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    points = np.array([0.2, -0.1, 0.4]) + np.arange(25)[:, None] * 0.005 * direction
    sim, rod = rod_case(points)
    frames = rod.frame.numpy()
    axes = Rotation.from_quat(frames).apply([0.0, 0.0, 1.0])
    stretch = np.diff(points, axis=0) - 0.0025 * (axes[:-1] + axes[1:])
    assert np.max(np.abs(stretch)) < 1e-7
    np.testing.assert_allclose(frames[:-1], np.broadcast_to(frames[0], frames[:-1].shape), atol=1e-6)
    sim.step()
    np.testing.assert_allclose(sim.scene.field("q", rod.body).numpy()[0], points, atol=2e-6)


@pytest.mark.parametrize("envs", [1, 3])
def test_reset_restores_pose_and_momentum_without_reallocation_or_neighbor_changes(envs):
    sim, rod = rod_case(_curve(), envs=envs)
    fields = [sim.scene.field(name, rod.body) for name in ("q", "q_prev", "qd")]
    fields += [rod.frame, rod.frame_pred, rod.omega]
    original = [a.numpy().copy().reshape(envs, -1, a.numpy().shape[-1]) for a in fields]
    pointers = [a.ptr for a in fields]
    for a in fields:
        a.assign(np.full_like(a.numpy(), 0.3))
    sim.reset([envs - 1])
    for a, before, ptr in zip(fields, original, pointers):
        assert a.ptr == ptr
        values = a.numpy().reshape(envs, -1, a.numpy().shape[-1])
        np.testing.assert_array_equal(values[-1], before[-1])
        if envs > 1:
            np.testing.assert_array_equal(values[:-1], np.float32(0.3))


@pytest.mark.parametrize("envs", [1, 3])
def test_authored_rest_curvature_is_dimensionless_and_leaves_the_tip_unchanged(envs):
    import torch

    points = _curve()
    sim, rod = rod_case(points, envs=envs, rest_curvature_from_path=True, tip_length_m=0.01)
    expected = rest_darboux_along_polyline(torch.tensor(sim.scene.field("q", rod.body).numpy()[0]), 0.005).numpy()
    actual = rod.rest_darboux.numpy()[0]
    np.testing.assert_allclose(actual[:-2], expected[:-2], atol=2e-7)
    np.testing.assert_array_equal(actual[-2:], 0.0)
    short = rest_darboux_along_polyline(torch.tensor(points), 0.005)
    long = rest_darboux_along_polyline(torch.tensor(points * 1000), 5.0)
    np.testing.assert_allclose(short.numpy(), long.numpy(), atol=1e-7)


def _curve(edges=24, radius=0.1, pitch=0.005):
    # Equal chord lengths make length errors independent of resampling.
    angle = np.arange(edges + 1) * (2.0 * np.arcsin(pitch / (2.0 * radius)))
    return np.column_stack((radius * np.cos(angle), radius * np.sin(angle), np.full_like(angle, 0.2)))


def test_spatial_curve_has_continuous_frames_without_material_twist():
    u = np.linspace(0.0, 1.5 * np.pi, 80)
    points = np.column_stack((np.cos(u), np.sin(u), 0.2 * u))
    frames = rod_frames_along_polyline(points)
    np.testing.assert_allclose(np.linalg.norm(frames, axis=1), 1.0, atol=1.0e-7)
    assert np.all(np.sum(frames[:-1] * frames[1:], axis=1) > 0.0)
    relative = Rotation.from_quat(frames[:-1]).inv() * Rotation.from_quat(frames[1:])
    np.testing.assert_allclose(relative.as_rotvec()[:, 2], 0.0, atol=1.0e-7)
    axes = Rotation.from_quat(frames).apply([0.0, 0.0, 1.0])
    np.testing.assert_allclose(axes[0], (points[1] - points[0]) / np.linalg.norm(points[1] - points[0]), atol=1e-7)


@pytest.mark.parametrize(
    "points",
    [
        np.zeros((1, 3)),
        np.zeros((3, 2)),
        [[0, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [np.nan, 0, 1]],
        [[0, 0, 0], [0, 0, 1], [0, 0, 0]],
    ],
)
def test_invalid_seed_geometry_is_rejected(points):
    with pytest.raises(ValueError):
        rod_frames_along_polyline(points)


def _soft_runs(stiffness: np.ndarray) -> tuple[int, int]:
    """Softened edge count and how many separate softened stretches there are.

    A correct taper is one stretch at the distal end of each rod, so the run
    count is what distinguishes a tapered rod from the same profile stamped
    repeatedly along one.
    """
    ratio = stiffness[:, 0] / stiffness[:, 0].max()
    soft = (ratio < 0.95).astype(int)
    return int(soft.sum()), int(np.diff(soft).clip(min=0).sum() + soft[0])
