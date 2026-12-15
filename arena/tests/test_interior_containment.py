# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU physical checks for the numerical two-sided containment kernel."""

import numpy as np
import pytest
import warp as wp
from i4h_endoluminal.loaders.centreline import add_centreline_tree
from i4h_physics import Scene
from i4h_physics.containment_storage import declare_graph_containment
from i4h_physics.scene import ACTIVE, Part, ParticleRest
from i4h_physics.systems.contact.graph_containment import GraphContainment

_AXIS_NODES = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.02, 0.0, 0.0]], np.float32)
_EDGES = np.array([[0, 1], [1, 2]], np.int32)
_TUBE_RADIUS_M, _CATHETER_RADIUS_M = 0.010, 0.001
FREE_RADIUS_M = _TUBE_RADIUS_M - _CATHETER_RADIUS_M


def _project(offsets, deadband, stiffness, two_way=False):
    E = len(offsets)
    scene = Scene("cpu", E, gravity=(0.0, 0.0, 0.0))
    points = np.float32([[[0.01, offset, 0.0]] for offset in offsets])
    rest = ParticleRest(
        q0=points,
        inv_mass=np.ones((E, 1), np.float32),
        radius=np.full((E, 1), _CATHETER_RADIUS_M, np.float32),
        flags=np.full((E, 1), ACTIVE, np.int32),
    )
    cath = scene.add_body("c", rest, {"c": Part(0, 0, 1)})
    tree = add_centreline_tree(
        scene, "v", _AXIS_NODES, _EDGES, np.full(3, _TUBE_RADIUS_M, np.float32), 0, pinned_nodes=[], mass=1.0
    )
    declare_graph_containment(scene, body="c", centreline="v", capacity=8)
    scene.allocate()
    contact = GraphContainment(
        scene,
        body="c",
        centreline="v",
        iterations=1,
        spline=False,
        candidates=False,
        capacity=8,
        two_way=two_way,
        open_root=False,
        max_distance=0.2,
        target_response=1.0,
        source_max_delta=10.0,
        target_max_delta=10.0,
        interior_deadband=deadband,
        interior_stiffness=stiffness,
    )
    wp.copy(scene.q_prev, scene.q)
    contact.iteration(scene, 1 / 120, 0, 1)
    return scene.field("q", cath).numpy()[:, 0, 1], scene.field("q", tree).numpy(), contact


def _contain(offset_m, *, deadband, stiffness, two_way=False):
    moved, tree, contact = _project([offset_m], deadband, stiffness, two_way)
    return (
        moved[0],
        float(contact.contact_depth.numpy()[0]),
        int(contact.contact_count.numpy()[0]),
        bool(np.any(tree[0] != _AXIS_NODES)),
    )


def _contain_batched(offsets_m, *, deadband, stiffness):
    moved, _, contact = _project(offsets_m, deadband, stiffness)
    return moved, contact.contact_count.numpy()


def test_a_wire_inside_the_deadband_is_still_left_alone():
    """The point of a deadband: the inner lumen stays somewhere the wire may be.

    Without this the pull would be prescribing the route rather than bounding
    it, and the shape near the axis would be the centerline's answer instead of
    the solve's.
    """
    offset = 0.4 * FREE_RADIUS_M

    moved, _depth, count, _vessel = _contain(offset, deadband=0.5, stiffness=1.0)

    assert moved == pytest.approx(offset)
    assert count == 0


def test_a_wire_past_the_deadband_is_pulled_back_toward_the_axis():
    offset = 0.8 * FREE_RADIUS_M

    moved, _depth, _count, _vessel = _contain(offset, deadband=0.5, stiffness=1.0)

    assert moved < offset


def test_a_full_strength_pull_stops_exactly_on_the_deadband():
    """The bound that makes stiffness safe to raise.

    At unit stiffness the correction is exactly the overshoot past the deadband,
    so the sample lands on that surface and no stiffness in ``(0, 1]`` can carry
    it further -- past the deadband, through the axis, or out the far side.
    """
    moved, _depth, _count, _vessel = _contain(0.9 * FREE_RADIUS_M, deadband=0.5, stiffness=1.0)

    assert moved == pytest.approx(0.5 * FREE_RADIUS_M, abs=1.0e-6)


def test_a_partial_pull_moves_part_of_the_way():
    offset = 0.9 * FREE_RADIUS_M
    deadband_m = 0.5 * FREE_RADIUS_M

    moved, _depth, _count, _vessel = _contain(offset, deadband=0.5, stiffness=0.25)

    assert moved == pytest.approx(offset - 0.25 * (offset - deadband_m), abs=1.0e-6)


def test_the_pull_never_crosses_the_axis():
    """A correction that overshot the axis would flip the wire's bend direction."""
    for fraction in (0.55, 0.7, 0.85, 0.99):
        moved, _depth, _count, _vessel = _contain(fraction * FREE_RADIUS_M, deadband=0.0, stiffness=1.0)

        assert moved >= 0.0


def test_zero_stiffness_is_the_old_one_sided_test():
    """The shipped default has to be able to reproduce prior measurements."""
    offset = 0.95 * FREE_RADIUS_M

    moved, _depth, count, _vessel = _contain(offset, deadband=0.5, stiffness=0.0)

    assert moved == pytest.approx(offset)
    assert count == 0


def test_a_wire_through_the_wall_is_still_projected_back_in_full():
    """Interior work must not have softened the contact that was already right."""
    outside = FREE_RADIUS_M + 0.002

    moved, depth, count, _vessel = _contain(outside, deadband=0.5, stiffness=0.25)

    assert moved == pytest.approx(FREE_RADIUS_M, abs=1.0e-6)
    assert depth == pytest.approx(0.002, abs=1.0e-6)
    assert count == 1


def test_an_interior_pull_is_not_reported_as_penetration():
    """Otherwise every containment number we have measured becomes unreadable.

    ``contact_depth`` is what the probe prints as worst penetration. Counting a
    pull that happened well inside the lumen would report a wall contact that
    never occurred.
    """
    _moved, depth, count, _vessel = _contain(0.9 * FREE_RADIUS_M, deadband=0.5, stiffness=1.0)

    assert depth == pytest.approx(0.0)
    assert count == 0


def test_an_interior_pull_does_not_deform_the_vessel():
    """It is a regulariser on the wire, not a force the wall exerts.

    A wall that moved here would be responding to a contact that never happened,
    and under two-way coupling that error feeds straight back into the rod.
    """
    _moved, _depth, _count, vessel_moved = _contain(0.9 * FREE_RADIUS_M, deadband=0.5, stiffness=1.0, two_way=True)

    assert not vessel_moved


def test_a_real_contact_still_deforms_the_vessel():
    """The counterpart, so the check above cannot pass by breaking two-way."""
    _moved, _depth, _count, vessel_moved = _contain(FREE_RADIUS_M + 0.002, deadband=0.5, stiffness=1.0, two_way=True)

    assert vessel_moved


def test_the_batched_kernel_applies_the_same_deadband_per_env():
    inside = 0.4 * FREE_RADIUS_M
    past_deadband = 0.9 * FREE_RADIUS_M

    moved, counts = _contain_batched([inside, past_deadband], deadband=0.5, stiffness=1.0)

    assert moved[0] == pytest.approx(inside)
    assert moved[1] == pytest.approx(0.5 * FREE_RADIUS_M, abs=1.0e-6)
    # Neither env touched a wall, so neither may claim a contact.
    assert list(counts) == [0, 0]


def test_the_batched_kernel_still_projects_a_wall_contact():
    moved, counts = _contain_batched([FREE_RADIUS_M + 0.002], deadband=0.5, stiffness=0.25)

    assert moved[0] == pytest.approx(FREE_RADIUS_M, abs=1.0e-6)
    assert list(counts) == [1]
