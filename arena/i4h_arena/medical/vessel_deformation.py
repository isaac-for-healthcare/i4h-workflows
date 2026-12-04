# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deformable vessel construction from a patient twin manifest.

The twin stores its centerline graph in patient millimetres, while the solver
expects lumen geometry in Isaac world metres. Doing that conversion in one place
keeps the renderer, the collision solver, and the USD anatomy from each picking
their own units, which is the failure the manifest's explicit transforms exist
to prevent.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from i4h_arena.medical.patient_twin import PatientTwin
from i4h_common.centerline import route_component

if TYPE_CHECKING:  # pragma: no cover - import cycle only matters for type checkers
    from catheter_vasculature_solver.vessel_deformation import CenterlineVesselRuntime

_LOGGER = logging.getLogger(__name__)

# Radii are lengths rather than points, so they scale by the transform's linear
# part instead of going through the full affine.
_MM_TO_M = 0.001

# Wall settings matched to the reference endoluminal scene, omniendo's
# xcath/scenes/s0065.yaml, which drives this same centerline Cosserat vessel
# against this same two-way containment. These four are dimensionless, so they
# carry over despite that scene running at 20x length scale. Its per-iteration
# delta clamps work out to the 5 mm this module already uses.
#: Share of a contact correction the wall absorbs; the catheter takes the rest.
VESSEL_RESPONSE = 0.5
#: Anchor the distal end as well as the root. Held at the root alone, a wall
#: whose bend stiffness is 1.0 does not so much bend under contact as swing
#: about that one anchor, carrying the lumen away from the anatomy with it.
VESSEL_ENDPOINTS_LOCKED = True
#: Wall damping. Undamped, the energy a contact puts into the wall stays there.
VESSEL_LINEAR_DAMPING = 0.01
VESSEL_ANGULAR_DAMPING = 0.01


def vessel_dynamics_fields(
    *,
    endpoints_locked: bool = VESSEL_ENDPOINTS_LOCKED,
    linear_damping: float = VESSEL_LINEAR_DAMPING,
    angular_damping: float = VESSEL_ANGULAR_DAMPING,
) -> dict[str, Any]:
    """Return ``CenterlineDynamicsParams`` fields for the vessel wall.

    Kept apart from the runtime so the boundary conditions and damping can be
    checked without a Warp device, since they are what decide whether the wall
    stays on the anatomy and neither is observable from the rod's own state.

    Args:
        endpoints_locked: Anchor the distal end too, not just the root.
        linear_damping: Wall translational damping, in ``[0, 1]``.
        angular_damping: Wall rotational damping, in ``[0, 1]``.

    Raises:
        ValueError: If either damping falls outside ``[0, 1]``.
    """
    if not 0.0 <= float(linear_damping) <= 1.0:
        raise ValueError(f"linear_damping must be in [0, 1], got {linear_damping}")
    if not 0.0 <= float(angular_damping) <= 1.0:
        raise ValueError(f"angular_damping must be in [0, 1], got {angular_damping}")
    return {
        # The root keeps the vessel registered to the anatomy instead of
        # drifting away under contact, since nothing else constrains it.
        "root_locked": True,
        "endpoints_locked": bool(endpoints_locked),
        "linear_damping": float(linear_damping),
        "angular_damping": float(angular_damping),
    }


def length_scale_from_affine(world_from_patient_m: np.ndarray) -> float:
    """Return the uniform length scale of a patient-to-world transform.

    Args:
        world_from_patient_m: 4x4 affine placing patient metres in the world.

    Raises:
        ValueError: If the transform scales axes unequally. A radius is a single
            scalar per centerline node, so it has no way to express an
            anisotropic lumen, and silently picking one axis would deform the
            vessel differently from the anatomy it is meant to line up with.
    """
    linear = np.asarray(world_from_patient_m, dtype=np.float64)[:3, :3]
    axis_scales = np.linalg.norm(linear, axis=0)
    if not np.allclose(axis_scales, axis_scales[0], rtol=1.0e-5, atol=1.0e-8):
        raise ValueError(
            "world_from_patient_m scales axes unequally "
            f"({axis_scales.tolist()}), so a scalar lumen radius cannot be converted"
        )
    return float(axis_scales[0])


def centerline_data_from_twin(twin: PatientTwin, *, route_piece_only: bool = False) -> Any | None:
    """Build solver ``CenterlineData`` in world metres, or ``None`` if absent.

    Returns ``None`` when the twin carries no centerline graph, which is the
    normal case for phantom and synthetic scenes; callers then run without a
    deformable vessel rather than failing.

    Args:
        twin: Loaded patient twin manifest.
        route_piece_only: Keep only the edges of the centerline piece the
            catheter route runs through (:func:`i4h_common.centerline.route_component`),
            dropping pieces the route cannot reach.
    """
    from catheter_vasculature_solver.vessel_deformation import CenterlineData

    centerline = twin.centerline()
    if centerline is None:
        return None

    points_world_m = np.asarray(twin.patient_mm_to_world(centerline.points_mm), dtype=np.float32)
    edges = np.asarray(centerline.edges, dtype=np.int64).reshape(-1, 2)
    if edges.size and (edges.min() < 0 or edges.max() >= len(points_world_m)):
        raise ValueError(f"centerline_edges index outside centerline_points (0..{len(points_world_m) - 1})")
    if route_piece_only and edges.size:
        in_piece = route_component(centerline.points_mm, edges)
        edges = edges[in_piece[edges[:, 0]] & in_piece[edges[:, 1]]]

    if centerline.radii_mm is None:
        raise ValueError(
            "the deformable vessel needs artifacts.centerline_radii; without lumen radii "
            "there is no wall for the catheter to contact"
        )
    radius_scale = _MM_TO_M * length_scale_from_affine(twin.world_from_patient_m)
    radii_m = np.asarray(centerline.radii_mm, dtype=np.float32).reshape(-1) * radius_scale
    if len(radii_m) != len(points_world_m):
        raise ValueError(
            f"centerline_radii has {len(radii_m)} entries but centerline_points has "
            f"{len(points_world_m)}; one radius per node is required"
        )
    if not np.all(radii_m > 0.0):
        raise ValueError("centerline_radii must be strictly positive")

    start_radii = radii_m[edges[:, 0]]
    end_radii = radii_m[edges[:, 1]]
    return CenterlineData(
        starts=points_world_m[edges[:, 0]],
        ends=points_world_m[edges[:, 1]],
        # The tree builder recovers branching from welded node connectivity, so
        # a single branch id keeps every edge eligible to be joined up.
        branch_ids=np.zeros(len(edges), dtype=np.int32),
        start_radius_min=start_radii,
        end_radius_min=end_radii,
        start_radius_max=start_radii,
        end_radius_max=end_radii,
    )


def centerline_vessel_from_twin(
    twin: PatientTwin,
    *,
    device: str,
    num_envs: int = 1,
    catheter_radius_m: float,
    two_way: bool = True,
    vessel_response: float = VESSEL_RESPONSE,
    interior_deadband: float = 1.0,
    interior_stiffness: float = 0.0,
    max_distance_m: float = 0.05,
    catheter_max_delta_m: float = 0.005,
    vessel_max_delta_m: float = 0.005,
    endpoints_locked: bool = VESSEL_ENDPOINTS_LOCKED,
    linear_damping: float = VESSEL_LINEAR_DAMPING,
    angular_damping: float = VESSEL_ANGULAR_DAMPING,
    params: Any = None,
) -> "CenterlineVesselRuntime | None":
    """Build a per-environment deformable vessel from the twin's centerline.

    Every environment gets its own vessel state, so two-way contact in one
    environment cannot move another environment's wall.

    Args:
        twin: Loaded patient twin manifest.
        device: Warp device string; must match the solver's device.
        num_envs: Independent vessel replicas, one per environment.
        catheter_radius_m: Catheter radius, used to inset the contact surface.
        two_way: Let the catheter push the wall back, not just be constrained.
        vessel_response: Scale on the wall's share of a contact correction.
        interior_deadband: Fraction of the free radius the wire may occupy before
            containment starts pulling it back toward the axis. ``1.0`` reaches
            the wall, which is the one-sided behaviour.
        interior_stiffness: How hard that interior pull acts, in ``[0, 1]``.
            ``0.0`` disables it, leaving containment one-sided.
        max_distance_m: Containment search radius.
        catheter_max_delta_m: Per-iteration clamp on catheter corrections.
        vessel_max_delta_m: Per-iteration clamp on wall corrections.
        endpoints_locked: Anchor the wall's distal end as well as its root.
        linear_damping: Wall translational damping, in ``[0, 1]``.
        angular_damping: Wall rotational damping, in ``[0, 1]``.
        params: Optional ``CenterlineDynamicsParams`` override, which replaces
            the boundary conditions and damping above rather than merging.

    Returns:
        The runtime, or ``None`` when the twin carries no centerline graph.
    """
    return centerline_vessel_from_twins(
        [twin] * int(num_envs),
        device=device,
        catheter_radius_m=catheter_radius_m,
        two_way=two_way,
        vessel_response=vessel_response,
        interior_deadband=interior_deadband,
        interior_stiffness=interior_stiffness,
        max_distance_m=max_distance_m,
        catheter_max_delta_m=catheter_max_delta_m,
        vessel_max_delta_m=vessel_max_delta_m,
        endpoints_locked=endpoints_locked,
        linear_damping=linear_damping,
        angular_damping=angular_damping,
        params=params,
    )


def centerline_vessel_from_twins(
    env_twins: Sequence[PatientTwin],
    *,
    device: str,
    catheter_radius_m: float,
    two_way: bool = True,
    vessel_response: float = VESSEL_RESPONSE,
    interior_deadband: float = 1.0,
    interior_stiffness: float = 0.0,
    max_distance_m: float = 0.05,
    catheter_max_delta_m: float = 0.005,
    vessel_max_delta_m: float = 0.005,
    endpoints_locked: bool = VESSEL_ENDPOINTS_LOCKED,
    linear_damping: float = VESSEL_LINEAR_DAMPING,
    angular_damping: float = VESSEL_ANGULAR_DAMPING,
    params: Any = None,
) -> "CenterlineVesselRuntime | None":
    """Build one deformable vessel per environment, each from its own twin.

    ``env_twins`` holds one twin per environment, so its length is the
    environment count. Environments that share a twin share its centerline
    tree but still get their own wall state. With a single distinct twin this
    is the uniform batch :func:`centerline_vessel_from_twin` has always built;
    with several, the solver pads every vessel to the largest tree. Settings
    are those of :func:`centerline_vessel_from_twin`.

    Returns:
        The runtime, or ``None`` when no twin carries a centerline graph.

    Raises:
        ValueError: If some twins carry a centerline and others do not, since an
            environment without a wall cannot share a batch with ones that have
            one.
    """
    from catheter_vasculature_solver.vessel_deformation import (
        CenterlineDynamicsParams,
        CenterlineVesselRuntime,
        build_centerline_tree,
    )

    twins = list(env_twins)
    if not twins:
        raise ValueError("env_twins needs at least one twin")
    distinct: dict[str, int] = {}
    data = []
    data_twins = []
    env_trees = []
    for twin in twins:
        key = str(Path(twin.source).resolve())
        if key not in distinct:
            distinct[key] = len(data)
            data.append(centerline_data_from_twin(twin))
            data_twins.append(twin)
        env_trees.append(distinct[key])
    missing = [data[index] is None for index in range(len(data))]
    if all(missing):
        return None
    if any(missing):
        raise ValueError("every environment's twin must carry a centerline graph, or none of them")

    contact = {
        "params": params
        or CenterlineDynamicsParams(
            **vessel_dynamics_fields(
                endpoints_locked=endpoints_locked,
                linear_damping=linear_damping,
                angular_damping=angular_damping,
            )
        ),
        "catheter_radius": float(catheter_radius_m),
        "max_distance": float(max_distance_m),
        "two_way": bool(two_way),
        "vessel_response": float(vessel_response),
        "interior_deadband": float(interior_deadband),
        "interior_stiffness": float(interior_stiffness),
        "catheter_max_delta": float(catheter_max_delta_m),
        "vessel_max_delta": float(vessel_max_delta_m),
    }
    trees = [_vessel_tree(build_centerline_tree, entry, twin) for entry, twin in zip(data, data_twins)]
    if len(trees) == 1:
        return CenterlineVesselRuntime.from_tree(trees[0], device=device, num_envs=len(twins), **contact)
    return CenterlineVesselRuntime.from_trees(trees, device=device, env_trees=env_trees, **contact)


def _vessel_tree(build_centerline_tree: Any, entry: Any, twin: PatientTwin) -> Any:
    """Build the solver tree, falling back to the route's piece when it is in pieces.

    The solver stitches centerline pieces that lie within its stitch distance
    and refuses a graph it cannot join into one tree. A segmentation that cuts
    a vessel in two (the aortic arch outside the scan, say) leaves pieces too
    far apart to stitch, and every run on that twin then stops at model init,
    although the catheter route only ever uses one of them. Only in that case
    the tree is rebuilt from the route's piece, with a warning that says what
    was left out; twins the solver already accepts are built exactly as before.
    """
    from catheter_vasculature_solver.vessel_deformation.centerline_data import SceneConfigError

    try:
        return build_centerline_tree(entry)
    except SceneConfigError as error:
        if "disconnected" not in str(error):
            raise
        tree = build_centerline_tree(centerline_data_from_twin(twin, route_piece_only=True))
        _LOGGER.warning("%s", _dropped_pieces_message(twin, error))
        return tree


def _dropped_pieces_message(twin: PatientTwin, error: Exception) -> str:
    """Describe the centerline nodes left out of the vessel, in patient millimetres."""
    centerline = twin.centerline()
    points_mm = np.asarray(centerline.points_mm, dtype=np.float64)
    edges = np.asarray(centerline.edges, dtype=np.int64).reshape(-1, 2)
    in_piece = route_component(points_mm, edges)
    on_edge = np.zeros(len(points_mm), dtype=bool)
    on_edge[edges.reshape(-1)] = True
    dropped = on_edge & ~in_piece
    gap_mm = float("nan")
    if dropped.any() and in_piece.any():
        kept_points = points_mm[in_piece]
        gap_mm = min(float(np.min(np.linalg.norm(kept_points - point, axis=1))) for point in points_mm[dropped])
    return (
        f"patient twin {twin.source}: {error}; the vessel wall is built from the "
        f"centerline piece the catheter route runs through ({int(in_piece.sum())} nodes) and "
        f"leaves out {int(dropped.sum())} nodes the route cannot reach, {gap_mm:.1f} mm away at the nearest"
    )


__all__ = [
    "VESSEL_ANGULAR_DAMPING",
    "VESSEL_ENDPOINTS_LOCKED",
    "VESSEL_LINEAR_DAMPING",
    "VESSEL_RESPONSE",
    "centerline_data_from_twin",
    "centerline_vessel_from_twin",
    "centerline_vessel_from_twins",
    "length_scale_from_affine",
    "vessel_dynamics_fields",
]
