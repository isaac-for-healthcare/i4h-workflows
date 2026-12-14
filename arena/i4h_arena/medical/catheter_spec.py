# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Catheter anatomy, physical settings and geometry shared by navigation adapters."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

# Light: the vessel adapter defers its own solver import, so naming the wall
# defaults here keeps them from drifting apart from the builder that uses them.
from i4h_arena.medical.vessel_deformation import (
    VESSEL_ANGULAR_DAMPING,
    VESSEL_ENDPOINTS_LOCKED,
    VESSEL_LINEAR_DAMPING,
    VESSEL_RESPONSE,
)

if TYPE_CHECKING:
    # Annotation-only. Arena is on the light discovery path and must not pull
    # torch in at import time.
    import torch

CONTAINMENT_STAGE_ENV_VAR = "I4H_CATHETER_CONTAINMENT"
DAMPING_ENV_VAR = "I4H_CATHETER_DAMPING"
CLEANUP_SWEEPS_ENV_VAR = "I4H_CATHETER_CLEANUP"
INTERIOR_CONTAINMENT_ENV_VAR = "I4H_CATHETER_INTERIOR"
CLEANUP_ROUNDS_ENV_VAR = "I4H_CATHETER_ROUNDS"
SEGMENT_COUNT_ENV_VAR = "I4H_CATHETER_SEGMENTS"
REST_CURVATURE_ENV_VAR = "I4H_CATHETER_REST_CURVATURE"
TIP_EDGES_ENV_VAR = "I4H_CATHETER_TIP_EDGES"
TIP_LENGTH_ENV_VAR = "I4H_CATHETER_TIP_LENGTH_MM"
CONTACT_ITERATIONS_ENV_VAR = "I4H_CATHETER_CONTACT_ITERATIONS"
VESSEL_COMPLIANCE_ENV_VAR = "I4H_CATHETER_VESSEL"

BEND_STIFFNESS_ENV_VAR = "I4H_CATHETER_BEND"

#: Documented overrides of the numerical arm's coupling fields on
#: :class:`CatheterRodSpec`; see :func:`numerical_coupling_settings`.
COUPLING_SOLVER_ENV_VAR = "I4H_CATHETER_COUPLING"
COUPLING_ITERATIONS_ENV_VAR = "I4H_CATHETER_COUPLING_ITERATIONS"
COUPLING_RELAXATION_ENV_VAR = "I4H_CATHETER_COUPLING_RELAXATION"
COUPLING_SOLVERS = ("sequential", "proxy")
COUPLING_RELAXATIONS = ("fixed", "aitken")

#: Documented overrides of the numerical scene's per-substep iteration counts on
#: :class:`CatheterRodSpec`; see :func:`numerical_iteration_settings`. The
#: contact coupling count shares ``I4H_CATHETER_CONTACT_ITERATIONS`` with the
#: legacy solver.
VESSEL_SWEEPS_ENV_VAR = "I4H_CATHETER_VESSEL_SWEEPS"
VESSEL_PRE_SWEEPS_ENV_VAR = "I4H_CATHETER_VESSEL_PRE_SWEEPS"
CONTAINMENT_PASSES_ENV_VAR = "I4H_CATHETER_CONTAINMENT_PASSES"

#: Spec field, override and smallest accepted value of each numerical iteration count.
_NUMERICAL_ITERATIONS = (
    ("contact_coupling_iterations", CONTACT_ITERATIONS_ENV_VAR, 1),
    ("vessel_sweeps", VESSEL_SWEEPS_ENV_VAR, 1),
    ("vessel_pre_sweeps", VESSEL_PRE_SWEEPS_ENV_VAR, 0),
    ("containment_passes", CONTAINMENT_PASSES_ENV_VAR, 1),
)

#: Spatial resolution. Material stiffness is independent of this count.
DEFAULT_NUM_SEGMENTS = 120


def _checked_coupling(solver: Any, iterations: Any, relaxation: Any, source: str) -> dict[str, Any]:
    """Validate numerical coupling settings, naming where a bad value came from."""
    if solver not in COUPLING_SOLVERS:
        raise ValueError(f"{source}: coupling solver must be one of {COUPLING_SOLVERS}, got {solver!r}")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError(f"{source}: coupling iterations must be a positive integer, got {iterations!r}")
    if relaxation not in COUPLING_RELAXATIONS:
        raise ValueError(f"{source}: coupling relaxation must be one of {COUPLING_RELAXATIONS}, got {relaxation!r}")
    return {"coupling_solver": solver, "coupling_iterations": iterations, "coupling_relaxation": relaxation}


def numerical_coupling_settings(spec: CatheterRodSpec, environ: Any = None) -> dict[str, Any]:
    """The numerical arm's coupling settings: the spec's fields, then any env overrides.

    ``I4H_CATHETER_COUPLING``, ``I4H_CATHETER_COUPLING_ITERATIONS`` and
    ``I4H_CATHETER_COUPLING_RELAXATION`` override ``coupling_solver``,
    ``coupling_iterations`` and ``coupling_relaxation`` for experiments without
    editing the scene. An invalid override raises here, naming the variable,
    rather than reaching the solver.
    """
    env = environ if environ is not None else os.environ
    solver = env.get(COUPLING_SOLVER_ENV_VAR, spec.coupling_solver)
    relaxation = env.get(COUPLING_RELAXATION_ENV_VAR, spec.coupling_relaxation)
    iterations: Any = spec.coupling_iterations
    raw = env.get(COUPLING_ITERATIONS_ENV_VAR)
    if raw is not None:
        try:
            iterations = int(str(raw).strip())
        except ValueError:
            iterations = raw
    overridden = [
        name
        for name in (COUPLING_SOLVER_ENV_VAR, COUPLING_ITERATIONS_ENV_VAR, COUPLING_RELAXATION_ENV_VAR)
        if name in env
    ]
    source = ", ".join(overridden) if overridden else "CatheterRodSpec"
    return _checked_coupling(solver, iterations, relaxation, source)


def numerical_iteration_settings(spec: CatheterRodSpec, environ: Any = None) -> dict[str, int]:
    """The numerical scene's per-substep iteration counts: the spec's fields, then any env overrides.

    ``I4H_CATHETER_CONTACT_ITERATIONS``, ``I4H_CATHETER_VESSEL_SWEEPS``,
    ``I4H_CATHETER_VESSEL_PRE_SWEEPS`` and ``I4H_CATHETER_CONTAINMENT_PASSES``
    override ``contact_coupling_iterations``, ``vessel_sweeps``,
    ``vessel_pre_sweeps`` and ``containment_passes``. Each count is a launch
    count inside the captured substep, so it trades fidelity for step time
    directly. An invalid override raises here, naming the variable.
    """
    env = environ if environ is not None else os.environ
    settings = {}
    for name, variable, smallest in _NUMERICAL_ITERATIONS:
        value: Any = getattr(spec, name)
        source = "CatheterRodSpec"
        if variable in env:
            source = variable
            try:
                value = int(str(env[variable]).strip())
            except ValueError:
                value = env[variable]
        if isinstance(value, bool) or not isinstance(value, int) or value < smallest:
            raise ValueError(f"{source}: {name} must be an integer of at least {smallest}, got {value!r}")
        settings[name] = value
    return settings


def validate_replay_iterations(spec: CatheterRodSpec, environ: Any = None) -> None:
    """Reject launch overrides that would change the recorded episode's iteration counts."""
    effective = numerical_iteration_settings(spec, environ)
    for name, variable, _ in _NUMERICAL_ITERATIONS:
        recorded = getattr(spec, name)
        if effective[name] != recorded:
            raise ValueError(f"{variable} conflicts with recorded {name}={recorded}")


def _unit_track_direction(values) -> tuple[float, float, float]:
    """Normalize once, preserving already-unit directions exactly across JSON reconstruction."""
    direction = np.asarray(values, dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("track_direction_world must be finite and non-zero")
    # A previous normalization can leave a one-ulp norm error. Dividing again
    # changes episode identity despite representing the same insertion axis.
    if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-15):
        direction = direction / norm
    return tuple(float(value) for value in direction)


def containment_stage_override(environ: Any = None) -> str | None:
    """``"pre"`` or ``"post"`` from ``I4H_CATHETER_CONTAINMENT``, else ``None``.

    An experiment switch, so the two stagings can be measured back to back
    against ``I4H_CATHETER_PROBE`` without editing the scene. Anything
    unrecognised is ignored rather than raising: a mistyped diagnostic should
    not decide how the physics runs.
    """
    raw = (environ if environ is not None else os.environ).get(CONTAINMENT_STAGE_ENV_VAR, "")
    stage = str(raw).strip().lower()
    return stage if stage in ("pre", "post") else None


def rod_damping_override(environ: Any = None) -> float | None:
    """Rod damping from ``I4H_CATHETER_DAMPING``, or ``None`` when unset.

    The predict step scales velocity by ``1 - damping``, so ``1.0`` is fully
    quasi-static: velocity and gravity are zeroed every substep and each step
    becomes a pure geometric projection. That is the setting Mosaic credits for
    their containment result, and it is the one worth pairing with
    ``containment_stage="pre"``.

    Values outside ``[0, 1]`` are ignored, since anything above one would flip
    the sign of the velocity it scales.
    """
    raw = (environ if environ is not None else os.environ).get(DAMPING_ENV_VAR, "")
    try:
        damping = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return damping if 0.0 <= damping <= 1.0 else None


def cleanup_sweeps_override(environ: Any = None) -> int | None:
    """Cleanup sweep count from ``I4H_CATHETER_CLEANUP``, or ``None`` when unset.

    Sweep count is the one containment knob with a monotone measured response
    and no measured cost, so it is worth being able to walk it against
    ``I4H_CATHETER_PROBE`` without a restart argument. ``0`` is meaningful --
    it disables the pass -- so it is accepted; negatives are not.
    """
    raw = (environ if environ is not None else os.environ).get(CLEANUP_SWEEPS_ENV_VAR, "")
    try:
        sweeps = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return sweeps if sweeps >= 0 else None


def cleanup_rounds_override(environ: Any = None) -> int | None:
    """Alternation rounds from ``I4H_CATHETER_ROUNDS``, or ``None`` when unset.

    ``1`` is meaningful -- it restores the original sequencing, where the sweeps
    run once after containment and overrule it -- so it is accepted. Zero and
    negatives are not, since there has to be at least one cleanup pass.
    """
    raw = (environ if environ is not None else os.environ).get(CLEANUP_ROUNDS_ENV_VAR, "")
    try:
        rounds = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return rounds if rounds >= 1 else None


def segment_count_override(environ: Any = None) -> int | None:
    """Rod segment count from ``I4H_CATHETER_SEGMENTS``, or ``None`` when unset.

    Refinement is the one knob that changes what the rod is able to represent
    rather than how hard it is pushed, so it is worth walking against
    ``I4H_CATHETER_PROBE`` without editing the embodiment. Pair it with
    :func:`mesh_invariant_bend_stiffness`, or the rod gets dramatically floppier
    as it refines.

    Values below two are rejected: a single segment has no interior joint and
    so no bend constraint at all.
    """
    raw = (environ if environ is not None else os.environ).get(SEGMENT_COUNT_ENV_VAR, "")
    try:
        segments = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return segments if segments >= 2 else None


def rest_curvature_override(environ: Any = None) -> float | None:
    """Optional unloaded-shaft curvature scale; zero disables seeding.

    This changes the material rest shape, independently of placement and
    orientation initialization. Full seeding is a diagnostic control unless
    the intended catheter is actually manufactured with the vessel's shape.
    """
    raw = (environ if environ is not None else os.environ).get(REST_CURVATURE_ENV_VAR, "")
    try:
        scale = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return scale if 0.0 <= scale <= 1.0 else None


def tip_bend_rest_component(polyline_turn_rad: float, num_tip_edges: int) -> float:
    """Per-edge rest Darboux value realizing a given turn of the tip polyline.

    Mirrors what the solver's tip-bend kernels write, so the mapping can be
    checked without a GPU. See
    the numerical tip controller
    for the derivation of the ``2n - 1``; the short version is that
    ``rest_darboux`` turns *frames* while the polyline follows the midpoints
    between them, losing half a hinge at the tip.

    Args:
        polyline_turn_rad: Requested turn of the tip polyline, in radians.
        num_tip_edges: Edges the bend is spread over.

    Returns:
        The value written into each tip edge's local-X rest curvature.
    """
    if num_tip_edges < 1:
        raise ValueError(f"num_tip_edges must be at least 1, got {num_tip_edges}")
    return math.sin(float(polyline_turn_rad) / float(2 * num_tip_edges - 1))


def tip_bend_polyline_turn_rad(rest_component: float, num_tip_edges: int) -> float:
    """The turn a per-edge rest curvature actually produces, inverting the above.

    Exists to measure the mapping rather than restate it: a test that only
    checks ``sin`` against ``asin`` proves nothing about whether the polyline
    turns by the requested amount. Out-of-range components clamp rather than
    raise, matching ``asin`` on a value the solve could have pushed slightly
    past one.
    """
    if num_tip_edges < 1:
        raise ValueError(f"num_tip_edges must be at least 1, got {num_tip_edges}")
    clamped = min(1.0, max(-1.0, float(rest_component)))
    return float(2 * num_tip_edges - 1) * math.asin(clamped)


def max_faithful_tip_bend_rad(num_tip_edges: int) -> float:
    """Largest request the mapping reproduces exactly, ``(2n - 1) pi / 2``.

    Past it ``asin(sin(x))`` folds back and a larger request realizes a smaller
    turn. Generous at the shipped ten edges (29.8 rad) and tight at one
    (``pi / 2``), which is the case worth guarding since the tip band is now
    sweepable down to a single edge.
    """
    if num_tip_edges < 1:
        raise ValueError(f"num_tip_edges must be at least 1, got {num_tip_edges}")
    return float(2 * num_tip_edges - 1) * math.pi / 2.0


def bend_stiffness_override(environ: Any = None) -> float | None:
    """Bend stiffness from ``I4H_CATHETER_BEND``, else ``None``.

    This dimensionless multiplier scales the physical section rigidity EI.
    It is applied after ``solver_overrides`` so a diagnostic sweep can override
    the scene's authored material. Segment length is accounted for by the
    solver's compliance; no mesh-dependent multiplier is needed here.

    Zero and negatives are ignored rather than treated as a floppy rod, since
    the sweep only moves upward and a zero here would silently remove the
    constraint being measured.
    """
    raw = (environ if environ is not None else os.environ).get(BEND_STIFFNESS_ENV_VAR, "")
    try:
        stiffness = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return stiffness if stiffness > 0.0 else None


def tip_edge_count_override(environ: Any = None) -> int | None:
    """Legacy diagnostic edge-count override for the distal tip.

    Prefer a physical tip length, which remains consistent on mesh refinement.
    Zero disables the steerable band for rest-curvature experiments.
    """
    raw = (environ if environ is not None else os.environ).get(TIP_EDGES_ENV_VAR, "")
    try:
        edges = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return edges if edges >= 0 else None


def seeded_rest_curvature_scale(
    *,
    from_path: bool,
    spec_scale: float,
    override: float | None,
) -> float | None:
    """Scale to seed the rest shape at, or ``None`` to leave the rod straight.

    Separated from the solver build so the precedence is testable without a
    solver. An override turns seeding on by itself, since the sweep would
    otherwise need the spec flag flipped first and the environment would only
    be able to change the strength of something already enabled.

    A scale of zero declines seeding however it arrives, which is what makes
    ``0`` the sweep's control arm rather than a request to seed nothing.
    """
    scale = float(spec_scale if override is None else override)
    if scale <= 0.0:
        return None
    return scale if (from_path or override is not None) else None


def interior_containment_override(environ: Any = None) -> tuple[float, float] | None:
    """``(deadband, stiffness)`` from ``I4H_CATHETER_INTERIOR``, else ``None``.

    Written ``"deadband,stiffness"``, both fractions in ``[0, 1]`` -- so
    ``"0.5,0.25"`` leaves the inner half of the lumen free and pulls at quarter
    strength beyond it. The two only mean anything together, which is why they
    share one variable: a deadband with no stiffness does nothing, and a
    stiffness with the deadband at the wall is the one-sided behaviour.
    """
    raw = (environ if environ is not None else os.environ).get(INTERIOR_CONTAINMENT_ENV_VAR, "")
    parts = str(raw).split(",")
    if len(parts) != 2:
        return None
    try:
        deadband, stiffness = (float(part.strip()) for part in parts)
    except (TypeError, ValueError):
        return None
    if not (0.0 <= deadband <= 1.0 and 0.0 <= stiffness <= 1.0):
        return None
    return deadband, stiffness


def vessel_compliance_override(environ: Any = None) -> tuple[float, float, float] | None:
    """``(response, linear_damping, angular_damping)`` from ``I4H_CATHETER_VESSEL``.

    Written ``"response,linear_damping,angular_damping"``, all three fractions
    in ``[0, 1]`` -- so ``"0.5,0.01,0.01"`` restates the defaults. They share a
    variable because they trade off against each other: how much of a contact
    correction the wall takes, and how much of the resulting motion survives to
    the next step. Returns ``None`` when unset or unparsable, leaving the
    spec's values alone, since a mistyped diagnostic should not pick the
    physics.
    """
    raw = (environ if environ is not None else os.environ).get(VESSEL_COMPLIANCE_ENV_VAR, "")
    parts = str(raw).split(",")
    if len(parts) != 3:
        return None
    try:
        response, linear_damping, angular_damping = (float(part.strip()) for part in parts)
    except (TypeError, ValueError):
        return None
    if not all(0.0 <= value <= 1.0 for value in (response, linear_damping, angular_damping)):
        return None
    return response, linear_damping, angular_damping


# Isaac's world is Z-up, while the standalone rod solver's config defaults to
# Y-down. Naming the world value here keeps a scene that wants weight from
# inheriting a gravity vector pointing sideways.
GRAVITY_WORLD_Z_UP = (0.0, 0.0, -9.81)

# A guidewire in blood is close to neutrally buoyant, so its weight in air is a
# load the real device does not carry -- and one the wall then has to resist.
# The reference endoluminal scene runs with gravity off for the same reason.
GRAVITY_NEUTRAL_BUOYANCY = (0.0, 0.0, 0.0)


def tip_bend_stiffness_profile(
    shaft_value: float, num_edges: int, num_tip_edges: int, tip_fraction: float
) -> np.ndarray:
    """Per-edge bend stiffness for a guidewire with a stiff shaft and a floppy tip.

    A real J-tip wire is built this way: the proximal shaft carries full stiffness
    so it stays pushable, and the distal edges are relieved so the tip deflects
    against a vessel wall instead of levering the shaft off the lumen axis. The
    blend is a raised cosine so the transition has no stiffness step for the
    constraint solve to ring on.

    Returns a ``(num_edges,)`` array running from ``shaft_value`` down to
    ``shaft_value * tip_fraction`` over the last ``num_tip_edges`` entries.
    """
    if not 0.0 < tip_fraction <= 1.0:
        raise ValueError(f"tip_fraction must be in (0, 1], got {tip_fraction}")
    if num_tip_edges < 0:
        raise ValueError(f"num_tip_edges must not be negative, got {num_tip_edges}")
    profile = np.full(int(num_edges), float(shaft_value), dtype=np.float32)
    taper = int(min(num_tip_edges, num_edges))
    if taper == 0 or tip_fraction == 1.0:
        return profile
    # One at the shaft end of the taper, zero at the very tip.
    u = np.arange(taper, dtype=np.float64) / max(taper - 1, 1)
    weight = 0.5 * (1.0 + np.cos(np.pi * u))
    profile[num_edges - taper :] = shaft_value * (tip_fraction + (1.0 - tip_fraction) * weight)
    return profile


def segment_inverse_inertia(mass_kg: float, radius_m: float, segment_length_m: float) -> float:
    """Inverse transverse moment of inertia of one rod segment, ``12 / (m (3r^2 + L^2))``.

    The solid-cylinder value about a diameter through its centre of mass. This is
    the quantity the rod's bending response scales with: it says how much frame
    rotation a given off-axis push buys.
    """
    if not mass_kg > 0.0:
        raise ValueError(f"mass_kg must be positive, got {mass_kg}")
    if not radius_m > 0.0:
        raise ValueError(f"radius_m must be positive, got {radius_m}")
    if not segment_length_m > 0.0:
        raise ValueError(f"segment_length_m must be positive, got {segment_length_m}")
    inertia = mass_kg * (3.0 * radius_m * radius_m + segment_length_m * segment_length_m) / 12.0
    return 1.0 / inertia


def nearest_on_polyline(points: np.ndarray, path: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closest point on ``path`` for each of ``points``.

    Returns the closest positions, the index of the owning path edge, and how
    far along that edge the closest point sits, in ``[0, 1]``. The fraction is
    handed back because the caller usually wants to interpolate something else
    along the same edge, such as the lumen radius.
    """
    if path.shape[0] < 2:
        raise ValueError(f"centerline needs at least two samples, got {path.shape[0]}")
    start, end = path[:-1], path[1:]
    along = end - start
    length_sq = np.einsum("ij,ij->i", along, along)
    # A degenerate edge collapses to its start point rather than dividing by
    # zero; duplicated samples do occur in extracted centerlines.
    length_sq = np.where(length_sq > 0.0, length_sq, 1.0)
    offset = points[:, None, :] - start[None, :, :]
    fraction = np.clip(np.einsum("nmj,mj->nm", offset, along) / length_sq, 0.0, 1.0)
    projected = start[None, :, :] + fraction[:, :, None] * along[None, :, :]
    edge = np.linalg.norm(points[:, None, :] - projected, axis=2).argmin(axis=1)
    rows = np.arange(points.shape[0])
    return projected[rows, edge], edge, fraction[rows, edge]


def bend_radii_m(positions_world_m: Any) -> np.ndarray:
    """Radius of curvature at every interior node, in metres.

    The circumradius of each consecutive triple, which is what makes this
    comparable across segment counts: refining the rod leaves the circle through
    three samples of the same physical curve roughly where it was, while a
    per-node turning angle halves. That is the trap the chord percentages set,
    and the reason this is a radius rather than an angle.

    A radius is also the number the wire can be judged against. Anatomical
    curves run tens of millimetres; a guidewire folded on itself turns inside a
    few. Nothing else in :func:`containment_report` can tell those apart,
    because containment is a radial test that a fold staying inside the lumen
    never trips, and a fold does not change arc length either.

    Straight runs have no finite circle through them and come back as ``inf``
    rather than a large number that would read as a gentle bend. Coincident
    samples are ``inf`` for the same reason: no bend is defined there.
    """
    points = np.asarray(positions_world_m, dtype=np.float64).reshape(-1, 3)
    if points.shape[0] < 3:
        return np.empty(0, dtype=np.float64)
    back = points[1:-1] - points[:-2]
    forward = points[2:] - points[1:-1]
    span = points[2:] - points[:-2]
    # ``|back x forward|`` is twice the triangle's area, so the circumradius
    # ``abc / 4A`` is the product of the side lengths over twice this.
    twice_area = np.linalg.norm(np.cross(back, forward), axis=1)
    sides = np.linalg.norm(back, axis=1) * np.linalg.norm(forward, axis=1) * np.linalg.norm(span, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        radii = sides / (2.0 * twice_area)
    return np.where(twice_area > 0.0, radii, np.inf)


def containment_report(
    positions_world_m: Any,
    *,
    path_world_m: Any,
    lumen_radii_m: Any,
    segment_length_m: float,
    kink_radius_m: float = 0.010,
) -> dict[str, float]:
    """How far the rod sits outside the lumen, and what it did to its own chords.

    ``positions_world_m`` is ``(num_points, 3)`` for a single environment.
    Penetration is measured against the wall interpolated at the nearest point on
    the centerline, signed so that negative is clearance and positive is through
    the wall. A particle on the axis of an 8 mm vessel therefore reports -8 mm.

    Chords come back as a percentage of ``segment_length_m`` because an
    inextensible rod stored with unequal chords is the specific damage that
    containment-after-solve does, and a single chord is meaningless in absolute
    mm.

    Summed over the rod it is not meaningless, which is what ``arc_excess_mm``
    is for: how much arc length the rod is carrying beyond its rest length. The
    chord     percentages describe how that excess is distributed and move when the
    cleanup sweeps redistribute it, so they can improve while the rod holds just
    as much excess as before. The total only moves when arc length is actually
    injected or removed, and it is comparable across segment counts, which the
    percentages are not. Insertion that arrives as excess here rather than as
    tip travel is insertion the operator does not get.

    ``min_bend_radius_mm`` is the one figure here that can see a fold. Neither
    penetration nor arc length can: a tip doubled back on itself sits well
    inside the lumen and carries exactly the arc length it had straight, so both
    report a healthy rod while the wire is kinked and the tip has stopped
    tracking. ``min_bend_radius_node`` says where, which is worth having because
    a tight radius at the distal end is a folded tip and the same radius
    mid-shaft is usually just anatomy.

    A minimum over a hundred-odd nodes is dominated by its worst one, though, so
    it cannot say whether the rod holds a single hairpin or is kinked
    throughout. Measured runs sit at the fold floor of half a segment length in
    every sample of every configuration, which is exactly the reading those two
    cases share. ``kinked_nodes`` and ``bend_radius_p05_mm`` separate them:
    a localized fold leaves the count in the low single digits and the
    percentile out at anatomical scale, while a rod-wide problem moves both.
    ``first_kinked_node`` and ``last_kinked_node`` then say whether the kinked
    nodes are one block or scattered, which is the difference between a buckled
    section that swallows insertion and a discretization that creases
    everywhere.

    Args:
        positions_world_m: ``(num_points, 3)`` particle positions.
        path_world_m: ``(num_samples, 3)`` centerline the lumen is measured on.
        lumen_radii_m: Vessel radius at each centerline sample.
        segment_length_m: Rest length of one edge.
        kink_radius_m: Bend radius at or below which a node counts as kinked.
            Defaults to 10 mm, which is under the tightest curve on the s0011
            route -- the raw centerline bottoms out at 13.1 mm and the rod's
            seeded shape at 14.4 mm -- so anatomy alone cannot trip it. In
            absolute metres rather than segment lengths, since the whole point
            is to compare a fold against the vessel rather than against the
            discretization.
    """
    points = np.asarray(positions_world_m, dtype=np.float64).reshape(-1, 3)
    path = np.asarray(path_world_m, dtype=np.float64).reshape(-1, 3)
    radii = np.asarray(lumen_radii_m, dtype=np.float64).reshape(-1)
    if points.shape[0] < 2:
        raise ValueError(f"need at least two rod particles, got {points.shape[0]}")
    if path.shape[0] < 2:
        raise ValueError(f"centerline needs at least two samples, got {path.shape[0]}")
    if radii.shape[0] != path.shape[0]:
        raise ValueError(f"{radii.shape[0]} radii for {path.shape[0]} centerline samples")
    if not segment_length_m > 0.0:
        raise ValueError(f"segment_length_m must be positive, got {segment_length_m}")

    closest, edge, span = nearest_on_polyline(points, path)
    wall = radii[:-1][edge] + span * (radii[1:][edge] - radii[:-1][edge])
    penetration = np.linalg.norm(points - closest, axis=1) - wall

    chords = np.linalg.norm(np.diff(points, axis=0), axis=1)
    percent = 100.0 / float(segment_length_m)
    arc_length_m = float(chords.sum())
    rest_length_m = float(segment_length_m) * float(chords.shape[0])
    curvature_radii = bend_radii_m(points)
    tightest_m = float(curvature_radii.min()) if curvature_radii.size else float("inf")
    # Interior nodes start at 1, so the argmin shifts to index the rod itself.
    tightest_node = int(curvature_radii.argmin()) + 1 if curvature_radii.size else -1
    # Interpolating between two infinities gives a nan rather than an infinity,
    # and a rod straight enough for its 5th percentile to land there has no
    # kinks worth a number either way, so both collapse to ``inf``.
    spread_m = float("inf")
    if curvature_radii.size:
        with np.errstate(invalid="ignore"):
            percentile = float(np.percentile(curvature_radii, 5.0))
        if np.isfinite(percentile):
            spread_m = percentile
    tight = curvature_radii <= float(kink_radius_m)
    kinked = int(tight.sum())
    # Where those nodes sit, which separates a coil from scattered creases. The
    # count alone cannot: nine adjacent folded nodes are a buckled distal
    # section that swallows insertion, and nine spread over the rod are a
    # discretization problem. Interior nodes start at 1, matching
    # ``min_bend_radius_node``.
    if kinked:
        indices = np.flatnonzero(tight)
        first_kinked, last_kinked = int(indices[0]) + 1, int(indices[-1]) + 1
    else:
        first_kinked, last_kinked = -1, -1
    return {
        "worst_penetration_mm": float(penetration.max()) * 1000.0,
        "particles_outside": int((penetration > 0.0).sum()),
        "num_particles": int(points.shape[0]),
        "chord_min_pct": float(chords.min()) * percent,
        "chord_max_pct": float(chords.max()) * percent,
        "arc_length_mm": arc_length_m * 1000.0,
        "rest_length_mm": rest_length_m * 1000.0,
        "arc_excess_mm": (arc_length_m - rest_length_m) * 1000.0,
        "min_bend_radius_mm": tightest_m * 1000.0,
        "min_bend_radius_node": tightest_node,
        "bend_radius_p05_mm": spread_m * 1000.0,
        "kinked_nodes": kinked,
        "first_kinked_node": first_kinked,
        "last_kinked_node": last_kinked,
        "num_bend_nodes": int(curvature_radii.size),
    }


def relative_darboux(q1: torch.Tensor, q2: torch.Tensor, length_m: float) -> torch.Tensor:
    """The Darboux vector between consecutive rod frames, ``2 vec(q1* q2) / L``.

    This is physical curvature in inverse metres. The active XPBD rest buffer
    instead stores dimensionless quaternion components; multiply by L/2 before
    writing there. Quaternions are x, y, z, w.

    Args:
        q1: ``(..., 4)`` frame at the proximal end of each edge.
        q2: ``(..., 4)`` frame at its distal end.
        length_m: Edge length the curvature is expressed per metre of.

    Returns:
        ``(..., 3)`` curvature and twist in the material frame.
    """
    import torch

    x1, y1, z1, w1 = -q1[..., 0], -q1[..., 1], -q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    vec = torch.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )
    return 2.0 * vec / float(length_m)


def rest_darboux_along_polyline(positions_world_m: torch.Tensor, segment_length_m: float) -> torch.Tensor:
    """Dimensionless XPBD rest values from local-Z transported rod frames.

    The active constraint subtracts rest_darboux from Im(conj(q0) * q1),
    without dividing by segment length. Physical curvature from
    relative_darboux must therefore be multiplied by L/2 before storage.
    This optional material rest shape is independent of initial placement.
    """
    import torch

    from .catheter_initialization import rod_frames_along_polyline

    if not segment_length_m > 0.0:
        raise ValueError("segment_length_m must be positive")
    frames = torch.as_tensor(
        rod_frames_along_polyline(positions_world_m.detach().cpu().numpy()),
        dtype=positions_world_m.dtype,
        device=positions_world_m.device,
    )
    return relative_darboux(frames[:-1], frames[1:], segment_length_m) * (0.5 * segment_length_m)


# Slots: Isaac Lab configclasses (the numerical asset cfg's rod_spec) assign every field of a nested
# dataclass that has a __dict__, which a frozen one refuses.
@dataclass(frozen=True, slots=True)
class CatheterEnvAnatomy:
    """One environment's patient: its vessel, access site, route and catheter length.

    Attributes:
        patient_twin_manifest: Twin supplying this environment's vessel.
        origin_world_m: Access site, where the catheter's proximal end starts.
        track_direction_world: Unit insertion direction at the access site.
        length_m: Catheter length, sized to this route. Every environment keeps
            the spec's ``num_segments``, so this sets the segment length.
        initial_path_world_m: Ordered route the rod is seeded and guided along.
        lumen_radii_m: Vessel radius at each route sample, or ``None``.
    """

    patient_twin_manifest: str
    origin_world_m: tuple[float, float, float]
    track_direction_world: tuple[float, float, float]
    length_m: float
    initial_path_world_m: tuple[tuple[float, float, float], ...]
    lumen_radii_m: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.length_m) or self.length_m <= 0.0:
            raise ValueError(f"length_m must be finite and positive, got {self.length_m}")
        if len(self.initial_path_world_m) < 2:
            raise ValueError("initial_path_world_m needs at least two samples")
        if self.lumen_radii_m is not None:
            if len(self.lumen_radii_m) != len(self.initial_path_world_m):
                raise ValueError(
                    f"lumen_radii_m must have one entry per path sample, got "
                    f"{len(self.lumen_radii_m)} for {len(self.initial_path_world_m)}"
                )
            if min(self.lumen_radii_m) <= 0.0:
                raise ValueError("lumen_radii_m must be positive")
        object.__setattr__(self, "track_direction_world", _unit_track_direction(self.track_direction_world))


@dataclass
class CatheterRodSpec:
    """Scene-level description of the catheter rod and its vessel.

    Attributes:
        num_envs: Independent environments. Each gets its own rod and, when a
            vessel is present, its own deformable wall.
        env_anatomies: One :class:`CatheterEnvAnatomy` per environment, for a
            batch whose environments hold different patients. Its length must
            equal ``num_envs``. The single-patient fields below (origin,
            direction, length, path, radii and twin) then describe environment
            0, so readers that only ever look at one environment are unchanged.
            Left unset, every environment shares those fields.
        device: Warp device string shared by the rod, the vessel, and Newton.
        origin_world_m: Proximal end of the catheter in Isaac world metres.
        track_direction_world: Insertion direction at the origin.
        length_m: Initial catheter length.
        num_segments: Rod segments; particles per environment is this plus one.
        radius_m: Catheter radius, used for both contact and rendering.
        patient_twin_manifest: Twin supplying the vessel centerline. Without
            one the rod runs against no wall.
        vessel_enabled: Set ``False`` to run the rod with contact off even when
            a twin is available, which is useful for isolating rod behaviour.
        gravity_world: World-frame gravity. Zero by default, since a guidewire
            in blood is near neutrally buoyant; pass ``GRAVITY_WORLD_Z_UP`` for
            a scene that wants the rod to carry its own weight.
        vessel_endpoints_locked: Anchor the vessel wall's distal end as well as
            its root. Held at the root alone, a wall whose bend stiffness is
            1.0 does not bend under contact so much as swing about that single
            anchor, which is how the probe came to report the whole wire
            outside a lumen the wire had itself carried 15 mm off the anatomy.
        vessel_response: Share of each contact correction the wall absorbs,
            leaving the rest to the catheter. At ``1.0`` the wall yields
            completely and the wire is never actually contained by anything.
        vessel_linear_damping: Wall translational damping, in ``[0, 1]``.
            Undamped, the energy a contact puts into the wall stays there.
        vessel_angular_damping: Wall rotational damping, in ``[0, 1]``.
            ``I4H_CATHETER_VESSEL`` walks the response and both dampings live.
        rigid_bodies_enabled: Set ``True`` when the scene also spawns rigid
            articulations, such as a robot arm carrying the catheter drive.
            The rod-only solver has no rigid integrator, so a scene with an
            arm needs the coupled MJWarp + XPBD manager instead.
        drive_body_name: Name of the rigid body holding the catheter's proximal
            end, such as an arm flange. Setting it turns on two-way coupling, so
            the holder feels the catheter's weight, stiffness, buckling and
            vessel contact instead of only pushing it. Requires
            ``rigid_bodies_enabled``, since a rod-only scene has no body to push
            on. Left unset, contact stays one-way.
        track_guidance: Hold the shaft on ``initial_path_world_m`` during the
            solve, leaving the distal tip free. Containment only tests whether a
            particle is inside the lumen, never where along it the particle
            belongs, so without this the shaft is free to slide and bunch:
            measured chords run from 3% to 380% of rest. Off by default because
            it prescribes the route the wire takes, which is only the intended
            behaviour when that route is known.
        track_stage: ``"pre"`` or ``"post"`` — which side of the constraint
            solve guidance runs on. ``"pre"`` is the useful one, since the
            distance constraints then get the last word and are what restore the
            spacing; ``"post"`` leaves guidance as the final say on position.
        track_free_distal_length_m: Length of shaft nearest the tip that
            guidance leaves free, which is what turns guidance from a whole-
            route prescription into a proximal rail. Unset, guidance holds
            everything but the steerable tip and the wire simply follows the
            seeded path. Set it longer than the route still to be navigated and
            guidance only holds shaft that has already been somewhere, which is
            the part that has no freedom left anyway: the operator keeps full
            authority over every millimetre still ahead of the tip.

            This removes the lateral freedom a proximal fold needs, and real
            procedures get the same effect for free: the wire there is inside
            an introducer and against vessel it already traversed. On its own
            it is not sufficient, because guidance skips the prescribed root --
            see ``proximal_feed_span_m`` for the other half.
        proximal_feed_span_m: Baseline over which the insertion direction is
            measured, from the root toward the tip. Insertion advances the root
            along this direction, so measuring it across one 4 mm segment lets
            a fold at the root aim the very push that deepens it, which is the
            loop that ends attempts here: node 1's bend radius fell from 61 mm
            to 15 mm over 400 steps of pushing, and the shaft then buckled
            rather than advancing. Measured over several centimetres instead,
            the direction barely registers the fold. Unset, the rod's own first
            segment is used, which is the solver's historical behaviour.
        rest_curvature_from_path: Optionally manufacture the shaft's unloaded
            rest shape from the seeded path, leaving the distal tip separate.
            Requires ``initial_path_world_m``. Disabled by default: initial
            placement in a curved vessel does not prescribe material curvature.
            Earlier sweeps used incompatible curvature units and frame axes;
            those divergence measurements do not apply to the corrected helper.
        containment_cleanup_iterations: Legacy position-only length sweeps,
            used only when ``contact_coupling_iterations=0``. Retained for
            controlled comparisons with the previous post-solve pipeline.
        containment_cleanup_relaxation: Fraction of each legacy length
            correction to apply, in (0, 1].
        containment_cleanup_rounds: Legacy alternations between contact and
            position-only length sweeps, dividing the total sweep budget.
        containment_interior_deadband: How much of the radius the wire is free to
            occupy before containment starts pulling it back toward the vessel
            axis, as a fraction. ``1.0`` reaches the wall and is the one-sided
            behaviour, where a particle inside the lumen is corrected by nothing.

            One-sided containment is why sweeping harder relocates the bend
            rather than removing it. Excess arc length has to go somewhere, and
            with no preference for the axis anywhere inside the lumen, sideways
            is free -- so the sweeps only choose whether the tip or the shaft
            carries it. A deadband takes the free lateral room away without
            prescribing a route: inside it the shape is still the solve's answer.
        containment_interior_stiffness: How hard the interior pull acts per
            collision iteration, in ``[0, 1]``. ``0`` restores one-sided
            containment. At ``1`` a sample lands exactly on the deadband
            surface, so no value here can carry one past it toward the axis.
            ``I4H_CATHETER_INTERIOR`` walks both live against the probe.
        rest_curvature_scale: Fraction of the centerline's curvature to adopt as
            rest shape, when ``rest_curvature_from_path`` is on. Below ``1.0``
            the rod keeps some preference for straightening, which is what a
            real guidewire in a curved vessel has.
        track_stiffness: Blend toward the path per iteration, in ``[0, 1]``. A
            blend rather than a snap, so guidance argues with the elastic solve
            instead of overruling it as the hard containment projection does.
        physical_rotational_inertia: Use cylinder inertia around the material
            axes. Enabled so wall contact can turn a frame consistently with
            the catheter's mass and dimensions; identity inertia is retained
            only as an explicit legacy comparison.
        containment_stage: Legacy pre/post ordering used when coupling is
            disabled. Coupled iterations reconcile contact and elasticity
            within the solve instead of selecting a final position override.
        drive_mount_local: Grip point in the drive body's local frame, in
            metres. The transmitted wrench is shifted from this point to the
            body's center of mass using its authored mass properties.
        contact_coupling_iterations: Number of alternating live-wall and
            global elastic solves per substep, updating stretch/shear and
            bend/twist together with positions and material frames. Zero
            selects the legacy global solve plus cleanup.
        vessel_sweeps: Numerical scene only. Colored Gauss-Seidel sweeps of
            the vessel wall's Cosserat rod in every contact coupling
            iteration. ``I4H_CATHETER_VESSEL_SWEEPS`` overrides it.
        vessel_pre_sweeps: Numerical scene only. Wall sweeps once per
            substep, after prediction and before the coupling iterations.
            ``I4H_CATHETER_VESSEL_PRE_SWEEPS`` overrides it.
        containment_passes: Numerical scene only. Catheter-against-wall
            containment projections in every contact coupling iteration.
            ``I4H_CATHETER_CONTAINMENT_PASSES`` overrides it.
        tip_length_m: Distal steering span in metres, rounded up to whole
            segments. Default 25 mm preserves approximately ten edges at the
            current s0011 resolution. Set from the intended device geometry.
        tip_bend_fraction: Bend stiffness of the most distal edge as a fraction
            of the shaft's, cosine-blended over the tip. One leaves the rod
            uniform. Relieving the tip is how a real J-tip wire is built, and
            it lets the tip deflect off a wall rather than levering the shaft
            out of the lumen.
        soft_contact_overrides: Extra fields forwarded to the coupled solver
            cfg, which is where the particle-shape contact material lives.
        solver_overrides: Extra fields forwarded to ``XPBDRodSolverCfg``.
        coupling_solver: Numerical arm coupling between the rigid arm and the
            rod: ``"sequential"`` (default) or the opt-in ``"proxy"``.
            ``I4H_CATHETER_COUPLING`` overrides it; see
            :func:`numerical_coupling_settings`.
        coupling_iterations: Repeated coupled solves per physics step, at
            least one. ``I4H_CATHETER_COUPLING_ITERATIONS`` overrides it.
        coupling_relaxation: ``"fixed"`` (default) or ``"aitken"``, which
            weights each environment separately.
            ``I4H_CATHETER_COUPLING_RELAXATION`` overrides it.
    """

    num_envs: int = 1
    device: str = "cuda:0"
    origin_world_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    track_direction_world: tuple[float, float, float] = (1.0, 0.0, 0.0)
    length_m: float = 0.4
    num_segments: int = DEFAULT_NUM_SEGMENTS
    radius_m: float = 0.0005
    patient_twin_manifest: str | None = None
    vessel_enabled: bool = True
    gravity_world: tuple[float, float, float] = GRAVITY_NEUTRAL_BUOYANCY
    rigid_bodies_enabled: bool = False
    drive_body_name: str | None = None
    drive_mount_local: tuple[float, float, float] = (0.0, 0.0, 0.0)
    initial_path_world_m: tuple[tuple[float, float, float], ...] | None = None
    lumen_radii_m: tuple[float, ...] | None = None
    physical_rotational_inertia: bool = True
    containment_stage: str = "post"
    track_guidance: bool = False
    track_stage: str = "pre"
    track_stiffness: float = 0.35
    track_free_distal_length_m: float | None = None
    proximal_feed_span_m: float | None = None
    rest_curvature_from_path: bool = False
    rest_curvature_scale: float = 1.0
    containment_cleanup_iterations: int = 128
    containment_cleanup_relaxation: float = 1.0
    containment_cleanup_rounds: int = 8
    containment_interior_deadband: float = 0.5
    containment_interior_stiffness: float = 0.25
    vessel_endpoints_locked: bool = VESSEL_ENDPOINTS_LOCKED
    vessel_response: float = VESSEL_RESPONSE
    vessel_linear_damping: float = VESSEL_LINEAR_DAMPING
    vessel_angular_damping: float = VESSEL_ANGULAR_DAMPING
    tip_bend_fraction: float = 1.0
    tip_length_m: float = 0.025
    contact_coupling_iterations: int = 32
    vessel_sweeps: int = 4
    vessel_pre_sweeps: int = 4
    containment_passes: int = 2
    soft_contact_overrides: dict[str, Any] = field(default_factory=dict)
    solver_overrides: dict[str, Any] = field(default_factory=dict)
    env_anatomies: tuple[CatheterEnvAnatomy, ...] | None = None
    contrast_padding: int | None = None
    lumen_padding: tuple[int, int, int] | None = None
    mount_offset_override: Any = None
    model_parameters: dict[str, Any] | None = None
    fluoroscopy_settings: dict[str, Any] | None = None
    coupling_solver: str = "sequential"
    coupling_iterations: int = 2
    coupling_relaxation: str = "fixed"

    def __post_init__(self) -> None:
        _checked_coupling(self.coupling_solver, self.coupling_iterations, self.coupling_relaxation, "CatheterRodSpec")
        if self.num_envs < 1:
            raise ValueError(f"num_envs must be positive, got {self.num_envs}")
        if self.num_segments < 1:
            raise ValueError(f"num_segments must be positive, got {self.num_segments}")
        if self.length_m <= 0.0:
            raise ValueError(f"length_m must be positive, got {self.length_m}")
        if self.radius_m <= 0.0:
            raise ValueError(f"radius_m must be positive, got {self.radius_m}")
        if self.env_anatomies is not None:
            self.env_anatomies = tuple(self.env_anatomies)
            if len(self.env_anatomies) != self.num_envs:
                raise ValueError(
                    f"env_anatomies holds {len(self.env_anatomies)} patients for {self.num_envs} "
                    "environments; give exactly one patient per environment"
                )
        if not math.isfinite(self.tip_length_m) or not 0.0 < self.tip_length_m <= min(self.env_lengths_m()):
            raise ValueError("tip_length_m must be finite, positive, and no longer than the catheter")
        for name in ("vessel_response", "vessel_linear_damping", "vessel_angular_damping"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be a finite fraction in [0, 1], got {getattr(self, name)}")
        if (
            int(self.contact_coupling_iterations) != self.contact_coupling_iterations
            or self.contact_coupling_iterations < 0
        ):
            raise ValueError("contact_coupling_iterations must be a nonnegative integer")
        for name, _, smallest in _NUMERICAL_ITERATIONS[1:]:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < smallest:
                raise ValueError(f"CatheterRodSpec: {name} must be an integer of at least {smallest}, got {value!r}")
        if self.drive_body_name is not None and not self.rigid_bodies_enabled:
            raise ValueError(
                f"drive_body_name={self.drive_body_name!r} asks the catheter's holder to feel "
                "its reaction, but rigid_bodies_enabled is False, so the scene has no rigid "
                "body to push on. Set rigid_bodies_enabled, or leave drive_body_name unset to "
                "keep contact one-way."
            )
        if self.containment_stage not in ("pre", "post"):
            raise ValueError(f"containment_stage must be 'pre' or 'post', got {self.containment_stage!r}")
        if not 0.0 < self.tip_bend_fraction <= 1.0:
            raise ValueError(f"tip_bend_fraction must be in (0, 1], got {self.tip_bend_fraction}")
        if self.lumen_radii_m is not None:
            if self.initial_path_world_m is None:
                raise ValueError("lumen_radii_m describes initial_path_world_m, which is unset")
            if len(self.lumen_radii_m) != len(self.initial_path_world_m):
                raise ValueError(
                    f"lumen_radii_m must have one entry per path sample, got "
                    f"{len(self.lumen_radii_m)} for {len(self.initial_path_world_m)}"
                )
            if min(self.lumen_radii_m) <= 0.0:
                raise ValueError("lumen_radii_m must be positive")
        self.track_direction_world = _unit_track_direction(self.track_direction_world)
        if self.track_free_distal_length_m is not None and self.track_free_distal_length_m <= 0.0:
            raise ValueError(f"track_free_distal_length_m must be positive, got {self.track_free_distal_length_m}")
        if self.proximal_feed_span_m is not None and self.proximal_feed_span_m <= 0.0:
            raise ValueError(f"proximal_feed_span_m must be positive, got {self.proximal_feed_span_m}")

    @property
    def num_points(self) -> int:
        return int(self.num_segments) + 1

    @property
    def segment_length_m(self) -> float:
        return float(self.length_m) / float(self.num_segments)

    @property
    def wants_vessel(self) -> bool:
        return bool(self.vessel_enabled) and (self.patient_twin_manifest is not None or self.per_env_anatomy)

    @property
    def per_env_anatomy(self) -> bool:
        """Whether the environments hold their own patients rather than sharing one."""
        return self.env_anatomies is not None

    def env_lengths_m(self) -> tuple[float, ...]:
        """Catheter length in each environment."""
        if self.env_anatomies is None:
            return (float(self.length_m),) * int(self.num_envs)
        return tuple(float(anatomy.length_m) for anatomy in self.env_anatomies)

    def proximal_feed_nodes(self) -> np.ndarray:
        """Per-environment tangent baseline, rounded up to whole segments."""
        if self.proximal_feed_span_m is None:
            return np.ones(self.num_envs, dtype=np.int64)
        return np.clip(np.ceil(self.proximal_feed_span_m / self.env_segment_lengths_m()), 1, self.num_segments).astype(
            np.int64
        )

    def distal_free_edges(self) -> np.ndarray:
        """Per-environment guidance window, retaining the shared tip default."""
        if self.track_free_distal_length_m is None:
            return np.full(self.num_envs, rod_solver_cfg(self).tip_num_edges, dtype=np.int64)
        return np.clip(self.track_free_distal_length_m / self.env_segment_lengths_m(), 0, self.num_segments).astype(
            np.int64
        )

    def env_segment_lengths_m(self) -> np.ndarray:
        """Segment rest length in each environment, ``(num_envs,)``."""
        return np.asarray(self.env_lengths_m(), dtype=np.float64) / float(self.num_segments)

    def env_twin_manifests(self) -> tuple[str | None, ...]:
        """Twin manifest of each environment."""
        if self.env_anatomies is None:
            return (self.patient_twin_manifest,) * int(self.num_envs)
        return tuple(anatomy.patient_twin_manifest for anatomy in self.env_anatomies)

    def env_paths_world_m(self) -> tuple[tuple[tuple[float, float, float], ...] | None, ...]:
        """Seeded route of each environment, ``None`` on a straight track."""
        if self.env_anatomies is None:
            return (self.initial_path_world_m,) * int(self.num_envs)
        return tuple(anatomy.initial_path_world_m for anatomy in self.env_anatomies)

    def env_lumen_radii_m(self) -> tuple[tuple[float, ...] | None, ...]:
        """Lumen radii along each environment's route."""
        if self.env_anatomies is None:
            return (self.lumen_radii_m,) * int(self.num_envs)
        return tuple(anatomy.lumen_radii_m for anatomy in self.env_anatomies)

    def env_origins_world_m(self) -> np.ndarray:
        """Access site of each environment, ``(num_envs, 3)``."""
        if self.env_anatomies is None:
            return np.tile(np.asarray(self.origin_world_m, dtype=np.float32), (int(self.num_envs), 1))
        return np.asarray([anatomy.origin_world_m for anatomy in self.env_anatomies], dtype=np.float32)

    def env_track_directions_world(self) -> np.ndarray:
        """Insertion direction of each environment, ``(num_envs, 3)``."""
        if self.env_anatomies is None:
            return np.tile(np.asarray(self.track_direction_world, dtype=np.float32), (int(self.num_envs), 1))
        return np.asarray([anatomy.track_direction_world for anatomy in self.env_anatomies], dtype=np.float32)

    def env_initial_positions(self) -> np.ndarray:
        """Initial particle positions of every environment, ``(num_envs, num_points, 3)``."""
        if self.env_anatomies is None:
            return np.broadcast_to(self.initial_positions(), (int(self.num_envs), self.num_points, 3)).copy()
        from i4h_arena.medical.centerline import sample_polyline

        return np.stack(
            [
                np.asarray(
                    sample_polyline(
                        np.asarray(anatomy.initial_path_world_m, dtype=np.float32),
                        np.linspace(0.0, float(anatomy.length_m), self.num_points),
                    ),
                    dtype=np.float32,
                )
                for anatomy in self.env_anatomies
            ]
        )

    def initial_positions(self) -> np.ndarray:
        """Initial particle positions along the vessel path or straight entry axis.

        Seeding the rod's shape from the centerline is initialization, not
        control: the catheter starts inside the lumen and XPBD takes over from
        there. Resampling it every step instead would overwrite the solver's
        own result and leave contact with nothing to act on.
        """
        if self.initial_path_world_m is None:
            offsets = np.linspace(0.0, float(self.length_m), self.num_points)[:, None]
            return np.asarray(
                np.asarray(self.origin_world_m) + offsets * np.asarray(self.track_direction_world),
                dtype=np.float32,
            )
        from i4h_arena.medical.centerline import sample_polyline

        path = np.asarray(self.initial_path_world_m, dtype=np.float32)
        distances = np.linspace(0.0, float(self.length_m), self.num_points)
        return np.asarray(sample_polyline(path, distances), dtype=np.float32)


@dataclass
class RodSettings:
    """Catheter material and control settings, independent of a solver package."""

    linear_damping: float = 0.01
    angular_damping: float = 0.01
    young_modulus: float = 1.0e9
    torsion_modulus: float | None = None
    bend_stiffness: float = 0.1
    twist_stiffness: float = 0.4
    density: float = 7800.0
    radius: float = 0.002
    num_segments: int = 24
    segment_length: float = 0.02
    tip_num_edges: int = 10
    gravity: tuple = (0.0, -9.81, 0.0)
    collision_enabled: bool = False
    track_enabled: bool = False
    lock_root: bool = True
    lock_root_rotation: bool = True
    num_substeps: int = 1
    track_stiffness: float = 1.0
    sync_from_state: bool = True
    sync_velocities: bool = True
    floor_z: float | None = None
    solver_backend: str = "block_thomas"


def rod_solver_cfg(spec: CatheterRodSpec) -> Any:
    """Resolve shared material and tip settings without constructing a solver."""
    fields: dict[str, Any] = {
        "num_segments": int(spec.num_segments),
        "segment_length": spec.segment_length_m,
        "radius": float(spec.radius_m),
        "gravity": tuple(float(value) for value in spec.gravity_world),
        "collision_enabled": False,
        "track_enabled": False,
    }
    # The rod solver uses EI/GJ and the half-angle strain's 4/L factor.
    # A dimensionless material multiplier now stays fixed under refinement.
    fields.update(spec.solver_overrides)
    # A physical span survives mesh refinement. Explicit edge counts remain a
    # diagnostic override; a length override takes precedence when both exist.
    tip_length = spec.tip_length_m
    raw_length = os.environ.get(TIP_LENGTH_ENV_VAR)
    if raw_length is not None:
        tip_length = float(raw_length) * 0.001
    if not math.isfinite(tip_length) or not 0.0 < tip_length <= min(spec.env_lengths_m()):
        raise ValueError("tip_length_m must be finite, positive, and no longer than the catheter")
    # Environments share one edge count, so the shortest segment sets it and no
    # environment's tip comes out shorter than asked.
    shortest_segment = float(spec.env_segment_lengths_m().min())
    fields.setdefault("tip_num_edges", min(spec.num_segments, max(1, math.ceil(tip_length / shortest_segment))))
    # After ``solver_overrides`` rather than before, because this one is a live
    # diagnostic for a sweep and a scene's authored value would otherwise pin it.
    tip_edges = tip_edge_count_override()
    if tip_edges is not None:
        fields["tip_num_edges"] = tip_edges
    if raw_length is not None:
        fields["tip_num_edges"] = min(spec.num_segments, max(1, math.ceil(tip_length / shortest_segment)))
    if not 0 <= fields["tip_num_edges"] <= spec.num_segments:
        raise ValueError("tip_num_edges must lie between zero and num_segments")
    stiffness = bend_stiffness_override()
    if stiffness is not None:
        fields["bend_stiffness"] = stiffness
        print(f"[catheter bend] stiffness overridden to {stiffness:g}", flush=True)
    return RodSettings(**fields)
