# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The introducer the catheter is fed through, carried on an arm flange.

A clinical endovascular robot does not hold the catheter in a gripper and push
it around the room. The wire runs through a drive unit bolted to the arm, and
rollers inside that unit feed it into the patient. The arm's job is to hold the
unit on the access site; it is not the thing that advances the wire.

That makes the arm's contribution positional rather than propulsive, and this
module composes the two motions that reach the wire: the rollers feed it along
its own path, and the flange carries the whole thing rigidly.

Two rejected alternatives are worth naming, because both are easy to reach for
and each breaks something specific.

Reading insertion off the *flange's own travel* ties how much wire can be fed to
how far the arm can reach. The rod is a fixed-length 0.4 m stick and the arm has
nowhere near 0.4 m of straight-line travel from its home pose, so most of the
rod becomes unreachable. Feeding by roller keeps all of it usable.

Feeding along a *fixed introducer axis* looks right and quietly destroys
navigation. The vessel curves away from the axis, so the proximal particle
leaves the lumen: against this twin's centerline a straight rail is 11 mm off at
50 mm of depth and 44 mm off at 300 mm, well outside the vessel, and it drags
the rod off the centerline until it folds back on itself.

Feeding along the *wire's own tangent* avoids that and closes a feedback loop
instead, since the direction it reads is the one the push itself bends. What
avoids both is to feed along arc length on the route, which is what
:class:`RouteRailedIntroducer` does and what the keyboard drive uses; that
class documents the comparison and the measurements behind it.

The ops here are deliberately plain torch rather than ``isaaclab.utils.math`` so
the geometry can be tested on CPU without bringing up Isaac Sim.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

_LOGGER = logging.getLogger(__name__)

FEED_LOG_ENV_VAR = "I4H_CATHETER_FEED"

#: One route: ``(S, 3)`` world-metre vertices, as a tensor or as nested points.
RoutePolyline = torch.Tensor | Sequence[Sequence[float]]
#: A route-fed drive's configuration: one shared route, or one per environment.
#: :func:`~i4h_arena.medical.route_progress.is_per_env_routes` tells them apart.
RouteWorldM = RoutePolyline | Sequence[RoutePolyline]


def feed_log_seconds(environ: Any = None) -> float:
    """Seconds between roller reports, from ``I4H_CATHETER_FEED``.

    Off by default, and worth having because a stalled catheter looks the same
    on screen whichever thing stalled it. The tip-distance log says the wire is
    not moving; it cannot say whether nothing was commanded, whether the
    command was clipped, or whether the rollers hit their stop. Those have
    different fixes, so the roller reports what it was asked for, what it
    spent, and where it is in its travel.
    """
    raw = (environ if environ is not None else os.environ).get(FEED_LOG_ENV_VAR, "")
    try:
        interval = float(str(raw).strip())
    except ValueError:
        return 0.0
    return interval if interval > 0.0 else 0.0


def _quat_conjugate(quat: torch.Tensor) -> torch.Tensor:
    """Conjugate of a ``(..., 4)`` w-first quaternion."""
    return torch.cat([quat[..., :1], -quat[..., 1:]], dim=-1)


def _quat_mul(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Hamilton product of two ``(..., 4)`` w-first quaternions."""
    w1, x1, y1, z1 = lhs[..., 0], lhs[..., 1], lhs[..., 2], lhs[..., 3]
    w2, x2, y2, z2 = rhs[..., 0], rhs[..., 1], rhs[..., 2], rhs[..., 3]
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def twist_about_axis(
    quat_prev: torch.Tensor,
    quat_now: torch.Tensor,
    axis: torch.Tensor,
) -> torch.Tensor:
    """Signed rotation about ``axis`` carrying ``quat_prev`` to ``quat_now``.

    This is the twist half of a swing-twist split. The relative rotation is
    forced to the near hemisphere first, which is what bounds the result to
    ``[-pi, pi]``: a quaternion and its negation are the same rotation, and
    without that step the same physical motion would report either ``theta`` or
    ``theta - 2*pi`` depending on which representative the arm happened to
    produce, putting a spurious full turn into the catheter.

    Args:
        quat_prev: ``(N, 4)`` w-first quaternions from the previous step.
        quat_now: ``(N, 4)`` w-first quaternions from this step.
        axis: ``(3,)`` or ``(N, 3)`` unit axis in the same frame as the
            quaternions.

    Returns:
        ``(N,)`` signed angle in radians.
    """
    relative = _quat_mul(quat_now, _quat_conjugate(quat_prev))
    relative = torch.where(relative[..., :1] < 0.0, -relative, relative)
    axis = axis.expand_as(relative[..., 1:])
    along = torch.sum(relative[..., 1:] * axis, dim=-1)
    return 2.0 * torch.atan2(along, relative[..., 0])


def quat_about_axis(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """``(N, 4)`` w-first quaternions rotating ``angle`` about ``axis``."""
    half = 0.5 * angle
    return torch.cat(
        [torch.cos(half).unsqueeze(-1), axis.expand(angle.shape[0], 3) * torch.sin(half).unsqueeze(-1)], dim=-1
    )


def frame_along(tangent: torch.Tensor) -> torch.Tensor:
    """``(N, 4)`` w-first frames carrying local +Z along ``tangent``.

    The rod's own convention, so a frame built here is the one the solver would
    have seeded at a node pointing this way. Nodes store local +Z along the
    tangent because the stretch constraint reaches for its neighbours along
    half-length local-Z offsets; see
    :func:`~i4h_arena.medical.catheter_initialization.rod_frames_along_polyline`,
    whose root frame is this same minimal rotation from +Z.

    Minimal rotation means the roll about the tangent is not chosen here. A
    caller that cares about roll composes its own twist on top, which is what
    axial rotation of the catheter is.
    """
    unit = tangent / torch.linalg.norm(tangent, dim=-1, keepdim=True).clamp_min(1e-12)
    # Half-angle form of the minimal rotation from +Z: the axis is +Z x t and
    # the scalar part is 1 + z.t, normalized.
    quat = torch.stack(
        [1.0 + unit[..., 2], -unit[..., 1], unit[..., 0], torch.zeros_like(unit[..., 0])],
        dim=-1,
    )
    norm = torch.linalg.norm(quat, dim=-1, keepdim=True)
    # A tangent at the -Z antipode leaves that axis undefined, the scalar part
    # vanishing with it. Any perpendicular axis is then a correct half-turn, and
    # +X is one; picking it keeps the frame finite instead of dividing by zero.
    reversed_ = torch.zeros_like(quat)
    reversed_[..., 1] = 1.0
    return torch.where(norm > 1e-6, quat / norm.clamp_min(1e-12), reversed_)


def quat_to_xyzw(quat: torch.Tensor) -> torch.Tensor:
    """Reorder ``(N, 4)`` w-first quaternions into the rod solver's xyzw."""
    return torch.cat([quat[..., 1:], quat[..., :1]], dim=-1)


def quat_to_w_first(quat: torch.Tensor) -> torch.Tensor:
    """Reorder ``(N, 4)`` xyzw quaternions from the rod solver into w-first."""
    return torch.cat([quat[..., 3:], quat[..., :3]], dim=-1)


@dataclass
class IntroducerDriveSpec:
    """Limits on what the drive unit's rollers will do.

    Attributes:
        max_insertion_velocity_mps: Clamp matching the catheter action term, so
            a fast command cannot ask for an insertion the rod cannot take.
        max_rotation_rate_radps: Same clamp for axial rotation.
        travel_limit_m: How far the wire may be fed from the access site. The
            rod is a fixed-length stick whose root is what moves, so feeding
            past its own length would drag the whole rod through the patient.
    """

    max_insertion_velocity_mps: float = 0.05
    max_rotation_rate_radps: float = 3.14159
    travel_limit_m: float = 0.36

    def __post_init__(self) -> None:
        if self.max_insertion_velocity_mps <= 0.0:
            raise ValueError("max_insertion_velocity_mps must be positive")
        if self.max_rotation_rate_radps <= 0.0:
            raise ValueError("max_rotation_rate_radps must be positive")
        if self.travel_limit_m <= 0.0:
            raise ValueError("travel_limit_m must be positive")


class LumenClamp:
    """Holds a prescribed point inside the vessel it is supposed to be inside.

    Every other particle in the rod is kept in the lumen by contact with the
    vessel wall. The proximal particle is not: it is prescribed, its inverse
    mass is zero, and so the wall constraint has nothing to push on. Nothing
    then corrects the drift it accumulates from being stepped along a chord of a
    curved path, and it was ending up 10-13 mm off the centerline against a
    median lumen radius of 8.2 mm -- outside the vessel it is meant to be
    threading.

    This restores the one constraint the prescribed point was exempt from, and
    only that one. Inside the lumen it does nothing at all, so the wire remains
    free to sit off-centre, lie against a wall, or take a bend the way contact
    left it; it acts only where the point would otherwise leave the vessel.
    Snapping the point to the centerline instead would be far stronger than the
    wall, and would rail the wire down the middle of a vessel it is supposed to
    be navigating.
    """

    def __init__(
        self,
        path_world_m: torch.Tensor,
        radii_m: torch.Tensor,
        margin_m: float,
        device: str | torch.device = "cpu",
    ):
        """
        Args:
            path_world_m: ``(S, 3)`` centerline vertices in world metres, or a
                sequence of one such centerline per environment.
            radii_m: ``(S,)`` lumen radius at each vertex, or one such vector
                per environment, matching ``path_world_m``.
            margin_m: Kept clear of the wall, normally the catheter's own radius
                so the wire's surface rather than its axis is what touches.
            device: Where the clamp does its arithmetic.
        """
        self._device = torch.device(device)
        if margin_m < 0.0:
            raise ValueError(f"margin_m must be non-negative, got {margin_m}")
        if isinstance(path_world_m, torch.Tensor):
            path, radii = self._validated(path_world_m, radii_m)
        else:
            path, radii = self._stacked(path_world_m, radii_m)

        self._start = path[..., :-1, :]
        self._edge = path[..., 1:, :] - path[..., :-1, :]
        self._length_sq = (self._edge * self._edge).sum(-1).clamp_min(1e-12)
        # Radius is taken as the smaller of a segment's two ends. Interpolating
        # would be tighter, but erring narrow keeps the clamp from licensing a
        # point just outside a vessel that is tapering.
        self._radius = torch.minimum(radii[..., :-1], radii[..., 1:])
        self._margin = float(margin_m)

    def _validated(self, path_world_m: Any, radii_m: Any) -> tuple[torch.Tensor, torch.Tensor]:
        path = torch.as_tensor(path_world_m).to(self._device, torch.float32)
        radii = torch.as_tensor(radii_m).to(self._device, torch.float32).reshape(-1)
        if path.ndim != 2 or path.shape[0] < 2 or path.shape[1] != 3:
            raise ValueError(f"path must have shape (S, 3) with S >= 2, got {tuple(path.shape)}")
        if radii.shape[0] != path.shape[0]:
            raise ValueError(f"expected one radius per path vertex, got {radii.shape[0]} for {path.shape[0]}")
        return path, radii

    def _stacked(self, paths: Sequence[Any], radii: Sequence[Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """One row per environment, each padded with its own far end.

        A repeated vertex is a zero-length segment whose closest point is that
        vertex, which the real last segment already offers, so padding changes
        no projection.
        """
        if len(paths) != len(radii) or not paths:
            raise ValueError(f"expected one radius vector per path, got {len(radii)} for {len(paths)}")
        rows = [self._validated(path, radius) for path, radius in zip(paths, radii)]
        longest = max(path.shape[0] for path, _ in rows)
        padded_paths = [torch.cat((path, path[-1:].expand(longest - path.shape[0], 3))) for path, _ in rows]
        padded_radii = [torch.cat((radius, radius[-1:].expand(longest - radius.shape[0]))) for _, radius in rows]
        return torch.stack(padded_paths), torch.stack(padded_radii)

    def project(self, points_world_m: torch.Tensor) -> torch.Tensor:
        """Pull points back inside the lumen, leaving interior points untouched.

        Args:
            points_world_m: ``(N, 3)`` positions in world metres. With one
                centerline per environment, row ``e`` is held to vessel ``e``.

        Returns:
            ``(N, 3)`` positions, each within its local lumen radius of the
            centerline.
        """
        query = points_world_m.to(self._device, torch.float32)
        per_env = self._start.ndim == 3
        if per_env and query.shape[0] != self._start.shape[0]:
            raise ValueError(f"expected one point per vessel ({self._start.shape[0]}), got {query.shape[0]}")
        start = self._start if per_env else self._start.unsqueeze(0)
        edge = self._edge if per_env else self._edge.unsqueeze(0)
        length_sq = self._length_sq if per_env else self._length_sq.unsqueeze(0)
        radius = self._radius if per_env else self._radius.unsqueeze(0)

        # Closest point on every segment at once. The centerline is short
        # enough (order 100 segments) that scanning all of them beats keeping an
        # acceleration structure in step with it.
        offset = query.unsqueeze(1) - start
        alpha = ((offset * edge).sum(-1) / length_sq).clamp(0.0, 1.0)
        foot = start + alpha.unsqueeze(-1) * edge
        distance = torch.linalg.norm(query.unsqueeze(1) - foot, dim=-1)

        nearest = torch.argmin(distance, dim=1)
        rows = torch.arange(query.shape[0], device=self._device)
        closest = foot[rows, nearest]
        radial = distance[rows, nearest]
        allowed = (radius[rows if per_env else 0, nearest] - self._margin).clamp_min(1e-4)

        # Scaling the existing radial offset keeps the point on the same side of
        # the centerline it was already on, so a wire lying against one wall is
        # held against that wall rather than flicked across the lumen.
        scale = (allowed / radial.clamp_min(1e-9)).clamp(max=1.0)
        return closest + (query - closest) * scale.unsqueeze(-1)


class FlangeMountedIntroducer:
    """Feeds the wire along its own path while the flange carries the whole thing.

    Two motions are composed onto the rod's proximal end each step, and they
    answer different questions.

    Feed follows the wire's *current tangent*, not a fixed axis. This is the one
    that matters for whether the catheter navigates: the vessel curves, so a
    root pushed along the introducer's straight axis leaves the lumen almost
    immediately. Measured against this twin's centerline, a straight rail is
    already 11 mm off at 50 mm of depth and 44 mm off at 300 mm -- several vessel
    radii out -- and it drags the rod off the centerline until it folds back on
    itself. Following the tangent instead keeps the root on the path the wire has
    already taken, which is the path the vessel allowed.

    Transport is the flange's motion since the last step, applied rigidly. This
    is what keeps the arm in the loop: the drive unit holds the wire, so an arm
    that drifts, sags or is pushed off the site takes the wire with it. It is a
    delta rather than an absolute offset on purpose -- the wire slides *through*
    the drive unit, so the material sitting at the introducer changes as the
    rollers turn and the root legitimately travels away from the flange.
    """

    def __init__(self, spec: IntroducerDriveSpec, num_envs: int, device: str | torch.device = "cpu"):
        self._spec = spec
        self._device = torch.device(device)
        self._depth_m = torch.zeros((num_envs,), dtype=torch.float32, device=self._device)
        self._prev_flange_pos = torch.zeros((num_envs, 3), dtype=torch.float32, device=self._device)
        self._primed = torch.zeros((num_envs,), dtype=torch.bool, device=self._device)
        self._feed_logged_at = 0.0

    @property
    def spec(self) -> IntroducerDriveSpec:
        return self._spec

    @property
    def depth_m(self) -> torch.Tensor:
        """Wire fed past the access site, metres."""
        return self._depth_m

    def transport(self, flange_pos_world: torch.Tensor) -> torch.Tensor:
        """Rigid displacement the flange has imposed since the last step.

        Reports zero for an environment with no remembered pose rather than
        differencing against a placeholder, which keeps a reset from throwing
        the wire the length of the arm's jump home.

        Args:
            flange_pos_world: ``(N, 3)`` flange origin in world metres.

        Returns:
            ``(N, 3)`` displacement in world metres.
        """
        delta = flange_pos_world - self._prev_flange_pos
        delta = torch.where(self._primed.unsqueeze(-1), delta, torch.zeros_like(delta))

        self._prev_flange_pos.copy_(flange_pos_world)
        self._primed.fill_(True)
        return delta

    def advance(
        self,
        insertion_velocity: torch.Tensor,
        rotation_rate: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the rollers for one step.

        Args:
            insertion_velocity: ``(N,)`` commanded feed, metres per second.
            rotation_rate: ``(N,)`` commanded axial rotation, radians per second.
            dt: Control-step duration in seconds.

        Returns:
            The ``(insertion_velocity, rotation_rate)`` actually spent, with
            feed zeroed where the travel limit blocked it so the recorded
            command matches the wire's motion.
        """
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        spec = self._spec

        feed = torch.clamp(insertion_velocity, -spec.max_insertion_velocity_mps, spec.max_insertion_velocity_mps)
        spin = torch.clamp(rotation_rate, -spec.max_rotation_rate_radps, spec.max_rotation_rate_radps)

        # Clamping the depth and reporting the difference keeps the recorded
        # insertion honest at the stops: a command the rollers could not spend
        # is not insertion that happened.
        requested = self._depth_m + feed * float(dt)
        allowed = torch.clamp(requested, 0.0, spec.travel_limit_m)
        spent = (allowed - self._depth_m) / float(dt)

        self._depth_m.copy_(allowed)
        self._log_feed(insertion_velocity, feed, spent)
        return spent, spin

    def _log_feed(
        self,
        commanded: torch.Tensor,
        clamped: torch.Tensor,
        spent: torch.Tensor,
    ) -> None:
        """Report what the rollers were asked for against what they delivered.

        Three numbers, because they fail differently. ``commanded`` at zero
        means nothing asked the wire to move, which is an input question rather
        than a physics one. ``commanded`` above ``clamped`` means the velocity
        ceiling took the difference. ``clamped`` above ``spent`` means the
        travel stop did. Depth against the limit says how much wire is left.
        """
        interval = feed_log_seconds()
        if interval <= 0.0:
            return
        now = time.monotonic()
        if now - self._feed_logged_at < interval:
            return
        self._feed_logged_at = now
        _LOGGER.info(
            "catheter feed: t=%.2f s  commanded=%.2f mm/s  clamped=%.2f mm/s  " "spent=%.2f mm/s  depth=%.1f/%.0f mm",
            now,
            1000.0 * float(commanded[0]),
            1000.0 * float(clamped[0]),
            1000.0 * float(spent[0]),
            1000.0 * float(self._depth_m[0]),
            1000.0 * self._spec.travel_limit_m,
        )

    def root_target(
        self,
        root_pos_world: torch.Tensor,
        root_quat_world: torch.Tensor,
        tangent_world: torch.Tensor,
        transport_world: torch.Tensor,
        insertion_velocity: torch.Tensor,
        rotation_rate: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Where the wire's proximal end should be after this step.

        Args:
            root_pos_world: ``(N, 3)`` the rod's proximal particle right now.
            root_quat_world: ``(N, 4)`` its orientation, w-first.
            tangent_world: ``(N, 3)`` direction from the proximal particle to
                its neighbour. Normalized here; a degenerate first segment falls
                back to leaving the feed direction alone.
            transport_world: ``(N, 3)`` rigid displacement from :meth:`transport`.
            insertion_velocity: ``(N,)`` feed actually spent, from :meth:`advance`.
            rotation_rate: ``(N,)`` axial rotation actually spent.
            dt: Control-step duration in seconds.

        Returns:
            ``(position, quaternion)`` for the rod's root, world frame and
            w-first.
        """
        norm = torch.linalg.norm(tangent_world, dim=-1, keepdim=True)
        unit = torch.where(norm > 1e-9, tangent_world / norm.clamp_min(1e-12), torch.zeros_like(tangent_world))

        position = root_pos_world + transport_world + unit * (insertion_velocity * float(dt)).unsqueeze(-1)
        spin = quat_about_axis(unit, rotation_rate * float(dt))
        return position, _quat_mul(spin, root_quat_world)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Retract the wire and forget the flange pose.

        Dropping the remembered pose is what stops the arm's jump home from
        being transported into the wire on the next step.
        """
        if env_ids is None:
            self._depth_m.zero_()
            self._primed.zero_()
            return
        self._depth_m[env_ids] = 0.0
        self._primed[env_ids] = False


def _pad_rows(values: torch.Tensor, count: int, fill: torch.Tensor) -> torch.Tensor:
    """``values`` extended to ``count`` rows by repeating ``fill``."""
    missing = count - int(values.shape[0])
    if missing <= 0:
        return values
    return torch.cat((values, fill.expand(missing, *values.shape[1:])))


@dataclass(frozen=True)
class _FeedGraph:
    """One captured :meth:`RouteRailedIntroducer.feed` and the buffers it reads and writes."""

    graph: torch.cuda.CUDAGraph
    commands: torch.Tensor
    position: torch.Tensor
    quat: torch.Tensor
    spent: torch.Tensor


class RouteRailedIntroducer:
    """Feeds the wire by prescribing where its proximal end sits on the route.

    The proximal particle is prescribed: its inverse mass is zero, so no
    constraint in the solve moves it and whatever the drive says is where it
    goes. The only question is what the drive says, and there are three answers.

    A *fixed introducer axis* leaves the lumen as soon as the vessel curves --
    11 mm off at 50 mm of depth on this twin, 44 mm at 300 mm.

    The *wire's own tangent* fixes that and introduces a worse failure, because
    it is a feedback loop. The push direction is read from the root's first
    segment, so a root that starts to fold is fed further into the fold, which
    deepens it, which turns the direction further. Measured on ``s0011``, node
    1's bend radius fell from 61 mm at reset to 15 mm over 400 steps of
    pushing, four particles ended up through the vessel wall, and the shaft
    buckled instead of advancing the tip. Widening the baseline the direction
    is measured over and railing the traversed shaft onto the path both damped
    it and neither stopped it, because both leave the root itself free to go
    wherever the accumulated direction points.

    This class takes the third answer: the root's *arc length along the route*
    is the state, and its pose is looked up from that. Nothing accumulates, so
    there is no loop to close -- an inextensible shaft advancing a millimetre
    at the tip advances a millimetre at the root, which makes arc length the
    honest integral of the feed, and the root is on the route by construction
    at every value of it.

    That is also what the hardware does. The wire at the access site runs
    through an introducer sheath and then along vessel it has already
    traversed, so its proximal end has no lateral freedom to fold with; the
    freedom the operator has is all distal. Prescribing the root on the route
    reproduces that constraint rather than modelling the sheath.

    What stays free is everything the episode is about. Only node 0 is
    prescribed, and only along a route the wire has already been fed through:
    the shaft's shape, its contact with the wall, the steerable tip and every
    millimetre ahead of the tip are left to the solve and the operator.
    """

    def __init__(
        self,
        path_world_m: torch.Tensor | Sequence[torch.Tensor],
        num_envs: int,
        device: str | torch.device = "cpu",
        max_angular_speed: float = 2 * math.pi,
        travel_limit_m: float | None = None,
    ):
        """
        Args:
            path_world_m: ``(S, 3)`` route vertices in world metres, the same
                polyline the rod is seeded along. Arc zero is its first vertex,
                which is where the root starts. A sequence of ``num_envs`` such
                routes gives each environment its own, and their vertex counts
                may differ.
            num_envs: Environments fed in parallel.
            device: Where the lookup runs. Kept on the simulation device so
                feeding the wire does not synchronize on the host each step.
            max_angular_speed: Maximum shortest-path orientation change per
                second, including both route turns and commanded axial twist.
            travel_limit_m: Optional roller stop, intersected with route length.
        """
        if not math.isfinite(max_angular_speed) or max_angular_speed <= 0:
            raise ValueError("max_angular_speed must be finite and positive")
        if travel_limit_m is not None and (not math.isfinite(travel_limit_m) or travel_limit_m <= 0):
            raise ValueError("travel_limit_m must be finite and positive")
        self._travel_limit_m = float("inf") if travel_limit_m is None else float(travel_limit_m)
        self.max_angular_speed = float(max_angular_speed)
        self._device = torch.device(device)
        per_env = not isinstance(path_world_m, torch.Tensor)
        routes = [self._route(path) for path in path_world_m] if per_env else [self._route(path_world_m)]
        if per_env and len(routes) != int(num_envs):
            raise ValueError(f"{len(routes)} routes for {int(num_envs)} environments")

        # One row per route. Shorter routes are padded past their end with
        # segments whose start arc is infinite, so the lookup never lands in one.
        segments = max(int(route[0].shape[0]) for route in routes)
        self._start = torch.stack([_pad_rows(start, segments, start[-1]) for start, _, _, _ in routes])
        self._direction = torch.stack([_pad_rows(direction, segments, direction[-1]) for _, direction, _, _ in routes])
        self._arc_at_start = torch.stack(
            [_pad_rows(arc, segments, arc.new_tensor(math.inf)) for _, _, arc, _ in routes]
        )
        self._segment_counts = torch.as_tensor(
            [int(route[0].shape[0]) for route in routes], dtype=torch.long, device=self._device
        )
        self._route_lengths_m = torch.as_tensor(
            [length for *_, length in routes], dtype=torch.float32, device=self._device
        )
        self._route_length_m = routes[0][3]
        # The route row each environment reads: its own, or the one shared row.
        self._row = (
            torch.arange(int(num_envs), device=self._device)
            if per_env
            else torch.zeros(int(num_envs), dtype=torch.long, device=self._device)
        )

        self._arc_m = torch.zeros((num_envs,), dtype=torch.float32, device=self._device)
        self._twist_rad = torch.zeros((num_envs,), dtype=torch.float32, device=self._device)
        # Segment frames use successive minimal swings, seeded along the first
        # tangent. An authored per-world roll is latched before the first feed.
        from .catheter_initialization import _multiply, _rotation_between

        frame_rows = []
        for route in routes:
            directions = route[1].detach().cpu().numpy().astype(np.float64)
            first = _rotation_between(np.array([0.0, 0.0, 1.0]), directions[0])
            frames = [first]
            for previous, direction in zip(directions[:-1], directions[1:]):
                if np.linalg.norm(previous + direction) < 1e-7:
                    raise ValueError("route cannot contain exact tangent reversals")
                frame = _multiply(_rotation_between(previous, direction), frames[-1])
                frame /= np.linalg.norm(frame)
                frames.append(-frame if frame @ frames[-1] < 0 else frame)
            values = torch.as_tensor(np.asarray(frames)[:, [3, 0, 1, 2]], dtype=torch.float32, device=self._device)
            frame_rows.append(_pad_rows(values, segments, values[-1]))
        self._frames = torch.stack(frame_rows)
        self._seed = torch.zeros((num_envs, 4), device=self._device)
        self._seed[:, 0] = 1
        self._seeded = torch.zeros(num_envs, dtype=torch.bool, device=self._device)
        # Host-side, so the steady-state feed can skip seeding without reading
        # ``_seeded`` back from the device. Conservative: True may be stale.
        self._seed_pending = True
        self._orientation = self._frames[self._row, 0].clone()
        self._feed_logged_at = 0.0
        # Keyed on everything :meth:`advance` reads from the host, since a graph bakes those in.
        self._feed_graphs: dict[tuple[float, float, float], _FeedGraph | None] = {}

    def _route(self, path_world_m: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """``(segment starts, unit directions, start arcs, total length)`` of one route."""
        path = torch.as_tensor(path_world_m, dtype=torch.float32).to(self._device)
        if path.ndim != 2 or path.shape[0] < 2 or path.shape[1] != 3:
            raise ValueError(f"route must have shape (S, 3) with S >= 2, got {tuple(path.shape)}")
        if not torch.isfinite(path).all():
            raise ValueError("route contains non-finite vertices")
        span = path[1:] - path[:-1]
        length = torch.linalg.norm(span, dim=-1)
        if bool((length <= 0.0).any()):
            raise ValueError("consecutive route vertices must be distinct")
        # Arc at each segment's start, so a lookup interpolates from there.
        arc_at_start = torch.cat([torch.zeros(1, device=self._device), torch.cumsum(length, dim=0)[:-1]])
        return path[:-1], span / length.unsqueeze(-1), arc_at_start, float(length.sum())

    @property
    def route_length_m(self) -> float:
        """Arc length of the whole route, metres; environment 0's with one route per environment."""
        return self._route_length_m

    @property
    def route_lengths_m(self) -> torch.Tensor:
        """``(N,)`` arc length of each environment's route, metres."""
        return self._route_lengths_m[self._row]

    @property
    def depth_m(self) -> torch.Tensor:
        """Route arc the root has advanced along, metres."""
        return self._arc_m

    @property
    def twist_rad(self) -> torch.Tensor:
        """Accumulated axial rotation of the root, radians."""
        return self._twist_rad

    def advance(
        self,
        insertion_velocity: torch.Tensor,
        rotation_rate: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the rollers for one step.

        Args:
            insertion_velocity: ``(N,)`` commanded feed, metres per second.
            rotation_rate: ``(N,)`` commanded axial rotation, radians per second.
            dt: Control-step duration in seconds.

        Returns:
            The ``(insertion_velocity, rotation_rate)`` actually spent. Feed is
            reduced where the route ran out, and rotation where the
            ``max_angular_speed`` slew held the root back, so the recorded
            command matches the wire's motion rather than the keypress.
        """
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")

        # The end of the route is the stop, and it is the honest one: past it
        # there is no vessel for the root to be on, so there is no pose to
        # prescribe. Useful travel runs out earlier anyway, when the tip
        # reaches the far end and the shaft's own length is what's left.
        requested = self._arc_m + insertion_velocity * float(dt)
        allowed = torch.minimum(torch.clamp(requested, min=0.0), self.route_lengths_m.clamp(max=self._travel_limit_m))
        spent = (allowed - self._arc_m) / float(dt)
        self._arc_m.copy_(allowed)
        self._twist_rad.add_(rotation_rate * float(dt))

        _, requested_orientation = self._sample()
        relative = torch.nn.functional.normalize(
            _quat_mul(requested_orientation, _quat_conjugate(self._orientation)),
            dim=-1,
        )
        relative = torch.where(relative[:, :1] < 0, -relative, relative)
        axis = relative[:, 1:]
        sine = torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
        angle = 2 * torch.atan2(sine, relative[:, :1].abs())
        limit = self.max_angular_speed * float(dt)
        half = angle.clamp(max=limit) / 2
        turn = torch.cat((torch.cos(half), axis * (torch.sin(half) / sine.clamp_min(1e-8))), dim=-1)
        orientation = _quat_mul(turn, self._orientation)
        orientation = torch.where(sine > 1e-8, orientation, requested_orientation)
        orientation = torch.nn.functional.normalize(orientation, dim=-1)
        # Applied axial turn in the previous material frame; route swing is
        # excluded even when insertion and twist share the angular-speed cap.
        local_turn = _quat_mul(_quat_conjugate(self._orientation), orientation)
        local_turn = torch.where(local_turn[:, :1] < 0, -local_turn, local_turn)
        spin = 2 * torch.atan2(local_turn[:, 3], local_turn[:, 0]) / float(dt)
        self._orientation.copy_(orientation)

        # Where the slew held the root back, keep only the twist it achieved:
        # the axial part of what is still missing, measured about the target's
        # own tangent (local Z), is dropped rather than carried into later
        # steps, so the twist and the reported rate both describe the wire.
        # Unclamped steps keep the commanded twist exactly.
        lag = _quat_mul(_quat_conjugate(requested_orientation), orientation)
        lag = torch.where(lag[:, :1] < 0, -lag, lag)
        lag_twist = 2 * torch.atan2(lag[:, 3], lag[:, 0])
        correction = torch.where(angle.squeeze(-1) > limit, lag_twist, torch.zeros_like(lag_twist))
        self._twist_rad.add_(correction)
        self._log_feed(insertion_velocity, spent)
        return spent, spin

    def root_target(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Where the wire's proximal end should be, from the arc it has reached.

        Position follows integrated feed on the fixed route. Orientation is
        the bounded history advanced by :meth:`advance`, with authored roll
        latched by :meth:`seed_orientation`. Reading this pose twice does not
        advance either history or inherit positional drift from the rod.

        Returns:
            ``(position, quaternion)`` for the rod's root, world frame and
            w-first, matching what
            :meth:`~i4h_arena.medical.numerical_catheter.NumericalCatheterAsset.place_proximal`
            consumes.
        """
        return self._sample()[0], self._orientation

    def feed(
        self,
        insertion_velocity: torch.Tensor,
        rotation_rate: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """:meth:`advance` and then :meth:`root_target`, which is what a drive does every physics substep.

        Run eagerly these are about a hundred kernels of a few elements each,
        launched once per substep, and launching them costs far more host time
        than they take on the device. On CUDA the second call with a given
        ``dt`` captures them as one CUDA graph and later calls replay it. The
        first call stays eager so lazily loaded kernels are resident before
        capture.

        Returns:
            ``(position, quaternion, spent)``: the root target and the ``(N, 2)``
            insertion and rotation rates :meth:`advance` reports. A replayed
            call returns the graph's own buffers, which the next call overwrites.
        """
        graph = self._feed_graph(float(dt))
        if graph is None:
            spent, spin = self.advance(insertion_velocity, rotation_rate, dt)
            position, quat = self.root_target()
            return position, quat, torch.stack((spent, spin), dim=-1)
        torch.stack((insertion_velocity, rotation_rate), dim=-1, out=graph.commands)
        graph.graph.replay()
        return graph.position, graph.quat, graph.spent

    def _feed_graph(self, dt: float) -> _FeedGraph | None:
        # The feed log reads the device on the host, which a graph cannot hold.
        if self._device.type != "cuda" or feed_log_seconds() > 0.0 or torch.cuda.is_current_stream_capturing():
            return None
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        key = (dt, self.max_angular_speed, self._travel_limit_m)
        if key not in self._feed_graphs:
            self._feed_graphs[key] = None
            return None
        if self._feed_graphs[key] is None:
            self._feed_graphs[key] = self._capture_feed(dt)
        return self._feed_graphs[key]

    def _capture_feed(self, dt: float) -> _FeedGraph:
        commands = torch.zeros((self._arc_m.shape[0], 2), dtype=torch.float32, device=self._device)
        graph = torch.cuda.CUDAGraph()
        # Capture records the kernels without running them, so the rail's state is untouched.
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            spent, spin = self.advance(commands[:, 0], commands[:, 1], dt)
            position, quat = self.root_target()
            spent = torch.stack((spent, spin), dim=-1)
        return _FeedGraph(graph, commands, position, quat, spent)

    def needs_seed(self) -> bool:
        """Whether a world may still be waiting for :meth:`seed_orientation`.

        A host flag, so asking costs no device read: set by :meth:`reset` and
        :meth:`request_seed`, cleared once :meth:`seed_orientation` has run.
        """
        return self._seed_pending

    def request_seed(self) -> None:
        """Re-check the authored-roll latches on the next feed.

        For code that writes ``_seeded`` rows from a snapshot outside
        :meth:`reset`; :meth:`seed_orientation` leaves latched rows untouched.
        """
        self._seed_pending = True

    def seed_orientation(self, authored: torch.Tensor) -> None:
        """Latch authored w-first root roll once per episode, independently per world."""
        base = self._frames[self._row, 0]
        inverse = base * base.new_tensor([1, -1, -1, -1])
        correction = _quat_mul(inverse, authored)
        self._seed.copy_(torch.where(self._seeded[:, None], self._seed, correction))
        self._orientation.copy_(torch.where(self._seeded[:, None], self._orientation, authored))
        self._seeded.fill_(True)
        self._seed_pending = False

    def _sample(self) -> tuple[torch.Tensor, torch.Tensor]:
        # ``searchsorted`` on the segment starts gives the segment containing
        # each arc; an arc landing exactly on the far end belongs to the last.
        row = self._row
        index = torch.searchsorted(self._arc_at_start[row], self._arc_m.unsqueeze(-1).contiguous(), right=True)
        index = torch.minimum((index.squeeze(-1) - 1).clamp_min(0), self._segment_counts[row] - 1)
        direction = self._direction[row, index]
        position = self._start[row, index] + direction * (self._arc_m - self._arc_at_start[row, index]).unsqueeze(-1)
        # Axial rotation is composed on here rather than sent as a rate command,
        # because the solver latches one proximal command per step and a pose
        # would overwrite the rate. See
        # :meth:`catheter_vasculature_solver.xpbd_rod_solver.CathRodSolver.set_root_pose_gpu`.
        # The target frame's local Z is the route tangent. Right multiplication
        # keeps explicit axial twist separate from the route's minimal swing.
        # Filled on the device: a host-built axis is a copy, which a captured feed cannot hold.
        local_z = torch.zeros_like(direction)
        local_z[..., 2] = 1.0
        spin = quat_about_axis(local_z, self._twist_rad)
        return position, _quat_mul(_quat_mul(self._frames[row, index], self._seed), spin)

    def _log_feed(self, commanded: torch.Tensor, spent: torch.Tensor) -> None:
        """Report what the rollers were asked for against what the route allowed."""
        interval = feed_log_seconds()
        if interval <= 0.0:
            return
        now = time.monotonic()
        if now - self._feed_logged_at < interval:
            return
        self._feed_logged_at = now
        _LOGGER.info(
            "catheter feed: t=%.2f s  commanded=%.2f mm/s  spent=%.2f mm/s  route=%.1f/%.0f mm",
            now,
            1000.0 * float(commanded[0]),
            1000.0 * float(spent[0]),
            1000.0 * float(self._arc_m[0]),
            1000.0 * self._route_length_m,
        )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Return the root to the start of the route, untwisted."""
        selected = slice(None) if env_ids is None else env_ids
        self._arc_m[selected] = 0
        self._twist_rad[selected] = 0
        self._seeded[selected] = False
        self._seed_pending = True
        self._seed[selected] = self._seed.new_tensor([1, 0, 0, 0])
        self._orientation[selected] = self._frames[self._row[selected], 0]


def blend_quat(start: torch.Tensor, end: torch.Tensor, weight: torch.Tensor | float) -> torch.Tensor:
    """Normalized linear blend between two w-first quaternions.

    The two poses are close together at every step of an approach, where a
    normalized blend and a true slerp are indistinguishable. Flipping the far
    end onto the near hemisphere first is the part that matters: without it the
    blend takes the long way round and the wrist spins a full turn.
    """
    end = torch.where((start * end).sum(dim=-1, keepdim=True) < 0.0, -end, end)
    return torch.nn.functional.normalize(torch.lerp(start, end, weight), dim=-1)


class HolderApproach:
    """Walks each environment's grip from its spawn pose onto the introducer.

    Every environment keeps its own clock, because Isaac Lab resets environments
    one at a time as their episodes end. An arm walking back from home must not
    drag the arms already parked on their access sites into the approach with it.

    The blend runs from a start pose fixed when the target is latched. Blending
    from the previous command instead compounds the weights, which delivers the
    arm in a fraction of the duration and with a jerk in the first steps -- the
    full IK error the duration exists to spread out.

    Which environments are moving is decided on the host. Everything the
    decision depends on -- the step length and which environments reset -- is known there
    already, so the decision never waits on the GPU, and :attr:`parked` is a host
    mask the solver takes without a copy back.
    """

    def __init__(self, duration_s: float, num_envs: int, device: str | torch.device = "cpu"):
        if duration_s <= 0.0:
            raise ValueError(f"approach duration must be positive, got {duration_s}")
        self._duration_s = float(duration_s)
        self._device = torch.device(device)
        self._latched = np.zeros(num_envs, dtype=bool)
        self._elapsed_s = np.zeros(num_envs, dtype=np.float64)

        identity = torch.zeros((num_envs, 4), device=self._device)
        identity[:, 0] = 1.0
        self._start_pos = torch.zeros((num_envs, 3), device=self._device)
        self._start_quat = identity.clone()
        self._target_pos = torch.zeros_like(self._start_pos)
        self._target_quat = identity.clone()
        self._command_pos = torch.zeros_like(self._start_pos)
        self._command_quat = identity

    @property
    def command_pos(self) -> torch.Tensor:
        """The flange position the servo is given this step, per environment."""
        return self._command_pos

    @property
    def command_quat(self) -> torch.Tensor:
        """The flange orientation the servo is given this step, w-first."""
        return self._command_quat

    @property
    def pending(self) -> np.ndarray:
        """Environments with no target yet, so the introducer has to be resolved for them."""
        return ~self._latched

    @property
    def parked(self) -> np.ndarray:
        """Environments whose grip has finished travelling onto the introducer."""
        return self._latched & (self._elapsed_s >= self._duration_s)

    def hold(self, pos: torch.Tensor, quat: torch.Tensor) -> None:
        """Command ``pos``/``quat`` to every environment that has no target yet."""
        pending = self.pending
        if not pending.any():
            return
        select = self._on_device(pending)
        self._command_pos.copy_(torch.where(select, pos, self._command_pos))
        self._command_quat.copy_(torch.where(select, quat, self._command_quat))

    def latch(
        self,
        start_pos: torch.Tensor,
        start_quat: torch.Tensor,
        target_pos: torch.Tensor,
        target_quat: torch.Tensor,
    ) -> None:
        """Fix both ends of the approach for every environment that has no target yet.

        Environments already latched keep the approach they are part-way
        through, whatever is passed for them.
        """
        pending = self.pending
        if not pending.any():
            return
        select = self._on_device(pending)
        for buffer, value in (
            (self._start_pos, start_pos),
            (self._start_quat, start_quat),
            (self._target_pos, target_pos),
            (self._target_quat, target_quat),
            (self._command_pos, start_pos),
            (self._command_quat, start_quat),
        ):
            buffer.copy_(torch.where(select, value, buffer))
        self._elapsed_s[pending] = 0.0
        self._latched[pending] = True

    def advance(self, dt: float) -> None:
        """Move every latched, unparked environment one step along its approach."""
        moving = self._latched & (self._elapsed_s < self._duration_s)
        if not moving.any():
            return
        elapsed = self._elapsed_s[moving] + dt
        # Summed steps fall short by rounding -- ten 0.1 s steps make
        # 0.9999999999999999 s -- which would hold the wire detached a step
        # longer than the duration.
        self._elapsed_s[moving] = np.where(self._duration_s - elapsed < 1e-9, self._duration_s, elapsed)
        # Smoothstep rather than linear, so the arm leaves and arrives at rest
        # instead of stepping straight to full commanded speed.
        fraction = self._elapsed_s / self._duration_s
        weight = torch.as_tensor(
            fraction * fraction * (3.0 - 2.0 * fraction), dtype=self._command_pos.dtype, device=self._device
        )[:, None]
        select = self._on_device(moving)
        pos = torch.lerp(self._start_pos, self._target_pos, weight)
        quat = blend_quat(self._start_quat, self._target_quat, weight)
        self._command_pos.copy_(torch.where(select, pos, self._command_pos))
        self._command_quat.copy_(torch.where(select, quat, self._command_quat))

    def reset(self, env_ids: torch.Tensor | np.ndarray | list[int] | None = None) -> None:
        """Forget the target, so the introducer is resolved again from where the rod lands."""
        if env_ids is None:
            self._latched[:] = False
            self._elapsed_s[:] = 0.0
            return
        ids = env_ids.detach().cpu().numpy() if isinstance(env_ids, torch.Tensor) else np.asarray(env_ids)
        self._latched[ids] = False
        self._elapsed_s[ids] = 0.0

    def _on_device(self, mask: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(mask, device=self._device)[:, None]


__all__ = [
    "FlangeMountedIntroducer",
    "HolderApproach",
    "LumenClamp",
    "RoutePolyline",
    "RouteRailedIntroducer",
    "RouteWorldM",
    "IntroducerDriveSpec",
    "blend_quat",
    "frame_along",
    "quat_about_axis",
    "quat_to_w_first",
    "quat_to_xyzw",
    "twist_about_axis",
]
