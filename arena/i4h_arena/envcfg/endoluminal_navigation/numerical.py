# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numerical navigation composed into Arena using its custom environment factory."""

from __future__ import annotations

import copy
import logging
import math

import numpy as np
from i4h_isaaclab.component import I4hComponent, I4hComponentCfg
from i4h_isaaclab.manager import I4hHostMixin
from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnv

from i4h_arena.embodiments.catheter import CatheterEmbodiment
from i4h_arena.embodiments.franka_catheter import ArmDrivenCatheterAction, FrankaCatheterEmbodiment
from i4h_arena.medical.catheter_spec import (
    numerical_coupling_settings,
    numerical_iteration_settings,
    rod_solver_cfg,
)
from i4h_arena.medical.navigation_settling import SettledNavigationMixin
from i4h_arena.medical.numerical_catheter import NumericalCatheterAssetCfg

_LOGGER = logging.getLogger(__name__)


def introducer_mount_offset(rod):
    """Full hand-to-authored-root transform, shared by coupling and reset FK."""
    import torch
    import warp as wp

    from i4h_arena.embodiments.franka_catheter import introducer_hand_pose

    points = torch.tensor(rod["startup_positions"], dtype=torch.float32)
    hand_pos, hand_quat = introducer_hand_pose(points[:1], points[1:2] - points[:1])
    hand = wp.transform(wp.vec3(*hand_pos[0].tolist()), wp.quat(*hand_quat[0].tolist()))
    root = wp.transform(wp.vec3(*points[0].tolist()), wp.quat(*rod["startup_frames"][0]))
    offset = wp.transform_inverse(hand) * root
    return tuple(offset.p), tuple(offset.q)


def introducer_mount_offsets(rod, envs):
    variants = rod.get("variants", [rod])
    offsets = [introducer_mount_offset({**rod, **variants[e % len(variants)]}) for e in range(envs)]
    return offsets[0] if all(offset == offsets[0] for offset in offsets) else {"per_env": offsets}


def route_piece(points_mm, edges, radii):
    """Keep only the centerline piece the catheter route runs through, rooted at the route's start.

    A twin built with ``--allow-disconnected-centerline`` (NVBug 7198901) keeps every centerline
    piece. The lumen loader would seed each piece separately, so the pieces the route cannot reach
    would get no bend coupling to the root and an infinite arc length from it. The legacy solver
    builds its wall from the route's piece in that case (``vessel_deformation._vessel_tree``), and
    so does this. A centerline that is connected, counting zero-length edges as connections, is
    returned unchanged.

    Args:
        points_mm: Centerline nodes in patient millimetres, shape ``(N, 3)``.
        edges: Node index pairs, shape ``(M, 2)``.
        radii: Per-node lumen radii, shape ``(N,)``.

    Returns:
        ``(points_mm, edges, radii, dropped, gap_mm)``: the piece's nodes with the route's start
        first, its edges renumbered to match in breadth-first order from the start (the loader pins
        segment 0 at the root), its radii, how many nodes on other pieces were left out, and how far
        the nearest left-out node is from the piece, in millimetres (``nan`` when none is left out).
        The piece is not stitched to nearby pieces, unlike the legacy solver's 30 mm stitch.
    """
    from i4h_common.centerline import route_component, route_start

    points_mm, radii = np.asarray(points_mm), np.asarray(radii)
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if _piece_count(len(points_mm), edges) <= 1:
        return points_mm, edges, radii, 0, float("nan")
    # route_component grows through zero-length edges, as the route runs through them; only a
    # graph in pieces gets here.
    in_piece = route_component(points_mm, edges)
    on_edge = np.zeros(len(points_mm), dtype=bool)
    on_edge[edges.reshape(-1)] = True
    left_out = on_edge & ~in_piece
    dropped = int(np.count_nonzero(left_out))
    if not dropped:
        return points_mm, edges, radii, 0, float("nan")
    kept_points = np.asarray(points_mm[in_piece], dtype=np.float64)
    gap_mm = min(float(np.min(np.linalg.norm(kept_points - point, axis=1))) for point in points_mm[left_out])
    # The root is the route's own start, the node route_component grows the piece from, so the
    # pinned lumen root and the catheter route begin at the same node.
    start = route_start(points_mm, edges)
    edges = edges[in_piece[edges[:, 0]] & in_piece[edges[:, 1]]]
    kept = np.flatnonzero(in_piece)
    order = np.concatenate(([start], kept[kept != start]))
    index = np.full(len(points_mm), -1, dtype=np.int64)
    index[order] = np.arange(len(order))
    return points_mm[order], _breadth_first_edges(index[edges]), radii[order], dropped, gap_mm


def _piece_count(count, edges):
    """How many connected pieces the nodes on ``edges`` form, zero-length edges included."""
    parent = np.arange(count)

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for first, second in edges:
        parent[find(int(first))] = find(int(second))
    return len({find(int(node)) for node in np.unique(edges)})


def _breadth_first_edges(edges):
    """``edges`` in breadth-first order from node 0, each directed away from it."""
    neighbors = [[] for _ in range(int(edges.max()) + 1)]
    for number, (first, second) in enumerate(edges):
        neighbors[first].append((number, second))
        neighbors[second].append((number, first))
    used = np.zeros(len(edges), dtype=bool)
    seen, queue, ordered = {0}, [0], []
    while queue:
        node = queue.pop(0)
        for number, other in neighbors[node]:
            if not used[number]:
                used[number] = True
                ordered.append((node, other))
                if other not in seen:
                    seen.add(other)
                    queue.append(other)
    return np.asarray(ordered, dtype=np.int64).reshape(-1, 2)


def add_lumen(scene, name, points=None, edges=None, radii=None, endpoints_locked=True, variants=None, padding=None):
    """The vessel wall: one centerline, or ``variants`` of ``points``/``edges``/``radii`` (env ``e`` takes
    ``e % len(variants)``)."""
    from i4h_endoluminal.loaders.centreline import add_centreline_tree

    def tree(points, edges, radii):
        points, edges = np.float32(points), np.int32(edges)
        pinned = np.flatnonzero(np.bincount(edges.ravel(), minlength=len(points)) == 1) if endpoints_locked else [0]
        return dict(positions=points, edges=edges, radii=np.float32(radii), root=0, pinned_nodes=pinned)

    trees = [tree(**v) for v in (variants or [dict(points=points, edges=edges, radii=radii)])]
    return add_centreline_tree(
        scene,
        name,
        None,
        None,
        None,
        0,
        variants=trees,
        padding=padding,
        pinned_segments=(0,),
        mass=1.0,
        inertia=1.0,
        open_root=True,
        precise_rest_frames=True,
    )


def anatomy_period(anatomies):
    """Smallest ``p`` with ``anatomies[e] == anatomies[e % p]`` for every env: the numerical solver cycles its
    geometry variants over envs, so a batch that repeats a patient list loads each patient once."""
    count = len(anatomies)
    for period in range(1, count + 1):
        if count % period == 0 and all(anatomies[e] == anatomies[e % period] for e in range(count)):
            return period
    return count


def resolved_geometry_spec(spec):
    """Freeze the launch override in the spec recorded with each patient's geometry."""
    from dataclasses import replace

    from i4h_arena.medical.catheter_spec import rest_curvature_override

    # Schema-2 reconstruction already supplies the recorded material settings.
    scale = rest_curvature_override() if spec.model_parameters is None else None
    if scale is None:
        return spec
    return replace(spec, rest_curvature_from_path=scale > 0, rest_curvature_scale=scale)


def catheter_placement(spec, settings, origin, direction, path, length_m=None):
    """The catheter's startup placement and rest curvature in one patient."""
    from i4h_arena.medical.catheter_initialization import rod_frames_along_polyline
    from i4h_arena.medical.catheter_spec import seeded_rest_curvature_scale
    from i4h_common.centerline import sample_polyline

    length_m = spec.length_m if length_m is None else length_m
    length = length_m / spec.num_segments
    points = np.asarray(origin) + np.linspace(0, length_m, spec.num_segments + 1)[:, None] * np.asarray(direction)
    if path is not None:
        points = sample_polyline(np.asarray(path), np.linspace(0, length_m, spec.num_segments + 1))
    frames = rod_frames_along_polyline(np.float32(points))
    curvature = np.zeros((spec.num_segments, 3), np.float32)
    scale = seeded_rest_curvature_scale(
        from_path=spec.rest_curvature_from_path,
        spec_scale=spec.rest_curvature_scale,
        override=None,
    )
    if scale is not None and path is not None:
        # Match the legacy dimensionless Im(conj(q0)*q1), retaining an unseeded tip.
        import torch

        from i4h_arena.medical.catheter_spec import rest_darboux_along_polyline

        shaft = spec.num_segments - settings.tip_num_edges
        curvature[:shaft] = (
            rest_darboux_along_polyline(torch.as_tensor(np.float32(points)), length).numpy()[:shaft] * scale
        )
    return dict(
        start=list(origin),
        direction=list(direction),
        startup_positions=np.asarray(points).tolist(),
        startup_frames=frames.tolist(),
        rest_curvature=curvature.tolist(),
    )


def patient_lumen(manifest, spec):
    """One twin's vessel wall: the centerline piece the route runs through, in world metres."""
    from i4h_arena.medical.patient_twin import PatientTwin
    from i4h_arena.medical.vessel_deformation import length_scale_from_affine

    twin = PatientTwin.load(manifest)
    line = twin.centerline()
    if line is None or line.radii_mm is None:
        raise ValueError("numerical deformable vessel requires the patient centerline and radii")
    points_mm, edges, radii_mm, dropped, gap_mm = route_piece(line.points_mm, line.edges, line.radii_mm)
    if dropped:
        _LOGGER.warning(
            "patient twin %s: the navigation centerline is in pieces; the vessel wall is built from the "
            "centerline piece the catheter route runs through (%d nodes) and leaves out %d nodes the "
            "route cannot reach, %.1f mm away at the nearest (the numerical solver does not stitch pieces)",
            twin.source,
            len(points_mm),
            dropped,
            gap_mm,
        )
    radii = np.asarray(radii_mm) * 0.001 * length_scale_from_affine(twin.world_from_patient_m)
    return dict(
        points=twin.patient_mm_to_world(points_mm).tolist(),
        edges=np.asarray(edges).tolist(),
        radii=radii.tolist(),
    )


def component_configuration(spec):
    """Map the existing patient/rod description to accepted native mechanics."""
    return _component_configuration(resolved_geometry_spec(spec))


def _component_configuration(spec):
    from i4h_endoluminal.loaders import LOADERS
    from i4h_endoluminal.systems import SYSTEMS

    if spec.env_anatomies is None:
        patients = [
            (spec.patient_twin_manifest, spec.origin_world_m, spec.track_direction_world, spec.initial_path_world_m)
        ]
    else:
        # One geometry variant per distinct patient in the repeating env pattern.
        patients = [
            (a.patient_twin_manifest, a.origin_world_m, a.track_direction_world, a.initial_path_world_m)
            for a in spec.env_anatomies[: anatomy_period(spec.env_anatomies)]
        ]
    settings = rod_solver_cfg(spec)
    iterations = numerical_iteration_settings(spec)
    length = spec.segment_length_m
    area = math.pi * spec.radius_m**2
    inertia = math.pi * spec.radius_m**4 / 4
    lengths = (
        [spec.length_m] if spec.env_anatomies is None else [a.length_m for a in spec.env_anatomies[: len(patients)]]
    )
    placements = []
    for (_, origin, direction, path), total in zip(patients, lengths):
        placement = catheter_placement(spec, settings, origin, direction, path, total)
        placement.update(
            rest_lengths=[total / spec.num_segments] * spec.num_segments,
            mass=settings.density * area * (total / spec.num_segments),
        )
        placements.append(placement)
    env_lengths = spec.env_segment_lengths_m()

    def per_env_stiffness(factor):
        values = factor / env_lengths**2
        return float(values[0]) if np.all(values == values[0]) else {"per_env": values.tolist()}

    assets = {
        "catheter": dict(
            type="rod",
            **placements[0],
            **({"variants": placements} if len(placements) > 1 else {}),
            count=spec.num_segments + 1,
            segment_length=length,
            radius=spec.radius_m,
            regions={
                "schema_version": 1,
                "default": "shaft",
                "regions": [
                    {"name": f"tip_{edge}", "interval": [edge / spec.num_segments, (edge + 1) / spec.num_segments]}
                    for edge in range(spec.num_segments - settings.tip_num_edges, spec.num_segments)
                ],
            },
        )
    }
    particles = dict(type="particles", id="catheter_particles", body="catheter", damping=1 - settings.linear_damping)
    rod = dict(
        type="rod_direct",
        id="rod",
        body="catheter",
        young=settings.young_modulus,
        torsion=settings.torsion_modulus or settings.young_modulus / 2.6,
        bend=per_env_stiffness(4 * settings.bend_stiffness * inertia),
        twist=per_env_stiffness(8 * settings.twist_stiffness * inertia),
        angular_damping=settings.angular_damping,
        inertia="physical" if spec.physical_rotational_inertia else "unit",
        solve="cr",
    )
    control = dict(
        type="catheter_control",
        id="catheter_control",
        rod="rod",
        track_length=0.0,
        tip_edges=settings.tip_num_edges,
        tip_mapping="polyline",
        root_mode="track" if spec.rigid_bodies_enabled else "external_pose",
        target_mode="absolute",
        max_delta=1.0,
        lower=[-1e9, -1e9, -1.5],
        upper=[1e9, 1e9, 1.5],
    )
    paths = [path for _, _, _, path in patients]
    if spec.track_guidance and all(path is not None for path in paths):
        counts = spec.distal_free_edges()[: len(patients)].tolist()
        free = counts[0] if len(set(counts)) == 1 else counts
        control.update(
            track_path=paths[0] if len(paths) == 1 else paths,
            distal_free_nodes=free,
            track_stiffness=spec.track_stiffness,
        )
    material = dict(type="rod_direct_material", id="catheter_material", body="catheter")
    systems = [particles, material, rod, control]
    if spec.wants_vessel:
        walls = {}
        for manifest, *_ in patients:
            if manifest not in walls:
                walls[manifest] = patient_lumen(manifest, spec)
        lumens = [walls[manifest] for manifest, *_ in patients]
        assets["lumen"] = dict(
            type="navigation_lumen",
            **(lumens[0] if len(lumens) == 1 else {"variants": lumens}),
            endpoints_locked=spec.vessel_endpoints_locked,
            padding=spec.lumen_padding,
        )
        systems = [
            particles,
            dict(
                type="particles",
                id="wall_particles",
                body="lumen",
                gravity_scale=0.0,
                damping_at_finalize=True,
                damping=1 - spec.vessel_linear_damping,
            ),
            dict(
                type="rod_pbd",
                body="lumen",
                scheme="colored",
                pre_sweeps=iterations["vessel_pre_sweeps"],
                sweeps=iterations["vessel_sweeps"],
                stretch=1.0,
                bend=1.0,
                twist=1.0,
                angular_damping=spec.vessel_angular_damping,
                max_delta=0.005,
                limit_motion=True,
            ),
            dict(
                type="graph_containment",
                body="catheter",
                centreline="lumen",
                two_way=True,
                target_response=spec.vessel_response,
                spline=False,
                candidates=False,
                open_root=True,
                max_distance=0.05,
                iterations=iterations["containment_passes"],
                source_max_delta=0.005,
                target_max_delta=0.005,
                interior_deadband=spec.containment_interior_deadband,
                interior_stiffness=spec.containment_interior_stiffness,
            ),
            material,
            rod,
            control,
        ]
    return I4hComponentCfg(
        assets=assets,
        systems=systems,
        sim=dict(
            dt=1 / 120,
            substeps=1,
            iterations=iterations["contact_coupling_iterations"] if spec.wants_vessel else 1,
            gravity=list(spec.gravity_world),
        ),
        loaders={**LOADERS, "navigation_lumen": add_lumen},
        systems_registry=SYSTEMS,
    )


class NumericalNavigationEnv(SettledNavigationMixin, I4hHostMixin, IsaacLabArenaManagerBasedRLEnv):
    def i4h_save_terminal(self, env_ids):
        if hasattr(self, "reward_buf"):
            env_ids = env_ids[self.episode_length_buf[env_ids] > 0]
            if not len(env_ids):
                return
            self.extras["navigation_terminal"] = {
                "env_ids": env_ids.clone(),
                "reward": self.reward_buf[env_ids].clone(),
                "episode_length": self.episode_length_buf[env_ids].clone(),
                "points": self.scene["catheter"].data.positions_world_m[env_ids].clone(),
            }

    def step(self, action):
        self.extras.pop("navigation_terminal", None)
        self.extras.pop("solver_settings_reset", None)
        settings = getattr(self, "solver_settings", None)
        if settings is not None:
            reset = settings.apply_pending()
            if reset is not None:
                # The supplied action predates the reset. Return the native reset's
                # observations and an explicit manual episode boundary instead.
                self.obs_buf, extras = reset
                self.reward_buf.zero_()
                self.reset_terminated.fill_(True)
                self.reset_time_outs.zero_()
                self.reset_buf.fill_(True)
                extras.pop("final_obs", None)
                extras["solver_settings_reset"] = True
                return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, extras
        if settings is not None:
            with settings.timing.measure(self.sim, self.i4h.scene.device, self.cfg.decimation):
                return super().step(action)
        return super().step(action)

    def capture_complete_state(self, env_ids=None):
        from i4h_arena.medical.navigation_continuation import capture

        return capture(self, env_ids)

    def restore_complete_state(self, bundle, env_ids=None):
        from i4h_arena.medical.navigation_continuation import restore

        restore(self, bundle, env_ids)

    def reset_to(self, state, env_ids=slice(None), seed=None, is_relative=False):
        from i4h_arena.medical.navigation_continuation import numpy_bundle, validate

        if "navigation" not in state:
            raise ValueError(
                "requested numerical replay requires initial_state/navigation, which this recording lacks; "
                "replay legacy and older numerical recordings with their original compatible release; "
                "schema-2 numerical recordings need their matching checkout"
            )
        bundle = numpy_bundle(state["navigation"])
        validate(self, bundle, env_ids)
        host = {key: value for key, value in state.items() if key != "navigation"}
        super().reset_to(host, env_ids, seed, is_relative)
        self.restore_complete_state(bundle, env_ids)
        self.obs_buf = self.observation_manager.compute(update_history=False)
        return self.obs_buf, self.extras

    def i4h_after_reset(self, env_ids):
        if self.cfg.navigation_rod_spec.rigid_bodies_enabled:
            from i4h_arena.medical.mounted_catheter import align_mounted_arm

            align_mounted_arm(self, env_ids)

    def _bind_i4h(self, component):
        from i4h_arena.medical.navigation_goal import invalidate_arrival_readout

        invalidate_arrival_readout(self)
        super()._bind_i4h(component)
        if getattr(self, "scene", None) is not None and "catheter" in self.scene.sensors:
            self.scene["catheter"].bind_component(component)
            from i4h_arena.medical.catheter_spec import tip_bend_stiffness_profile

            spec = self.cfg.navigation_rod_spec
            tip_edges = rod_solver_cfg(spec).tip_num_edges
            profile = tip_bend_stiffness_profile(1.0, spec.num_segments, tip_edges, spec.tip_bend_fraction)
            props = component.scene.body("catheter").region_properties
            for edge in range(spec.num_segments - tip_edges, spec.num_segments):
                props.edit({"bend_multiplier": float(profile[edge])}, f"tip_{edge}")
            if spec.model_parameters is not None:
                from i4h_arena.medical.navigation_parameters import restore as restore_parameters

                restore_parameters(component.scene, spec.model_parameters)
            sensor = self.scene["fluoroscopy"]
            sensor._catheter_provider = None
            sensor._carm_provider = None


class NumericalCatheterEmbodiment(CatheterEmbodiment):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Both budgets leave the shared default that legacy navigation uses.
        if self.rod_spec.rigid_bodies_enabled:
            self.rod_spec.contact_coupling_iterations = 8
        else:
            self.rod_spec.contact_coupling_iterations = 16
            self.rod_spec.vessel_sweeps = 1
            self.rod_spec.vessel_pre_sweeps = 1
            self.rod_spec.containment_passes = 1
        self.scene_config.catheter = NumericalCatheterAssetCfg(
            prim_path="{ENV_REGEX_NS}/Catheter",
            update_period=0.0,
            debug_vis=True,
            rod_spec=copy.deepcopy(self.rod_spec),
            radius_m=self.rod_spec.radius_m,
        )

    def get_recorder_term_cfg(self, record_trajectories=False):
        from isaaclab.managers import RecorderTermCfg

        from i4h_arena.medical.navigation_continuation import NavigationInitialStateRecorder

        cfg = super().get_recorder_term_cfg(record_trajectories)
        from isaaclab.managers.recorder_manager import RecorderManagerBaseCfg
        from isaaclab.utils import configclass
        from isaaclab_arena.utils.configclass import combine_configclass_instances

        @configclass
        class InitialTerms:
            record_navigation_initial_state: RecorderTermCfg = RecorderTermCfg(
                class_type=NavigationInitialStateRecorder
            )

        return combine_configclass_instances(
            "NumericalNavigationRecorders", cfg, InitialTerms(), bases=(RecorderManagerBaseCfg,)
        )

    def tune_env_cfg(self, cfg):
        cfg.sim.dt, cfg.decimation, cfg.sim.render_interval = 1 / 120, 4, 4
        cfg.scene.replicate_physics, cfg.scene.env_spacing = True, 0.0
        geometry = resolved_geometry_spec(self.rod_spec)
        component = I4hComponent(_component_configuration(geometry))
        if self.rod_spec.rigid_bodies_enabled:
            from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

            # The legacy coupled manager constructs SolverMuJoCo with its
            # implicitfast default. Lab's cfg defaults to Euler, which makes
            # this arm's stiff position/finger drives unstable at 120 Hz.
            cfg.sim.physics = NewtonCfg(solver_cfg=MJWarpSolverCfg(integrator="implicitfast"))
            component.cfg.mounts = {
                "catheter": {
                    "body": self.rod_spec.drive_body_name,
                    "offset": (
                        self.rod_spec.mount_offset_override
                        or introducer_mount_offsets(component.cfg.assets["catheter"], self.rod_spec.num_envs)
                    ),
                }
            }
            component.cfg.coupling_mode = "two_way"
            # Spec fields, with the documented I4H_CATHETER_COUPLING* overrides
            # validated here rather than inside the solver.
            for name, value in numerical_coupling_settings(self.rod_spec).items():
                setattr(component.cfg, name, value)
            self._seed_the_arm_pose_on_reset(cfg)
            if self.per_env_anatomy:
                self._place_each_arm_at_its_patient(cfg)
        component.configure(cfg.sim, rigid=self.rod_spec.rigid_bodies_enabled)
        cfg.navigation_rod_spec = copy.deepcopy(geometry)
        cfg.compute_final_obs = True
        return cfg


class NumericalArmDrivenCatheterAction(ArmDrivenCatheterAction):
    """Hold the calibrated mount while the routed controller owns the root pose."""

    def _aim_at_the_introducer(self, flange_pos, flange_quat, root_pos, tangent):
        self._approach.latch(flange_pos, flange_quat, flange_pos, flange_quat)


class NumericalFrankaCatheterEmbodiment(NumericalCatheterEmbodiment, FrankaCatheterEmbodiment):
    """The arm controller over Numerical Sim's shared-model mount coupling."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.action_config.catheter.class_type = NumericalArmDrivenCatheterAction
