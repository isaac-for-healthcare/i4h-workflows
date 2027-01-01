# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read the visible authored robot pose, in radians for hinges and metres for sliders."""

from __future__ import annotations

import math
import os
import re

#: How far a preview link may sit from where its joint allows, before export refuses to save the pose. A link moved
#: off its hinge or slider axis (a ``set-transform`` on the link, say) is an edit no joint coordinate can hold, so
#: reopening the baked robot would silently drop it. These allow for authoring and float32 rounding only.
LINK_OFFSET_TOLERANCE_M = 1e-3
LINK_TILT_TOLERANCE_RAD = math.radians(0.5)


def _rotation_angle(rotation) -> float:
    """A Gf.Rotation's angle in radians, in [0, pi]."""
    quat = rotation.GetQuat()
    return 2 * math.atan2(quat.GetImaginary().GetLength(), abs(quat.GetReal()))


def usd_joint_positions(root) -> dict[str, float]:
    """Measure a USD preview's joint coordinates from its two joint frames.

    Drive targets and optional USD state attributes need not describe the visible
    links. Registered, simulated robots are read through Isaac Lab instead.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache()
    positions = {}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        revolute = prim.IsA(UsdPhysics.RevoluteJoint)
        if not revolute and not prim.IsA(UsdPhysics.PrismaticJoint):
            continue
        joint = UsdPhysics.RevoluteJoint(prim) if revolute else UsdPhysics.PrismaticJoint(prim)
        if joint.GetJointEnabledAttr().Get() is False:
            continue
        frames = []
        for side in (0, 1):
            targets = getattr(joint, f"GetBody{side}Rel")().GetTargets()
            if len(targets) > 1 or (side == 1 and not targets):
                raise ValueError(f"cannot resolve joint body: {prim.GetPath()}")
            body = Gf.Matrix4d(1)
            if targets:
                target = root.GetStage().GetPrimAtPath(targets[0])
                if not target or not target.GetPath().HasPrefix(root.GetPath()):
                    raise ValueError(f"joint body is outside authored robot: {prim.GetPath()}")
                body = cache.GetLocalToWorldTransform(target)
            frame = Gf.Matrix4d(1).SetRotate(Gf.Quatd(getattr(joint, f"GetLocalRot{side}Attr")().Get()))
            frame.SetTranslateOnly(Gf.Vec3d(getattr(joint, f"GetLocalPos{side}Attr")().Get()))
            frames.append(frame * body)
        motion = Gf.Transform(frames[1] * frames[0].GetInverse())
        axis = "XYZ".index(joint.GetAxisAttr().Get())
        rotation, translation = motion.GetRotation(), motion.GetTranslation()
        if revolute:
            quat = rotation.GetQuat()
            angle = 2 * math.atan2(quat.GetImaginary()[axis], quat.GetReal())
            value = math.atan2(math.sin(angle), math.cos(angle))
            # The rotation left once the hinge's own angle is taken out, and any shift of the hinge point.
            axis_vector = Gf.Vec3d(0, 0, 0)
            axis_vector[axis] = 1.0
            tilt = _rotation_angle(rotation * Gf.Rotation(axis_vector, -math.degrees(value)))
            offset = translation.GetLength()
        else:
            value = translation[axis]
            tilt = _rotation_angle(rotation)
            offset = math.hypot(*(translation[i] for i in range(3) if i != axis))
        name = prim.GetName()
        if offset > LINK_OFFSET_TOLERANCE_M or tilt > LINK_TILT_TOLERANCE_RAD:
            raise ValueError(
                f"authored joint {name} cannot hold its link's pose: the link is {offset * 1000:.1f} mm off and "
                f"{math.degrees(tilt):.1f} deg tilted from where the joint allows, so the bake would drop that "
                "edit. Pose the robot by its joints, not by moving its links."
            )
        lower, upper = joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()
        if revolute:
            lower, upper = math.radians(lower), math.radians(upper)
            # Link transforms determine an angle modulo 2*pi. Keep the principal angle when legal;
            # otherwise select the nearest equivalent toward the allowed interval before checking limits.
            # The transform alone cannot recover winding when multiple full turns are permitted.
            if value < lower - 1e-6 and math.isfinite(lower):
                value += math.tau * math.ceil((lower - 1e-6 - value) / math.tau)
            elif value > upper + 1e-6 and math.isfinite(upper):
                value += math.tau * math.floor((upper + 1e-6 - value) / math.tau)
        if value < lower - 1e-6 or value > upper + 1e-6:
            raise ValueError(f"authored joint {name} is outside limits: {value} not in [{lower}, {upper}]")
        value = min(upper, max(lower, value))
        if name in positions:
            raise ValueError(f"duplicate authored joint name: {name}")
        positions[name] = float(value)
    if not positions or not all(math.isfinite(value) for value in positions.values()):
        raise ValueError(f"cannot read joint positions of authored robot: {root.GetPath()}")
    return dict(sorted(positions.items()))


def joints_away_from_base(edges: list, movable: set[str]) -> list:
    """The articulation's joints in walking order from its base, a fixed joint turned around where it points inwards.

    Arena walks a joint from body0 to body1 only. The Franka's asset fixes its hand the other way round (TCP -> hand ->
    link 8), so its hand, TCP and wrist camera were a second base and stayed behind when the arm was posed: the live images
    showed a gripper at the elbow, and no reopened scene could match them (NVBug 7184853, WF-AI-078). ``movable`` holds the
    bodies a hinge or slider drives, as ``body1``; the base is a body no joint drives, directly or through fixed joints.
    """
    fixed_to: dict[str, list[tuple[str, object, bool]]] = {}
    driven: dict[str, list] = {}
    for edge in edges:
        if not edge.fixed:
            driven.setdefault(edge.parent, []).append(edge)
        elif edge.parent:  # a joint to the world holds the base where it is
            fixed_to.setdefault(edge.parent, []).append((edge.child, edge, False))
            fixed_to.setdefault(edge.child, []).append((edge.parent, edge, True))

    def group(body: str) -> list[str]:
        members, queue = [body], [body]
        while queue:
            for other, _, _ in fixed_to.get(queue.pop(), ()):
                if other not in members:
                    members.append(other)
                    queue.append(other)
        return members

    bodies = dict.fromkeys(
        body for edge in edges if edge.parent or not edge.fixed for body in (edge.parent, edge.child)
    )
    walked, reached = [], set()
    for base in bodies:
        if base in reached or any(member in movable for member in group(base)):
            continue
        reached.add(base)
        queue = [base]
        while queue:
            body = queue.pop(0)
            for other, edge, inwards in fixed_to.get(body, ()):
                if other not in reached:
                    walked.append(edge.reversed() if inwards else edge)
                    reached.add(other)
                    queue.append(other)
            for edge in driven.get(body, ()):
                if edge.child not in reached:
                    walked.append(edge)
                    reached.add(edge.child)
                    queue.append(edge.child)
    return walked


def _posed_world_deltas(root, joint_positions: dict[str, float]) -> dict:
    """Each body's world delta for ``joint_positions``: Arena's joint frames and motions, along every fixed joint."""
    from dataclasses import dataclass

    import numpy as np
    from isaaclab_arena.utils.usd import articulation as arena
    from pxr import Usd, UsdGeom

    @dataclass(frozen=True)
    class Edge:
        parent: str
        child: str
        motion: np.ndarray
        local_0: np.ndarray
        local_1: np.ndarray
        fixed: bool

        def reversed(self):
            return Edge(self.child, self.parent, np.linalg.inv(self.motion), self.local_1, self.local_0, True)

    joints = arena.articulation_joint_prims(root)
    unknown = sorted(set(joint_positions) - set(joints))
    if unknown:
        raise ValueError(f"unknown joints {unknown}; this robot's joints are {sorted(joints)}")
    driven = {arena._joint_body_paths(prim)[1] for prim in joints.values()}
    moving = {(parent or "", child) for parent, child in map(arena._joint_body_paths, joints.values())}
    edges = [
        Edge(e.parent, e.child, e.motion, e.local_0, e.local_1, (e.parent, e.child) not in moving)
        for e in arena._joint_edges(root, joints, joint_positions)
    ]
    walked = joints_away_from_base(edges, driven)
    missed = sorted(body for body in driven if body and body not in {edge.child for edge in walked})
    if missed:
        raise ValueError(
            f"no chain of joints leads from the robot's base to {missed}, so it cannot be posed; nothing moved"
        )
    stage, cache = root.GetStage(), UsdGeom.XformCache(Usd.TimeCode.Default())
    rest = {
        path: np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)), dtype=np.float64)
        for path in {body for edge in walked for body in (edge.parent, edge.child) if body}
    }
    posed = arena._propagate_joint_motion(walked, rest)
    return {path: np.linalg.inv(rest[path]) @ world for path, world in posed.items()}


def pose_usd_preview(root, joint_positions: dict[str, float]) -> None:
    """Apply Arena's forward kinematics to the preview's USD links, without stepping physics."""
    from isaaclab_arena.utils.usd.articulation import resolve_prim_world_delta
    from pxr import Gf, UsdGeom

    stage = root.GetStage()
    deltas = _posed_world_deltas(root, joint_positions)
    cache = UsdGeom.XformCache()
    local_poses = {}
    for path, delta in deltas.items():
        prim = stage.GetPrimAtPath(path)
        world = cache.GetLocalToWorldTransform(prim) * Gf.Matrix4d(delta.tolist())
        parent_world = cache.GetParentToWorldTransform(prim)
        parent_delta = resolve_prim_world_delta(str(prim.GetParent().GetPath()), deltas)
        if parent_delta is not None:
            parent_world *= Gf.Matrix4d(parent_delta.tolist())
        local_poses[path] = world * parent_world.GetInverse()
    for path, matrix in local_poses.items():
        UsdGeom.Xformable(stage.GetPrimAtPath(path)).MakeMatrixXform().Set(matrix)


def usd_joint_limits(root) -> dict[str, tuple[float, float]]:
    """A USD preview's enabled joint limits by joint name, in radians for hinges and metres for sliders."""
    from pxr import Usd, UsdPhysics

    limits = {}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        revolute = prim.IsA(UsdPhysics.RevoluteJoint)
        if not revolute and not prim.IsA(UsdPhysics.PrismaticJoint):
            continue
        joint = UsdPhysics.RevoluteJoint(prim) if revolute else UsdPhysics.PrismaticJoint(prim)
        if joint.GetJointEnabledAttr().Get() is False:
            continue
        lower, upper = joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()
        lower = -math.inf if lower is None else float(lower)
        upper = math.inf if upper is None else float(upper)
        if revolute:
            lower, upper = math.radians(lower), math.radians(upper)
        limits[prim.GetName()] = (lower, upper)
    return limits


def pose_usd_preview_checked(root, joint_positions: dict[str, float]) -> None:
    """Pose a USD preview only with values inside its joint limits, and leave the stage as it was on any failure.

    A link transform holds a hinge angle only modulo 2*pi, so a pose outside the limits cannot be read back and,
    left on the stage, makes every later joint read and the export refuse the robot (WF-AI-078, Dec-19)."""
    from pxr import Usd, UsdGeom

    limits = usd_joint_limits(root)
    for name, value in sorted(joint_positions.items()):
        lower, upper = limits.get(name, (-math.inf, math.inf))
        if not lower - 1e-6 <= value <= upper + 1e-6:
            raise ValueError(f"joint {name} = {value} is outside its limits [{lower}, {upper}]; nothing was moved")
    saved = {
        prim.GetPath(): UsdGeom.Xformable(prim).GetLocalTransformation()
        for prim in Usd.PrimRange(root)
        if prim.IsA(UsdGeom.Xformable)
    }
    try:
        pose_usd_preview(root, joint_positions)
        measured = usd_joint_positions(root)  # refuses a pose its links cannot hold
        off = {
            name: measured.get(name)
            for name, value in joint_positions.items()
            if abs(measured.get(name, math.inf) - value) > 1e-3
        }
        if off:
            raise ValueError(f"the robot did not take the joint pose: measured {off}; nothing was moved")
    except Exception:
        stage = root.GetStage()
        for path, matrix in saved.items():
            xformable = UsdGeom.Xformable(stage.GetPrimAtPath(path))
            if xformable.GetLocalTransformation() != matrix:
                xformable.MakeMatrixXform().Set(matrix)
        raise


def initialize_robot_preview(root, preset_name: str) -> None:
    """Start a new preview at its registered embodiment's valid initial joint pose."""
    from importlib import import_module

    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.utils.usd.articulation import articulation_joint_prims, resolve_joint_pos_patterns

    from i4h_arena.assets.authoring_catalog import authoring_asset

    metadata = authoring_asset(preset_name).embodiment
    import_module(metadata.module)
    robot = AssetRegistry().get_asset_by_name(metadata.registry_name)(enable_cameras=False)
    joints = articulation_joint_prims(root)
    positions = resolve_joint_pos_patterns(joints, robot.get_placement_geometry_source().joint_pos)
    pose_usd_preview(root, positions)
    usd_joint_positions(root)  # Reject a preview that cannot be baked as this articulation.


def _environment_row(scene, path: str) -> int | None:
    """The environment that holds ``path``: its row in the articulation's per-environment tensors."""
    rows = [
        row
        for row, env_path in enumerate(getattr(scene, "env_prim_paths", ()))
        if path == env_path or path.startswith(env_path + "/")
    ]
    return rows[0] if len(rows) == 1 else None


def robot_joint_positions(root, robot_name: str, *, initial: bool = False) -> dict[str, float]:
    """Read the matching managed articulation, or a newly added USD-only preview.

    With ``initial``, read configured defaults as separate configuration evidence: none for a robot the scene does not
    manage, whose USD pose is no configuration.
    Bake verification must also compare measured state: defaults cannot establish that the visible pose survived.
    """
    from i4h_arena.ui.live import current_env

    env = current_env()
    robot = env.scene.articulations.get(robot_name) if env is not None else None
    path = str(root.GetPath())
    if robot is not None and re.fullmatch(robot.cfg.prim_path, path):
        from i4h_arena.tensor_utils import to_torch

        row = _environment_row(env.scene, path)
        if row is None:
            raise ValueError(f"cannot tell which environment's {robot_name} is at {path}")
        state = robot.data.default_joint_pos if initial else robot.data.joint_pos
        values = to_torch(state)[row].detach().cpu().tolist()
        names = robot.joint_names
        if not names or len(set(names)) != len(names) or not all(math.isfinite(value) for value in values):
            raise ValueError(f"invalid measured joint positions for {root.GetPath()}")
        return dict(sorted(zip(names, values, strict=True)))
    return {} if initial else usd_joint_positions(root)


def _managed_link_pose(prim):
    """The link of a scene-managed robot that carries ``prim``, and that link's simulated world pose.

    Paused authoring never steps physics, so USD keeps a managed robot's links where the last step left them;
    Isaac Lab's link poses follow the joint state written since (NVBug 7184853). None for anything else.
    """
    from i4h_arena.ui.live import current_env

    env = current_env()
    if env is None:
        return None
    path = str(prim.GetPath())
    for robot in getattr(env.scene, "articulations", {}).values():
        robot_prim = prim
        while robot_prim and robot_prim.GetPath().pathString != "/":
            if re.fullmatch(robot.cfg.prim_path, str(robot_prim.GetPath())):
                break
            robot_prim = robot_prim.GetParent()
        else:
            continue
        if not robot_prim or robot_prim.GetPath().pathString == "/":
            continue
        names = list(getattr(robot, "body_names", None) or ())
        link = prim
        while link != robot_prim and link.GetName() not in names:
            link = link.GetParent()
        row = _environment_row(env.scene, path)
        if link.GetName() not in names or row is None:
            return None
        from i4h_arena.tensor_utils import to_torch

        pose = to_torch(robot.data.body_link_pose_w)[row, names.index(link.GetName())].detach().cpu().tolist()
        if len(pose) != 7 or not all(math.isfinite(value) for value in pose):
            raise ValueError(f"invalid simulated pose of {link.GetPath()}")
        return link, pose
    return None


def _managed_root(prim):
    """The scene-managed articulation spawned at exactly this prim, with its environment's row; None for anything else."""
    from i4h_arena.ui.live import current_env

    env = current_env()
    if env is None:
        return None
    path = str(prim.GetPath())
    for robot in getattr(env.scene, "articulations", {}).values():
        if re.fullmatch(robot.cfg.prim_path, path):
            row = _environment_row(env.scene, path)
            if row is None:
                raise ValueError(f"cannot tell which environment's robot is at {path}")
            return env, robot, row
    return None


def sync_managed_root(prim) -> bool:
    """Give a scene-managed robot the root pose its USD prim was just moved to, and read it back.

    Isaac Lab keeps the pose in the simulation: a USD edit alone left the links, and the attached camera measured
    through them, where the robot stood before the move (NVBug 7184853). False for a preview or any other prim.
    """
    managed = _managed_root(prim)
    if managed is None:
        return False
    import omni.kit.app
    import torch
    from pxr import Gf, UsdGeom

    from i4h_arena.tensor_utils import to_torch

    env, robot, row = managed
    # Fabric, which the renderer reads, takes the root's USD edit with the next app update and carries the links along.
    # Links drawn before that were moved twice: the head camera looked from 0.3 m beside its place, and the picture
    # did not match the reopened scene (NVBug 7184853, WF-AI-078).
    omni.kit.app.get_app().update()
    matrix = Gf.Transform(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
    quat = matrix.GetRotation().GetQuat().GetNormalized()
    wanted = [*matrix.GetTranslation(), *quat.GetImaginary(), quat.GetReal()]
    before = to_torch(robot.data.root_link_pose_w)
    pose = torch.tensor([wanted], device=before.device, dtype=before.dtype)
    robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=torch.tensor([row], device=before.device))
    env.sim.forward()
    env.scene.update(0.0)
    draw_managed_robots(env)
    after = to_torch(robot.data.root_link_pose_w)[row].detach().cpu().tolist()
    same_turn = abs(sum(a * b for a, b in zip(after[3:], wanted[3:], strict=True)))
    if math.dist(after[:3], wanted[:3]) > 1e-3 or same_turn < 1 - 1e-6:
        raise RuntimeError(
            f"the simulator did not take the pose of {prim.GetPath()}: measured {after}, wanted {wanted}"
        )
    return True


UNSAVED_PART = "i4h_unsaved_part"


def mark_unsaved_part(prim) -> str | None:
    """Mark a moved prim inside an authored asset or a managed robot, and name that asset: a bake saves the asset's own
    pose, joints and optics, so the part's new place would be dropped without a word (NVBug 7184853)."""
    owner = prim.GetParent()
    while owner and owner.GetPath().pathString != "/":
        if owner.GetCustomDataByKey("i4h_authoring") or _managed_root(owner) is not None:
            prim.SetCustomDataByKey(UNSAVED_PART, True)
            return str(owner.GetPath())
        owner = owner.GetParent()
    return None


def unsaved_parts(stage) -> list[str]:
    """The prims mark_unsaved_part marked that are still on the stage."""
    return sorted(str(prim.GetPath()) for prim in stage.Traverse() if prim.GetCustomDataByKey(UNSAVED_PART))


def world_pose(prim) -> dict[str, list[float]]:
    """Measure a prim's world transform: through the simulated link pose for a part of a scene-managed robot, its
    fixed offset from that link taken from USD; otherwise the rendered USD transform, including a preview's links."""
    from pxr import Gf, UsdGeom

    cache = UsdGeom.XformCache()
    matrix = cache.GetLocalToWorldTransform(prim)
    managed = _managed_link_pose(prim)
    if managed is not None:
        link, (px, py, pz, qx, qy, qz, qw) = managed
        offset = matrix * cache.GetLocalToWorldTransform(link).GetInverse()
        link_world = Gf.Matrix4d(1).SetTransform(
            Gf.Rotation(Gf.Quatd(qw, qx, qy, qz).GetNormalized()), Gf.Vec3d(px, py, pz)
        )
        matrix = offset * link_world
    transform = Gf.Transform(matrix)
    quat = transform.GetRotation().GetQuat()
    return {
        "world_position_m": [float(x) for x in transform.GetTranslation()],
        "world_rotation_xyzw": [*(float(x) for x in quat.GetImaginary()), float(quat.GetReal())],
    }


def authoring_execution_state(*, require_paused: bool = False) -> dict:
    """Record execution facts at export; verification never resets or rewrites the robot to make it match."""
    import omni.timeline

    from i4h_arena.ui.live import current_env

    timeline = omni.timeline.get_timeline_interface()
    paused = not timeline.is_playing() and not timeline.is_stopped()
    if require_paused and not paused:
        raise ValueError("verify-bake requires a paused timeline; pause the scene before capturing evidence")
    env = current_env()
    return {
        "timeline_paused": paused,
        "timeline_time_s": float(timeline.get_current_time()),
        "control_step": int(env.common_step_counter) if env is not None else None,
    }


def pause_before_first_step() -> None:
    """Hold physics from the start of a session that bridge.sh opens for authoring.

    A saved layout need not be a stable one: a Franka saved with its base in the table was pushed apart in the steps before
    bridge.sh paused the timeline, its Jacobian was no longer finite, and the scene could not be reopened at all
    ("linalg.inv: ... the input matrix is singular"; NVBug 7184853, WF-AI-078). Isaac Lab keeps rendering and serving
    the Python server while its first step waits for the timeline.
    """
    if os.environ.get("I4H_LIVE_START_PAUSED") != "1":
        return
    import omni.kit.app
    import omni.timeline

    omni.timeline.get_timeline_interface().pause()
    # The pause takes effect with the next app update; without one, a physics step still ran and folded the arm.
    omni.kit.app.get_app().update()


def draw_managed_robots(env) -> None:
    """Draw every simulated robot at its links' simulated poses while the timeline is paused.

    PhysX stops writing link transforms to Fabric, which the renderer reads, when the timeline pauses, and Isaac Lab
    catches up only on resume (isaac-sim/IsaacLab issue 4279). In a reopened scene each ``set-joints`` moved the robot in
    physics and left the picture as it was, so correct edits looked refused (NVBug 7184853, WF-AI-078).
    """
    import omni.usd
    import usdrt
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from i4h_arena.tensor_utils import to_torch

    robots = getattr(env.scene, "articulations", {})
    if not robots:
        return
    context = omni.usd.get_context()
    stage, fabric = context.get_stage(), usdrt.Usd.Stage.Attach(context.get_stage_id())
    hierarchy = usdrt.hierarchy.IFabricHierarchy().get_fabric_hierarchy(
        fabric.GetFabricId(), fabric.GetStageIdAsStageId()
    )
    cache = UsdGeom.XformCache()
    for robot in robots.values():
        poses = to_torch(robot.data.body_link_pose_w).detach().cpu().tolist()
        for row, env_path in enumerate(env.scene.env_prim_paths):
            links = dict(zip(robot.body_names, poses[row], strict=True))
            root = next(
                (
                    p
                    for p in Usd.PrimRange(stage.GetPrimAtPath(env_path))
                    if re.fullmatch(robot.cfg.prim_path, str(p.GetPath()))
                ),
                None,
            )
            for prim in Usd.PrimRange(root) if root else ():
                pose = links.get(prim.GetName()) if prim.HasAPI(UsdPhysics.RigidBodyAPI) else None
                if pose is None:
                    continue
                # A simulated pose has no scale; the drawn link keeps the one it has on the stage.
                scale = Gf.Transform(cache.GetLocalToWorldTransform(prim)).GetScale()
                x, y, z, qx, qy, qz, qw = pose
                drawn = Gf.Matrix4d(1.0).SetScale(scale) * Gf.Matrix4d(1.0).SetRotate(Gf.Quatd(qw, qx, qy, qz))
                drawn.SetTranslateOnly(Gf.Vec3d(x, y, z))
                world = usdrt.Gf.Matrix4d(*(drawn[i][j] for i in range(4) for j in range(4)))
                hierarchy.set_world_xform(usdrt.Sdf.Path(str(prim.GetPath())), world)
    hierarchy.update_world_xforms()


def prepare_live_authoring() -> None:
    """Once at bridge startup, reset into the saved pose and render it before announcing READY."""
    import omni.timeline

    from i4h_arena.ui.live import current_env

    env = current_env()
    if env is None:
        raise RuntimeError("live environment is not ready")
    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
    env.reset()
    timeline.pause()
    env.sim.forward()
    env.scene.update(0.0)
    draw_managed_robots(env)
    env.sim.render()
    if timeline.is_playing() or timeline.is_stopped():
        raise RuntimeError("live authoring initialization resumed physics unexpectedly")
