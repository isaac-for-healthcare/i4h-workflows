# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read the visible authored robot pose, in radians for hinges and metres for sliders."""

from __future__ import annotations

import math
import re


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
        if revolute:
            quat = motion.GetRotation().GetQuat()
            angle = 2 * math.atan2(quat.GetImaginary()[axis], quat.GetReal())
            value = math.atan2(math.sin(angle), math.cos(angle))
        else:
            value = motion.GetTranslation()[axis]
        name = prim.GetName()
        lower, upper = joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()
        if revolute:
            lower, upper = math.radians(lower), math.radians(upper)
        if value < lower - 1e-6 or value > upper + 1e-6:
            raise ValueError(f"authored joint {name} is outside limits: {value} not in [{lower}, {upper}]")
        value = min(upper, max(lower, value))
        if name in positions:
            raise ValueError(f"duplicate authored joint name: {name}")
        positions[name] = float(value)
    if not positions or not all(math.isfinite(value) for value in positions.values()):
        raise ValueError(f"cannot read joint positions of authored robot: {root.GetPath()}")
    return dict(sorted(positions.items()))


def pose_usd_preview(root, joint_positions: dict[str, float]) -> None:
    """Apply Arena's forward kinematics to the preview's USD links, without stepping physics."""
    from isaaclab_arena.utils.usd.articulation import compute_posed_prim_world_deltas, resolve_prim_world_delta
    from pxr import Gf, UsdGeom

    stage = root.GetStage()
    deltas = compute_posed_prim_world_deltas(stage, str(root.GetPath()), joint_positions)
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


def robot_joint_positions(root, robot_name: str) -> dict[str, float]:
    """Read the matching managed articulation, or a newly added USD-only preview."""
    from i4h_arena.ui.live import current_env

    env = current_env()
    robot = env.scene.articulations.get(robot_name) if env is not None else None
    if robot is not None and re.fullmatch(robot.cfg.prim_path, str(root.GetPath())):
        from i4h_arena.tensor_utils import to_torch

        values = to_torch(robot.data.joint_pos)[0].detach().cpu().tolist()
        names = robot.joint_names
        if not names or len(set(names)) != len(names) or not all(math.isfinite(value) for value in values):
            raise ValueError(f"invalid measured joint positions for {root.GetPath()}")
        return dict(sorted(zip(names, values, strict=True)))
    return usd_joint_positions(root)
