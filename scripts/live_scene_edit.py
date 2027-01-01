#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Apply one observable edit to a live Isaac Sim session.

The session is any Kit process with Isaac Sim's Python server enabled, such as the
one ``local-agent/bridge.sh start <scene>`` opens: the scene as an IsaacLab-Arena
environment, holding still with its timeline paused. Started by hand, it needs
``--kit_args "--enable isaacsim.code_editor.python_server --enable isaacsim.test.utils
--enable isaacsim.core.rendering_manager"``.

The one-command/one-edit interface is intentional: agents and developers should
send compound scene requests as an ordered sequence so each change is visible
in the open viewport before the next change starts.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import re
import subprocess
import sys
import textwrap
import time
from pathlib import Path

WORKFLOWS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKFLOWS_ROOT / "arena"))

from i4h_arena.assets.authoring_catalog import (
    AUTHORING_ASSETS,
    authoring_asset,
    nearest_rectangle_side,
    spawn_pose_facing_rectangle,
)


def _rotation_matrix_xyz(rotation_deg: tuple[float, float, float]) -> tuple[tuple[float, ...], ...]:
    """Return the matrix used by an XYZ Euler transform."""
    x, y, z = (math.radians(value) for value in rotation_deg)
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)
    return (
        (cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
        (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
        (-sy, cy * sx, cy * cx),
    )


def _expected_rotated_size(
    size: tuple[float, float, float],
    *,
    catalog_rotation: tuple[float, float, float],
    authored_rotation: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Rotate a catalog AABB when authoring overrides the preset orientation."""
    if authored_rotation == catalog_rotation:
        return size
    catalog = _rotation_matrix_xyz(catalog_rotation)
    authored = _rotation_matrix_xyz(authored_rotation)
    # Relative rotation = authored * inverse(catalog); rotation inverse is transpose.
    relative = tuple(
        tuple(sum(authored[row][k] * catalog[col][k] for k in range(3)) for col in range(3)) for row in range(3)
    )
    return tuple(sum(abs(relative[row][col]) * size[col] for col in range(3)) for row in range(3))


REMOTE_CLIENT = "skills/isaac-sim-remote/scripts/isaacsim_send.py"


def _remote_client() -> Path:
    third_party = WORKFLOWS_ROOT / "third_party"
    # third_party/setup.sh names the pinned checkout; an upgrade leaves older IsaacSim-* checkouts beside it.
    setup = third_party / "setup.sh"
    pinned = (
        re.search(r'^ISAACSIM_SKILLS_DIR="([^"/]+)"$', setup.read_text(encoding="utf-8"), re.MULTILINE)
        if setup.is_file()
        else None
    )
    if pinned and (third_party / pinned.group(1) / REMOTE_CLIENT).is_file():
        return third_party / pinned.group(1) / REMOTE_CLIENT
    matches = sorted(third_party.glob(f"IsaacSim-*/{REMOTE_CLIENT}"))
    if len(matches) != 1:
        raise RuntimeError(
            "expected one pinned Isaac Sim remote client; run setup.sh if the "
            f"third-party checkout is missing (found {len(matches)})"
        )
    return matches[0]


def _literal(value: object) -> str:
    return json.dumps(value, separators=(",", ":"))


def _python_literal(value: object) -> str:
    """A value as Python source for the Kit code: None stays None (JSON would write the undefined name null)."""
    return "None" if value is None else repr(list(value) if isinstance(value, tuple) else value)


def _snake_name(value: str) -> str:
    value = re.sub(r"(?<!^)(?=[A-Z])", "_", value).lower()
    value = re.sub(r"[^a-z0-9_]+", "_", value).strip("_")
    if not value or not value[0].isalpha():
        raise ValueError(f"cannot derive a source identifier from {value!r}")
    return value


SOURCE_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_]*$")


def _source_identifier(value: str) -> str:
    """A ``--name`` or ``--alias`` the bake can use: the snapshot rule of ``arena/i4h_arena/authoring.py``.

    NVBug 7184853 (WF-AI-078): ``--name G1`` was accepted live and exported, then the bake refused the snapshot.
    """
    if SOURCE_IDENTIFIER.fullmatch(value):
        return value
    try:
        hint = f" such as {_snake_name(value)!r}"
    except ValueError:
        hint = ""
    raise argparse.ArgumentTypeError(
        f"{value!r} cannot name a baked source item: use lower case letters, digits and _, starting with a letter{hint}"
    )


def _logical_name(args: argparse.Namespace) -> str:
    if getattr(args, "name", None):
        return args.name
    return _snake_name(args.prim_path.rstrip("/").rsplit("/", 1)[-1])


def _authoring_marker(args: argparse.Namespace, *, kind: str, **values: object) -> str:
    marker = {"kind": kind, "name": _logical_name(args)}
    marker.update(values)
    return json.dumps(marker, separators=(",", ":"), sort_keys=True)


def _send(code: str, timeout: float) -> None:
    subprocess.run(
        [
            sys.executable,
            str(_remote_client()),
            "--timeout",
            str(timeout),
            code,
        ],
        cwd=WORKFLOWS_ROOT,
        check=True,
    )


def _visible_tail(path: str, *, steps: int) -> str:
    return f"""
omni.usd.get_context().get_selection().set_selected_prim_paths([{path!r}], True)
app_utils.update_app(steps={steps})
print("live_edit_complete prim={path}")
"""


# Kit-side, before a prim is removed: a viewport left looking through a camera at or under it (capture-camera and
# activate-camera leave it there) would have no camera afterwards, and every later capture would fail.
RELEASE_VIEWPORT = """
def release_viewport(path):
    try:
        from omni.kit.viewport.utility import get_active_viewport
    except ImportError:
        return
    viewport = get_active_viewport()
    if viewport is not None and (str(viewport.camera_path) + "/").startswith(path.rstrip("/") + "/"):
        viewport.camera_path = "/OmniverseKit_Persp"
        print("viewport=/OmniverseKit_Persp (it was looking through a camera under " + path + ")")
"""

# Kit-side: a path that is no scene camera, with the cameras the scene has and the way to make one. A reopened scene
# holds a robot's camera without the /Asset level the live add gave it; told only that the old path was missing, the
# agent added the robot again to get its camera back (NVBug 7184853, WF-AI-078).
CAMERA_PRIM = """
def require_camera(prim, path):
    from pxr import Usd
    if prim and prim.IsValid() and prim.GetTypeName() == "Camera":
        return
    found = "missing camera prim: " + path
    if prim and prim.IsValid():
        found += " (it is a " + (str(prim.GetTypeName()) or "prim without a type") + ", not a Camera)"
    world = omni.usd.get_context().get_stage().GetPrimAtPath("/World/envs/env_0")
    cameras = [str(p.GetPath()) for p in Usd.PrimRange(world) if p.GetTypeName() == "Camera"] if world else []
    if cameras:
        found += ". This scene's cameras: " + ", ".join(cameras)
    raise RuntimeError(
        found + ". To create a scene camera, frame the view with set-view --eye <x,y,z> --target <x,y,z>, "
        "then run camera-from-view --prim-path " + path
    )
"""


def _add_usd_code(args: argparse.Namespace, *, finish: bool = True) -> str:
    marker = getattr(args, "authoring_marker", None)
    if marker is None:
        marker = _authoring_marker(
            args,
            kind="usd",
            usd_path=args.usd_path,
            physics=args.physics,
            mass_kg=args.mass,
        )
    expected_size = getattr(args, "expected_size", None)
    size_validation = ""
    if expected_size is not None:
        size_validation = f"""
size = bounds.GetSize()
expected = {_literal(expected_size)}
ratios = [float(size[i]) / expected[i] for i in range(3)]
print("expected_size=" + str(tuple(expected)))
print("size_ratio=" + str(tuple(ratios)))
if any(ratio < 0.8 or ratio > 1.2 for ratio in ratios):
    raise RuntimeError(
        "authored bounds differ from the known-asset preset by more than 20%: "
        + str(tuple(ratios))
    )
"""
    physics_code = ""
    if args.physics == "rigid":
        mass_code = ""
        if args.mass is not None:
            mass_code = f"""
mass_api = UsdPhysics.MassAPI.Apply(wrapper)
mass_api.CreateMassAttr({args.mass})
"""
        physics_code = f"""
UsdPhysics.RigidBodyAPI.Apply(wrapper)
{mass_code}
"""
    return f"""
import omni.usd
from isaacsim.core.experimental.utils import app as app_utils
from pxr import Gf, Usd, UsdGeom, UsdPhysics
stage = omni.usd.get_context().get_stage()
path = {args.prim_path!r}
usd_path = {args.usd_path!r}
# Compose the reference on a scratch stage first: USD only warns about a missing file, and the edit would say complete.
scratch = Usd.Stage.CreateInMemory("i4h_probe.usda", Usd.Stage.LoadNone)
probe = scratch.DefinePrim("/Probe")
probe.GetReferences().AddReference(stage.GetEditTarget().GetLayer().ComputeAbsolutePath(usd_path))
if len(probe.GetPrimStack()) < 2:
    raise RuntimeError(
        "cannot reference " + usd_path + ": the file does not exist, cannot be opened or has no default prim. "
        "Nothing was changed."
    )
{RELEASE_VIEWPORT}
release_viewport(path)
stage.RemovePrim(path)
wrapper = stage.DefinePrim(path, "Xform")
wrapper.SetCustomDataByKey("i4h_authoring", {_literal(marker)})
asset = stage.DefinePrim(path + "/Asset", "Xform")
asset.GetReferences().AddReference(usd_path)
xform = UsdGeom.XformCommonAPI(wrapper)
xform.SetTranslate(Gf.Vec3d(*{_literal(args.position)}))
xform.SetRotate(
    Gf.Vec3f(*{_literal(args.rotation)}),
    UsdGeom.XformCommonAPI.RotationOrderXYZ,
)
xform.SetScale(Gf.Vec3f(*{_literal(args.scale)}))
{physics_code}
app_utils.update_app(steps={args.steps})
bounds = UsdGeom.BBoxCache(
    Usd.TimeCode.Default(),
    [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
    useExtentsHint=True,
).ComputeWorldBound(wrapper).ComputeAlignedRange()
print("bounds_min=" + str(tuple(bounds.GetMin())))
print("bounds_max=" + str(tuple(bounds.GetMax())))
{size_validation}
""" + (_facing_tail(args.prim_path) + _visible_tail(args.prim_path, steps=args.steps) if finish else "")


def _attached_cameras_code(args: argparse.Namespace, preset) -> str:
    statements: list[str] = []
    for attached in preset.attached_cameras:
        width, height = attached.resolution
        qx, qy, qz, qw = attached.rotation_opengl_xyzw
        statements.append(
            f"""
camera_parent_path = path + "/" + {attached.relative_parent_path!r}
camera_parent = stage.GetPrimAtPath(camera_parent_path)
if not camera_parent or not camera_parent.IsValid():
    raise RuntimeError("missing attached-camera parent: " + camera_parent_path)
camera_path = camera_parent_path + "/" + {attached.prim_name!r}
stage.RemovePrim(camera_path)
camera = UsdGeom.Camera.Define(stage, camera_path)
camera_xform = UsdGeom.Xformable(camera.GetPrim())
camera_xform.ClearXformOpOrder()
camera_xform.AddTranslateOp().Set(Gf.Vec3d(*{_literal(attached.position_m)}))
camera_xform.AddOrientOp().Set(
    Gf.Quatf({qw}, Gf.Vec3f({qx}, {qy}, {qz}))
)
camera.GetFocalLengthAttr().Set({attached.focal_length})
camera.GetFocusDistanceAttr().Set({attached.focus_distance})
camera.GetHorizontalApertureAttr().Set({attached.horizontal_aperture})
camera.GetVerticalApertureAttr().Set({attached.horizontal_aperture * height / width})
camera.GetClippingRangeAttr().Set(Gf.Vec2f(*{_literal(attached.clipping_range_m)}))
print("attached_camera={attached.alias}:" + camera_path)
"""
        )
    return "".join(statements)


def _refuse_managed_robot_code(path: str) -> str:
    """Kit-side: add nothing at a robot the running scene simulates. With its prims replaced under the simulation every
    later set-joints failed with "Failed to set DOF positions in backend" (NVBug 7184853, WF-AI-078). Also after a
    ``remove``: the session still simulates the robot it was opened with."""
    return f"""
import re
from i4h_arena.ui.live import current_env
env = current_env()
if env is not None and any(re.fullmatch(robot.cfg.prim_path, {path.rstrip("/")!r})
                           for robot in getattr(env.scene, "articulations", {{}}).values()):
    raise RuntimeError(
        "this session simulates a robot at " + {path!r} + ", and adding something there would break its joint control. "
        "Nothing was changed. Pose the robot with set-joints, move it with set-transform, and list its prims with "
        "inspect. To put another one there, remove it, and when the user asks to save, bake, stop and reopen first."
    )
"""


def _guarded(build):
    """``build``'s code, run only where no simulated robot stands."""
    return lambda args: _refuse_managed_robot_code(args.prim_path) + build(args)


def _add_known_asset_code(args: argparse.Namespace) -> str:
    preset = authoring_asset(args.asset)
    if preset.embodiment is not None:
        expected_path = f"/World/envs/env_0/{preset.embodiment.runtime_prim_path}"
        if args.prim_path.rstrip("/") != expected_path:
            raise ValueError(
                f"robot preset {args.asset!r} must use runtime path {expected_path!r}; " f"got {args.prim_path!r}"
            )
        roll, pitch, _ = (math.radians(angle) for angle in args.rotation or preset.rotation_deg)
        if math.cos(roll) * math.cos(pitch) < math.cos(math.radians(30.0)) and not args.tilted:
            raise ValueError(f"the robot would not stand with this rotation. Nothing was added. {TILT_HINT}")
    args.authoring_marker = _authoring_marker(
        args,
        kind="known_asset",
        preset=args.asset,
    )
    args.usd_path = preset.usd_path
    args.scale = preset.scale
    args.rotation = args.rotation if args.rotation is not None else preset.rotation_deg
    args.expected_size = _expected_rotated_size(
        preset.canonical_size_m,
        catalog_rotation=preset.rotation_deg,
        authored_rotation=args.rotation,
    )
    args.physics = preset.physics
    args.mass = preset.mass_kg
    robot_pose = ""
    if preset.embodiment is not None:
        robot_pose = f"""
from i4h_arena.authoring_joints import initialize_robot_preview
initialize_robot_preview(stage.GetPrimAtPath(path), {args.asset!r})
"""
    asset_code = _add_usd_code(args, finish=not (preset.attached_cameras or robot_pose)) + robot_pose
    if not preset.attached_cameras:
        return asset_code + (
            _facing_tail(args.prim_path) + _visible_tail(args.prim_path, steps=args.steps) if robot_pose else ""
        )
    return (
        asset_code
        + _facing_tail(args.prim_path)
        + _attached_cameras_code(args, preset)
        + _visible_tail(args.prim_path, steps=args.steps)
    )


# Kit-side: set a prim's local translate / XYZ rotation / scale, through XformCommonAPI when its op stack allows it,
# otherwise through the prim's own translate, orient or rotate and scale ops (a robot's root carries an orient op,
# which XformCommonAPI cannot edit and silently refuses). Raises when neither applies.
SET_LOCAL_POSE = """
def set_local_pose(prim, translate=None, rotate_xyz=None, scale=None):
    common = UsdGeom.XformCommonAPI(prim)
    done = True
    if translate is not None:
        done = common.SetTranslate(Gf.Vec3d(*translate)) and done
    if rotate_xyz is not None:
        done = common.SetRotate(Gf.Vec3f(*rotate_xyz), UsdGeom.XformCommonAPI.RotationOrderXYZ) and done
    if scale is not None:
        done = common.SetScale(Gf.Vec3f(*scale)) and done
    if done:
        return
    ops = {op.GetOpType(): op for op in UsdGeom.Xformable(prim).GetOrderedXformOps()}
    kinds = UsdGeom.XformOp
    if rotate_xyz is not None:
        rotation = (Gf.Rotation(Gf.Vec3d(1, 0, 0), rotate_xyz[0]) * Gf.Rotation(Gf.Vec3d(0, 1, 0), rotate_xyz[1])
                    * Gf.Rotation(Gf.Vec3d(0, 0, 1), rotate_xyz[2]))
    if set(ops) == {kinds.TypeTransform}:  # a camera from camera-from-view carries one matrix
        op = ops[kinds.TypeTransform]
        pose = Gf.Transform(op.Get())
        if translate is not None:
            pose.SetTranslation(Gf.Vec3d(*translate))
        if rotate_xyz is not None:
            pose.SetRotation(rotation)
        if scale is not None:
            pose.SetScale(Gf.Vec3d(*scale))
        op.Set(pose.GetMatrix())
        return
    if translate is not None:
        op = ops.get(kinds.TypeTranslate)
        if op is None:
            raise RuntimeError("cannot set the translation of " + str(prim.GetPath()) + ": no translate op")
        op.Set(type(op.Get())(*translate) if op.Get() is not None else Gf.Vec3d(*translate))
    if rotate_xyz is not None:
        if kinds.TypeOrient in ops:
            op = ops[kinds.TypeOrient]
            quat = rotation.GetQuat()
            op.Set(type(op.Get())(quat.GetReal(), *quat.GetImaginary()) if op.Get() is not None else Gf.Quatd(quat))
        elif kinds.TypeRotateXYZ in ops:
            ops[kinds.TypeRotateXYZ].Set(Gf.Vec3f(*rotate_xyz))
        else:
            raise RuntimeError("cannot set the rotation of " + str(prim.GetPath()) + ": no orient or rotateXYZ op")
    if scale is not None:
        op = ops.get(kinds.TypeScale)
        if op is None:
            raise RuntimeError("cannot set the scale of " + str(prim.GetPath()) + ": no scale op")
        op.Set(type(op.Get())(*scale) if op.Get() is not None else Gf.Vec3f(*scale))


def check_local_pose(prim, translate=None, rotate_xyz=None, scale=None):
    # The edit is done only when the prim's measured local transform is the requested one.
    matrix = UsdGeom.Xformable(prim).GetLocalTransformation(Usd.TimeCode.Default())
    measured = Gf.Transform(matrix)
    problems = []
    if translate is not None:
        got = measured.GetTranslation()
        if max(abs(got[i] - translate[i]) for i in range(3)) > 1e-4:
            problems.append("translation " + str(tuple(round(v, 4) for v in got)) + " not " + str(tuple(translate)))
    if scale is not None:
        got = measured.GetScale()
        if max(abs(got[i] - scale[i]) for i in range(3)) > 1e-4:
            problems.append("scale " + str(tuple(round(v, 4) for v in got)) + " not " + str(tuple(scale)))
    if rotate_xyz is not None:
        wanted = (Gf.Rotation(Gf.Vec3d(1, 0, 0), rotate_xyz[0]) * Gf.Rotation(Gf.Vec3d(0, 1, 0), rotate_xyz[1])
                  * Gf.Rotation(Gf.Vec3d(0, 0, 1), rotate_xyz[2])).GetQuat()
        got = measured.GetRotation().GetQuat()
        dot = abs(wanted.GetReal() * got.GetReal() + Gf.Dot(wanted.GetImaginary(), got.GetImaginary()))
        if dot < math.cos(math.radians(0.5)):
            problems.append("rotation differs from " + str(tuple(rotate_xyz)) + " deg XYZ")
    if problems:
        raise RuntimeError(str(prim.GetPath()) + " did not take the edit: measured " + "; ".join(problems)
                           + ". Nothing reports it as moved; inspect the prim and report the failure.")
"""


# WF-AI-004: `--rotation 0,-90,0`, meant as a turn to face the table, laid a G1 on the floor, and the agent reported it
# upright. Print a robot's tilt after each rotation, so that the output and the scene-edit record say so.
ROBOT_TILT = """
from pxr import UsdPhysics
if any(each.HasAPI(UsdPhysics.ArticulationRootAPI) for each in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())):
    up = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).TransformDir(Gf.Vec3d(0, 0, 1))
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, up.GetNormalized()[2]))))
    state = " upright" if tilt <= 30.0 else (
        " not upright: it leans or lies down. --rotation is roll,pitch,yaw in degrees; to turn a standing robot change "
        "only the third number (0,0,<yaw>), or use place-facing"
    )
    print("robot_tilt prim=" + path + " tilt_deg=" + str(round(tilt, 1)) + state)
"""


TILT_HINT = (
    "--rotation is roll,pitch,yaw in degrees; to turn a standing robot change only the third number (0,0,<yaw>), or "
    "use place-facing. Only when the user asked for a leaning or lying robot, repeat with --tilted"
)

# Refused, not only reported: told `0,180,0` stood a G1 on its head, the agent still baked it (WF-AI-004 at 33df4e24).
REFUSE_TILT = f"""
from pxr import UsdPhysics
if any(each.HasAPI(UsdPhysics.ArticulationRootAPI) for each in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())):
    turn = (Gf.Rotation(Gf.Vec3d(1, 0, 0), rotation[0]) * Gf.Rotation(Gf.Vec3d(0, 1, 0), rotation[1])
            * Gf.Rotation(Gf.Vec3d(0, 0, 1), rotation[2]))
    parent = UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    up = parent.TransformDir(turn.TransformDir(Gf.Vec3d(0, 0, 1))).GetNormalized()
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, up[2]))))
    if tilt > 30.0:
        raise RuntimeError("the robot would not stand: tilted " + str(round(tilt, 1)) + " deg. Nothing was changed. "
                           + {TILT_HINT!r})
"""


# WF-AI-004 at a32877b6 (NVBug 7184853): a G1 moved to the other side of the table with --position kept its yaw of 0 and
# looked away from it. Nothing printed said so, and the agent baked it as facing the table. After an edit that places
# something, print how far each robot (its front is +X, as for place-facing) is turned from each asset beside it.
ROBOT_FACING = """
import math
import omni.usd
from pxr import Gf, Usd, UsdGeom, UsdPhysics
def report_robot_facing(stage, path):
    now = Usd.TimeCode.Default()
    bounds = UsdGeom.BBoxCache(now, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], useExtentsHint=True)
    parent = stage.GetPrimAtPath(path).GetParent()
    poses = UsdGeom.XformCache(now)  # a parent may have no type
    to_world = poses.GetLocalToWorldTransform(parent)
    robots, assets = [], []
    for child in parent.GetChildren():
        parts = Usd.PrimRange(child, Usd.TraverseInstanceProxies())
        if any(each.HasAPI(UsdPhysics.ArticulationRootAPI) for each in parts):
            robots.append(child)
        elif not child.IsA(UsdGeom.Camera):
            box = bounds.ComputeWorldBound(child).ComputeAlignedRange()
            if not box.IsEmpty():
                assets.append((str(child.GetPath()), box.GetMidpoint()))
    for robot in robots:
        pose = poses.GetLocalToWorldTransform(robot)
        front, base = pose.TransformDir(Gf.Vec3d(1, 0, 0)).GetNormalized(), pose.ExtractTranslation()
        if math.hypot(front[0], front[1]) < 0.5:
            continue
        for name, middle in assets:
            away = Gf.Vec3d(middle[0] - base[0], middle[1] - base[1], 0)
            if away.GetLength() < 0.05:
                continue
            turn = math.degrees(math.atan2(away[1], away[0]) - math.atan2(front[1], front[0]))
            off = abs((turn + 180.0) % 360.0 - 180.0)
            local = to_world.GetInverse().TransformDir(away)
            yaw = math.degrees(math.atan2(local[1], local[0]))
            print("robot_facing prim=" + str(robot.GetPath()) + " asset=" + name + " off_deg=" + str(round(off, 1))
                  + ": --rotation 0,0," + str(round(yaw, 1) + 0.0) + " faces its centre")
"""


def _facing_tail(path: str) -> str:
    return f"{ROBOT_FACING}\nreport_robot_facing(omni.usd.get_context().get_stage(), {path!r})\n"


def _transform_code(args: argparse.Namespace) -> str:
    if args.position is None and args.rotation is None and args.scale is None:
        raise ValueError("set-transform requires --position, --rotation, or --scale")
    # Python literals, not JSON: an option left out is None in the Kit code, not the name `null`
    pose = (
        f"translate={_python_literal(args.position)}, rotate_xyz={_python_literal(args.rotation)}, "
        f"scale={_python_literal(args.scale)}"
    )
    refuse_tilt = ""
    if args.rotation is not None and not args.tilted:
        refuse_tilt = f"rotation = {_python_literal(args.rotation)}\n{REFUSE_TILT}"
    return (
        f"""
import math
import omni.usd
from isaacsim.core.experimental.utils import app as app_utils
from pxr import Gf, Usd, UsdGeom
{SET_LOCAL_POSE}
stage = omni.usd.get_context().get_stage()
path = {args.prim_path!r}
prim = stage.GetPrimAtPath(path)
if not prim or not prim.IsValid():
    raise RuntimeError("missing prim: " + path)
from i4h_arena.authoring_joints import mark_unsaved_part, sync_managed_root
{refuse_tilt}
set_local_pose(prim, {pose})
sync_managed_root(prim)
app_utils.update_app(steps={args.steps})
check_local_pose(prim, {pose})
owner = mark_unsaved_part(prim)
if owner:
    print("unsaved_part prim=" + path + ": this moved a part of " + owner + "; a bake keeps only that asset's own "
          "pose, so export-scene refuses it. Move " + owner + ", or add a room camera with camera-from-view")
"""
        + (ROBOT_TILT if args.rotation is not None else "")
        + _facing_tail(args.prim_path)
        + _visible_tail(args.prim_path, steps=args.steps)
    )


def _place_facing_code(args: argparse.Namespace) -> str:
    """Move a +X-forward robot to a set distance from the nearest edge of a target's live bounds, facing its centre.

    The pose math is the catalog's own (``spawn_pose_facing_rectangle``, ``nearest_rectangle_side``), sent to
    Kit as source so that the live edit and the code that bakes it agree. The robot keeps its base height and
    stays upright: only its translation and yaw change.
    """
    helpers = "\n\n".join(
        textwrap.dedent(inspect.getsource(function))
        for function in (nearest_rectangle_side, spawn_pose_facing_rectangle)
    )
    return (
        f"""
import math
import omni.usd
from isaacsim.core.experimental.utils import app as app_utils
from pxr import Gf, Usd, UsdGeom

{helpers}
{SET_LOCAL_POSE}

stage = omni.usd.get_context().get_stage()
path = {args.prim_path!r}
target_path = {args.target!r}
robot = stage.GetPrimAtPath(path)
target = stage.GetPrimAtPath(target_path)
for name, prim in ((path, robot), (target_path, target)):
    if not prim or not prim.IsValid():
        raise RuntimeError("missing prim: " + name)
now = Usd.TimeCode.Default()
bounds = UsdGeom.BBoxCache(now, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], useExtentsHint=True)
box = bounds.ComputeWorldBound(target).ComputeAlignedRange()
low, high = box.GetMin(), box.GetMax()
center = ((low[0] + high[0]) / 2.0, (low[1] + high[1]) / 2.0)
half = ((high[0] - low[0]) / 2.0, (high[1] - low[1]) / 2.0)
parent_to_world = UsdGeom.Xformable(robot.GetParent()).ComputeLocalToWorldTransform(now)
if abs(parent_to_world.ExtractRotationQuat().GetReal()) < 0.999999:
    raise RuntimeError("place-facing needs an unrotated parent for " + path)
base = UsdGeom.Xformable(robot).ComputeLocalToWorldTransform(now).ExtractTranslation()
side = {args.side!r} or nearest_rectangle_side(center_xy=center, half_extents_xy=half, point_xy=(base[0], base[1]))
position, rotation = spawn_pose_facing_rectangle(
    center_xy=center,
    half_extents_xy=half,
    edge_distance_m={args.edge_distance!r},
    base_z_m=float(base[2]),
    side=side,
)
yaw_deg = math.degrees(2.0 * math.atan2(rotation[2], rotation[3]))
local = tuple(parent_to_world.GetInverse().Transform(Gf.Vec3d(*position)))
set_local_pose(robot, translate=local, rotate_xyz=(0.0, 0.0, yaw_deg))
from i4h_arena.authoring_joints import sync_managed_root
sync_managed_root(robot)
app_utils.update_app(steps={args.steps})
check_local_pose(robot, translate=local, rotate_xyz=(0.0, 0.0, yaw_deg))
print("place_facing side=" + side + " edge_distance_m={args.edge_distance!r} yaw_deg=" + str(round(yaw_deg, 3)))
print("place_facing base_world=" + str(tuple(round(v, 4) for v in position)) + " rotation_xyzw=" + str(rotation))
print("place_facing target_center_xy=" + str(center) + " target_half_extents_xy=" + str(half))
"""
        + _facing_tail(args.prim_path)
        + _visible_tail(args.prim_path, steps=args.steps)
    )


def _robot_names() -> dict[str, str]:
    return {name: preset.embodiment.robot_name for name, preset in AUTHORING_ASSETS.items() if preset.embodiment}


def _robot_joint_prelude(path: str) -> str:
    """Kit-side: the live robot at ``path``, its registered robot name and whether Isaac Lab manages it."""
    return f"""
import json
import omni.usd
from isaacsim.core.experimental.utils import app as app_utils
from i4h_arena.authoring_joints import pose_usd_preview, robot_joint_positions, usd_joint_positions
from i4h_arena.ui.live import current_env
stage = omni.usd.get_context().get_stage()
path = {path!r}
prim = stage.GetPrimAtPath(path)
if not prim or not prim.IsValid():
    raise RuntimeError("missing prim: " + path)
robot_names = {_literal(_robot_names())}
marker_raw = prim.GetCustomDataByKey("i4h_authoring")
# the marker is stored as a JSON string (_authoring_marker); the export reader parses it the same way
marker = json.loads(marker_raw) if isinstance(marker_raw, str) and marker_raw else dict(marker_raw or {{}})
robot_name = robot_names.get(marker.get("preset"))
if robot_name is None:
    env = current_env()
    names = [name for name, robot in (env.scene.articulations.items() if env is not None else [])
             if __import__("re").fullmatch(robot.cfg.prim_path, path)]
    robot_name = names[0] if len(names) == 1 else None
if robot_name is None:
    raise RuntimeError(path + " is not a catalogued robot added with add-known-asset or a robot of the scene")
"""


def _joint_state_code(args: argparse.Namespace) -> str:
    return (
        _robot_joint_prelude(args.prim_path)
        + """
print("joint_positions " + json.dumps(robot_joint_positions(prim, robot_name), sort_keys=True))
print("configured_joint_positions " + json.dumps(robot_joint_positions(prim, robot_name, initial=True), sort_keys=True))
"""
    )


def _set_joints_code(args: argparse.Namespace) -> str:
    """Pose a robot by named joints: a USD preview through Arena's forward kinematics, a robot the scene manages
    through Isaac Lab's joint state; then read the measured joints back and refuse a pose that did not take."""
    requested = dict(args.joint)
    return (
        _robot_joint_prelude(args.prim_path)
        + f"""
requested = {_literal(requested)}
before = robot_joint_positions(prim, robot_name)
unknown = sorted(set(requested) - set(before))
if unknown:
    raise RuntimeError("unknown joints " + str(unknown) + "; this robot's joints are " + str(sorted(before)))
target = dict(before)
target.update(requested)
env = current_env()
robot = env.scene.articulations.get(robot_name) if env is not None else None
if robot is not None and __import__("re").fullmatch(robot.cfg.prim_path, path):
    import torch
    from i4h_arena.authoring_joints import _environment_row
    from i4h_arena.tensor_utils import to_torch
    row = _environment_row(env.scene, path)
    if row is None:
        raise RuntimeError("cannot tell which environment's robot is at " + path)
    limits = to_torch(robot.data.soft_joint_pos_limits)[row].detach().cpu().tolist()
    for index, name in enumerate(robot.joint_names):
        lower, upper = limits[index]
        if name in requested and not lower - 1e-6 <= requested[name] <= upper + 1e-6:
            raise RuntimeError("joint " + name + " = " + str(requested[name]) + " is outside its limits ["
                               + str(lower) + ", " + str(upper) + "]")
    current = to_torch(robot.data.joint_pos)[row : row + 1].clone()
    for index, name in enumerate(robot.joint_names):
        current[0, index] = float(target[name])
    robot.write_joint_position_to_sim_index(position=current, env_ids=torch.tensor([row], device=current.device))
    # The links (and the attached cameras export-scene measures) follow the joint state only after a forward pass,
    # as prepare_live_authoring does at bridge start; without it the snapshot kept the head camera where the previous
    # pose left it (NVBug 7184853, WF-AI-078 second save: 0.5 rad off, the waist yaw change).
    env.sim.forward()
    env.scene.update(0.0)
    from i4h_arena.authoring_joints import draw_managed_robots
    draw_managed_robots(env)
else:
    from i4h_arena.authoring_joints import pose_usd_preview_checked
    # limits first, and the links put back on a failed pose: a refused edit must leave nothing behind
    pose_usd_preview_checked(prim, target)
app_utils.update_app(steps={args.steps})
after = robot_joint_positions(prim, robot_name)
off = {{name: after[name] for name in requested if abs(after[name] - requested[name]) > 1e-3}}
if off:
    raise RuntimeError("the robot did not take the joint pose: measured " + json.dumps(off, sort_keys=True))
print("joint_positions_before " + json.dumps(before, sort_keys=True))
print("joint_positions " + json.dumps(after, sort_keys=True))
"""
        + _visible_tail(args.prim_path, steps=args.steps)
    )


def _joint_value(raw: str) -> tuple[str, float]:
    name, separator, value = raw.partition("=")
    if not separator or not name.strip():
        raise argparse.ArgumentTypeError("expected <joint name>=<value in radians or metres>")
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("expected a finite joint value")
    return name.strip(), number


def _scale_by_code(args: argparse.Namespace) -> str:
    return f"""
import omni.usd
from isaacsim.core.experimental.utils import app as app_utils
from pxr import Usd, UsdGeom
stage = omni.usd.get_context().get_stage()
path = {args.prim_path!r}
prim = stage.GetPrimAtPath(path)
if not prim or not prim.IsValid():
    raise RuntimeError("missing prim: " + path)
xform = UsdGeom.XformCommonAPI(prim)
current = xform.GetXformVectors(Usd.TimeCode.Default())[2]
xform.SetScale(current * {args.factor})
print("scale=" + str(tuple(current * {args.factor})))
""" + _visible_tail(args.prim_path, steps=args.steps)


def _add_cube_code(args: argparse.Namespace) -> str:
    size = args.size_xyz if args.size_xyz is not None else (args.size, args.size, args.size)
    marker = _authoring_marker(
        args,
        kind="cube",
        color=args.color,
        physics=args.physics,
        mass_kg=args.mass,
    )
    rigid_code = ""
    if args.physics == "rigid":
        mass_code = ""
        if args.mass is not None:
            mass_code = f"""
mass_api = UsdPhysics.MassAPI.Apply(cube.GetPrim())
mass_api.CreateMassAttr({args.mass})
"""
        rigid_code = f"""
UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
{mass_code}
"""
    return f"""
import omni.usd
from isaacsim.core.experimental.utils import app as app_utils
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
stage = omni.usd.get_context().get_stage()
path = {args.prim_path!r}
{RELEASE_VIEWPORT}
release_viewport(path)
stage.RemovePrim(path)
cube = UsdGeom.Cube.Define(stage, path)
cube.GetPrim().SetCustomDataByKey("i4h_authoring", {_literal(marker)})
cube.GetSizeAttr().Set(1.0)
xform = UsdGeom.XformCommonAPI(cube.GetPrim())
xform.SetTranslate(Gf.Vec3d(*{_literal(args.position)}))
xform.SetScale(Gf.Vec3f(*{_literal(size)}))
UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
{rigid_code}
material = UsdShade.Material.Define(stage, path + "/Looks/Material")
shader = UsdShade.Shader.Define(stage, path + "/Looks/Material/Shader")
shader.CreateIdAttr("UsdPreviewSurface")
shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
    Gf.Vec3f(*{_literal(args.color)})
)
shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
""" + _visible_tail(args.prim_path, steps=args.steps)


def _set_view_code(args: argparse.Namespace) -> str:
    return f"""
from isaacsim.core.experimental.utils import app as app_utils
from isaacsim.core.rendering_manager import ViewportManager
from omni.kit.viewport.utility import get_active_viewport
viewport = get_active_viewport()
viewport.camera_path = "/OmniverseKit_Persp"
ViewportManager.set_camera_view(
    "/OmniverseKit_Persp",
    eye={_literal(args.eye)},
    target={_literal(args.target)},
)
app_utils.update_app(steps={args.steps})
print("live_edit_complete view=/OmniverseKit_Persp")
"""


def _camera_from_view_code(args: argparse.Namespace) -> str:
    marker = _authoring_marker(
        args,
        kind="camera",
        alias=args.alias or _logical_name(args),
        resolution=(args.width, args.height),
    )
    return f"""
import omni.usd
from isaacsim.core.experimental.utils import app as app_utils
from omni.kit.viewport.utility import get_active_viewport
from pxr import Gf, Usd, UsdGeom
stage = omni.usd.get_context().get_stage()
viewport = get_active_viewport()
source_path = str(viewport.camera_path)
source = stage.GetPrimAtPath(source_path)
if not source or not source.IsValid():
    raise RuntimeError("missing active viewport camera: " + source_path)
target_path = {args.prim_path!r}
if (source_path + "/").startswith(target_path.rstrip("/") + "/"):
    raise RuntimeError(
        "the viewport is looking through " + source_path + ", which this command replaces. Frame the new view with "
        "set-view --eye <x,y,z> --target <x,y,z> first. Nothing was changed."
    )
stage.RemovePrim(target_path)
camera = UsdGeom.Camera.Define(stage, target_path)
camera.GetPrim().SetCustomDataByKey("i4h_authoring", {_literal(marker)})
source_camera = UsdGeom.Camera(source)
matrix = UsdGeom.Xformable(source).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
xform = UsdGeom.Xformable(camera.GetPrim())
xform.ClearXformOpOrder()
xform.AddTransformOp().Set(matrix)
focal_length = {args.focal_length!r}
if focal_length is None:
    focal_length = source_camera.GetFocalLengthAttr().Get()
focus_distance = {args.focus_distance!r}
if focus_distance is None:
    focus_distance = source_camera.GetFocusDistanceAttr().Get()
horizontal_aperture = {args.horizontal_aperture!r}
if horizontal_aperture is None:
    horizontal_aperture = source_camera.GetHorizontalApertureAttr().Get()
vertical_aperture = {args.vertical_aperture!r}
if vertical_aperture is None:
    vertical_aperture = source_camera.GetVerticalApertureAttr().Get()
clipping_range = {args.clipping_range!r}
if clipping_range is None:
    clipping_range = source_camera.GetClippingRangeAttr().Get()
camera.GetFocalLengthAttr().Set(focal_length)
camera.GetFocusDistanceAttr().Set(focus_distance)
camera.GetHorizontalApertureAttr().Set(horizontal_aperture)
camera.GetVerticalApertureAttr().Set(vertical_aperture)
camera.GetClippingRangeAttr().Set(Gf.Vec2f(*clipping_range))
""" + _visible_tail(args.prim_path, steps=args.steps)


def _attached_camera_paths() -> dict[str, list[dict[str, str]]]:
    """Each known asset's attached cameras: the live preview's path and the registered embodiment's.

    ``add-known-asset g1`` nests the robot USD below ``Asset``, so its head camera is live at
    ``Robot/Asset/head_link/RobotHeadCam``; the baked scene spawns the G1 embodiment, whose camera is at
    ``Robot/head_link/RobotHeadCam``.
    """
    return {
        name: [
            {
                "alias": camera.alias,
                "live": f"{camera.relative_parent_path}/{camera.prim_name}",
                "runtime": f"{camera.relative_parent_path.removeprefix('Asset/')}/{camera.prim_name}",
            }
            for camera in preset.attached_cameras
        ]
        for name, preset in sorted(AUTHORING_ASSETS.items())
        if preset.attached_cameras
    }


def _export_scene_code(args: argparse.Namespace) -> str:
    baseline_path = args.baseline
    if args.root_path is None and baseline_path is None:
        raise ValueError("export-scene requires --root-path when no workflow authoring baseline exists")
    # Where an attached camera may be: a live session holds the live preview or a reopened embodiment;
    # verify-bake's reopened scene must spawn the registered embodiment, so it passes ("runtime",).
    attached_keys = tuple(getattr(args, "attached_paths", ("live", "runtime")))
    verification = bool(getattr(args, "verification", False))
    return (
        """
import json
import os
import time
import omni.usd
from pxr import Gf, Usd, UsdGeom
stage = omni.usd.get_context().get_stage()
attached_by_preset = """
        + repr(_attached_camera_paths())
        + """
attached_keys = """
        + repr(attached_keys)
        + """
robot_names = """
        + repr({name: preset.embodiment.robot_name for name, preset in AUTHORING_ASSETS.items() if preset.embodiment})
        + """
verification = """
        + repr(verification)
        + """

from i4h_arena.authoring_joints import authoring_execution_state, world_pose
execution_state = authoring_execution_state(require_paused=True)


def camera_optics(camera):
    return {
        "focal_length": float(camera.GetFocalLengthAttr().Get()),
        "focus_distance": float(camera.GetFocusDistanceAttr().Get()),
        "horizontal_aperture": float(camera.GetHorizontalApertureAttr().Get()),
        "vertical_aperture": float(camera.GetVerticalApertureAttr().Get()),
        "clipping_range_m": [float(value) for value in camera.GetClippingRangeAttr().Get()],
    }


if not verification:
    from i4h_arena.authoring_joints import unsaved_parts
    parts = unsaved_parts(stage)
    if parts:
        raise RuntimeError(
            "export-scene: these parts of an asset were moved, and a bake keeps only the asset's own pose, so they "
            "would be lost: " + ", ".join(parts) + ". Remove and add the asset again (or reopen the scene) to put them "
            "back, then export; use a room camera for another view"
        )
seed_by_path = {}
baseline = {}
baseline_path = """
        + repr(baseline_path)
        + """
if baseline_path is not None:
    with open(baseline_path, encoding="utf-8") as stream:
        baseline = json.load(stream)
    if baseline.get("schema_version") != 1 or baseline.get("workflow") != """
        + repr(args.workflow)
        + """:
        raise RuntimeError("invalid authoring baseline: " + baseline_path)
    for seed in baseline.get("items", []):
        seed_by_path[seed["relative_prim_path"]] = seed
root_path = """
        + repr(args.root_path)
        + """ or baseline["environment_root"]
root = stage.GetPrimAtPath(root_path)
if not root or not root.IsValid():
    raise RuntimeError("missing environment root: " + root_path)
for prim in Usd.PrimRange(root):
    marker_raw = prim.GetCustomDataByKey("i4h_authoring")
    if not marker_raw:
        continue
    try:
        marker = json.loads(marker_raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("invalid i4h authoring marker on " + str(prim.GetPath())) from exc
    relative_path = str(prim.GetPath()).removeprefix(root_path + "/")
    seed_by_path[relative_path] = marker
items = []
for relative_path, marker in sorted(seed_by_path.items()):
    prim_path = root_path + "/" + relative_path
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        continue
    matrix = UsdGeom.Xformable(prim).GetLocalTransformation()
    transform = Gf.Transform(matrix)
    quat = transform.GetRotation().GetQuat()
    imag = quat.GetImaginary()
    item = dict(marker)
    item["prim_path"] = prim_path
    item["relative_prim_path"] = relative_path
    item["position_m"] = [float(value) for value in transform.GetTranslation()]
    item["rotation_xyzw"] = [
        float(imag[0]),
        float(imag[1]),
        float(imag[2]),
        float(quat.GetReal()),
    ]
    item["scale"] = [float(value) for value in transform.GetScale()]
    item.update(world_pose(prim))
    if marker["kind"] == "known_asset" and marker.get("preset") in robot_names:
        from i4h_arena.authoring_joints import robot_joint_positions
        item["joint_positions"] = robot_joint_positions(prim, robot_names[marker["preset"]])
        if verification:
            item["configured_joint_positions"] = robot_joint_positions(
                prim, robot_names[marker["preset"]], initial=True
            )
    if marker["kind"] == "camera":
        item.update(camera_optics(UsdGeom.Camera(prim)))
    attached = []
    preset_cameras = attached_by_preset.get(marker.get("preset"), []) if marker["kind"] == "known_asset" else []
    for camera_paths in preset_cameras:
        expected = prim_path + "/" + camera_paths[attached_keys[0]]
        record = {"alias": camera_paths["alias"], "prim_path": None, "expected": expected}
        for relative in dict.fromkeys(camera_paths[key] for key in attached_keys):
            camera_prim = stage.GetPrimAtPath(prim_path + "/" + relative)
            if camera_prim and camera_prim.IsValid() and camera_prim.GetTypeName() == "Camera":
                record = {"alias": camera_paths["alias"], "prim_path": str(camera_prim.GetPath())}
                record.update(camera_optics(UsdGeom.Camera(camera_prim)))
                record.update(world_pose(camera_prim))
                break
        attached.append(record)
    if attached:
        item["attached_cameras"] = attached
    items.append(item)
payload = {
    "schema_version": 1,
    "workflow": """
        + repr(args.workflow)
        + """,
    "environment_root": root_path,
    "items": items,
    "execution_state": execution_state,
    "exported_ns": time.time_ns(),
    "session_ns": """
        + repr(_running_session()[0])
        + """,
    "session_scene": """
        + repr(_running_session()[1])
        + """,
    "last_live_edit_ns": """
        + repr(_last_live_edit())
        + """,
    "camera_edits_ns": """
        + repr(_camera_edits())
        + """,
    "last_content_edit_ns": """
        + repr(_last_content_edit())
        + """,
}
if "world" in baseline:
    payload["world"] = baseline["world"]
output_path = """
        + repr(args.output_path)
        + """
parent = os.path.dirname(output_path)
if parent:
    os.makedirs(parent, exist_ok=True)
temporary = output_path + ".tmp"
with open(temporary, "w", encoding="utf-8") as stream:
    json.dump(payload, stream, indent=2, sort_keys=True)
    stream.write("\\n")
os.replace(temporary, output_path)
print(
    "live_export_complete workflow="
    + payload["workflow"]
    + " items="
    + str(len(items))
    + " output="
    + output_path
)
"""
    )


VLCHECK = "local-agent/vlcheck.py"
VLCHECK_SUFFIX = ".vlcheck.json"


def _vlcheck_record(image: Path) -> Path:
    return image.with_name(image.name + VLCHECK_SUFFIX)


def _vlcheck_ledger() -> Path:
    """The checks this helper wrote, one JSON line each (NVBug 7184853: a record the agent wrote itself is no check)."""
    return _bridge_state() / "vlcheck-ledger.jsonl"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_vlcheck_record(image: Path, record: dict, image_sha256: str | None = None) -> Path:
    """Keep a check beside its image, bound to the image bytes it judged, and note it in the ledger."""
    record = {**record, "image_sha256": image_sha256 or _sha256(image.read_bytes())}
    path = _vlcheck_record(image)
    text = json.dumps(record, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    ledger = _vlcheck_ledger()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"record": str(path.resolve()), "sha256": _sha256(text.encode("utf-8"))}) + "\n")
    return path


def _ledger_entries() -> dict[str, str]:
    """The latest record digest per record path: an earlier version put back at the same path is no check."""
    try:
        lines = _vlcheck_ledger().read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return {}
    entries: dict[str, str] = {}
    for line in lines:
        try:
            entry = json.loads(line)
            entries[str(entry["record"])] = str(entry["sha256"])
        except (ValueError, KeyError, TypeError):
            continue
    return entries


def _trusted_check(record: Path, ledger: dict[str, str] | None = None, run_dir: Path | None = None) -> dict | None:
    """A check this helper wrote for these image bytes, beside that image and in that run, else None.

    One rule for export-scene and verify-bake (NVBug 7184853).
    """
    try:
        text = record.read_text(encoding="utf-8")
        if (_ledger_entries() if ledger is None else ledger).get(str(record.resolve())) != _sha256(
            text.encode("utf-8")
        ):
            return None
        data = json.loads(text)
        image = Path(data["image"])
        camera = data.get("camera")
        if run_dir is not None and not record.resolve().is_relative_to(run_dir.resolve()):
            return None
        if (
            not isinstance(data, dict)
            or image.resolve() != record.resolve().with_name(record.name[: -len(VLCHECK_SUFFIX)])
            or not data.get("rubric")
            or (camera is not None and (not isinstance(camera, str) or not camera))
            or not image.is_file()
            or not image.stat().st_size
            or data.get("image_sha256") != _sha256(image.read_bytes())
        ):
            return None
        if data.get("status") == "verdict" and data.get("verdict"):
            return data
        if data.get("status") == "deferred":
            return data
    except (OSError, ValueError, KeyError, TypeError, UnicodeDecodeError):
        return None
    return None


def _viewport_framing(image: Path, *, checked: bool = True) -> dict | None:
    """Framing tied to these image bytes, from a checked record or Kit's fresh capture sidecar."""
    path = _vlcheck_record(image) if checked else image.with_name(image.name + ".viewport.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        framing = data.get("viewport") if checked else data
        if (
            not isinstance(framing, dict)
            or not isinstance(framing.get("camera"), str)
            or not framing["camera"]
            or not isinstance(framing.get("resolution"), list)
            or len(framing["resolution"]) != 2
            or any(type(value) is not int or value <= 0 for value in framing["resolution"])
            or framing.get("image_sha256") != hashlib.sha256(image.read_bytes()).hexdigest()
        ):
            return None
        return framing
    except (OSError, ValueError, AttributeError):
        return None


# A single capture's question is answered YES or NO first, so a reply that answers nothing (a refusal, "I couldn't
# find a suitable match ...", WF-AI-023 at afcd077e) is told apart from an observation and never counts as one.
SINGLE_IMAGE_ANSWER = (
    "\n\nLook at the image and answer the question above. Start your answer with YES or NO, then say in one or two "
    "sentences what in the image shows it."
)
ANSWERED = re.compile(r"^\W*(?:yes|no)\b", re.IGNORECASE)
# A pair's verdict is a line or sentence of its own ("VERDICT: MATCH", "MATCH."), or the word the reply starts with
# ("MISMATCH: the cube is gone"). The word inside prose is none: "The images do not MATCH." and "I cannot determine a
# MATCH." both hold it (NVBug 7184853).
VERDICT = re.compile(
    r"(?:^|(?<=[.!?\n]))[^\S\n]*[*_`#>\s-]*(?:(?:final\s+)?verdict\W{0,6})?(MATCH|MISMATCH)[*_`]*[^\S\n]*(?=[.!\n]|$)",
    re.MULTILINE,
)
LEADING_VERDICT = re.compile(r"^\W*(?:verdict\W{0,6})?(MATCH|MISMATCH)[*_`]*\s*[:,;\u2013\u2014-]", re.IGNORECASE)


NOTHING_WRONG = re.compile(
    r"\b(?:no|not an?|without(?: an?| any)?)(?: \w+)? mismatch\b|\bno missing\b|"
    r"\b(?:nothing|none|no (?:\w+ ){0,2}?(?:objects?|items?|parts?|elements?))"
    r"(?: (?:is|are|seems?|appears?(?: to be)?))? missing\b",
    re.IGNORECASE,
)
CONTRADICTS_MATCH = re.compile(
    r"\bmismatch\b|\b(?:no|not(?: an?)?|cannot|(?:do|does|did|ca)n['\u2019]t)(?: \w+)? match\b|\bmissing\b|"
    r"\b(?:is|are) (?:gone|absent|not (?:visible|present|there))\b|\bno longer\b|"
    r"\bonly (?:visible |present |shown )?in (?:the )?(?:first|second|image [12]|live|reopened)\b|"
    r"\bonly (?:in |visible in )?(?:the )?(?:first|second|image [12]|live|reopened)(?: \w+)? "
    r"(?:shows?|has|contains?|includes?)\b",
    re.IGNORECASE,
)


def compared_verdict(reply: str) -> str | None:
    """MATCH or MISMATCH when the reply gives exactly one of them as its verdict, else None."""
    found = set(VERDICT.findall(re.sub(r"(?i)\bverdict\b", "verdict", reply)))
    leading = LEADING_VERDICT.match(reply)
    if leading:
        found.add(leading[1].upper())
    verdict = found.pop() if len(found) == 1 else None
    # A reply that says MATCH and names a mismatch anywhere contradicts itself.
    # So does one whose verdict line says anything else ("VERDICT: NO MATCH"), or that misses an object.
    if verdict != "MATCH":
        return verdict
    if not all(re.match(r"\W*MATCH\b", line) for line in re.findall(r"(?im)\bverdict\b([^\n]*)", reply)):
        return None
    return None if CONTRADICTS_MATCH.search(NOTHING_WRONG.sub("", reply)) else verdict


def _answer_status(answer: dict[str, str], *, paired: bool) -> dict[str, str]:
    """A transport failure stays deferred; a reply with no YES/NO (one image) or no MATCH/MISMATCH (a pair) is
    unverified: kept with its text, it is neither a verdict nor the documented deferral."""
    if answer["status"] != "verdict":
        return answer
    if compared_verdict(answer["verdict"]) if paired else ANSWERED.search(answer["verdict"]):
        return answer
    return {
        "status": "unverified",
        "verdict": answer["verdict"],
        "error": "the vision model did not answer the question"
        + (" with one verdict, MATCH or MISMATCH" if paired else " with YES or NO"),
    }


def _vlcheck(images: list[Path], prompt: str) -> dict[str, str]:
    """The vision model's verdict on the images, or why there is none (status "deferred" or "unverified")."""
    paired = len(images) > 1
    answer = _vlcheck_once(images, prompt if paired else prompt + SINGLE_IMAGE_ANSWER)
    checked = _answer_status(answer, paired=paired)
    if checked["status"] == "unverified":  # one more try with the same images and question
        checked = _answer_status(
            _vlcheck_once(images, prompt if paired else prompt + SINGLE_IMAGE_ANSWER), paired=paired
        )
    return checked


def _vlcheck_once(images: list[Path], prompt: str) -> dict[str, str]:
    """One vision-model call: its reply (status "verdict") or why there is none (status "deferred")."""
    result = subprocess.run(
        [
            sys.executable,
            str(WORKFLOWS_ROOT / VLCHECK),
            *(arg for image in images for arg in ("--image", str(image))),
            "--prompt",
            prompt,
        ],
        cwd=WORKFLOWS_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    deferred = result.returncode != 0 or not result.stdout.strip()
    return {
        "status": "deferred" if deferred else "verdict",
        "verdict": "" if deferred else result.stdout.strip(),
        "error": (result.stderr.strip().splitlines() or ["no verdict"])[-1] if deferred else "",
    }


def _visual_check(args: argparse.Namespace) -> int:
    """Judge a fresh capture with the vision model and keep the verdict beside it (NVBug 7184853).

    The coding model cannot see images. Running ``vlcheck.py`` in the same call as the capture means a
    visible check cannot be skipped between them, and the record is what ``export-scene`` looks for.
    """
    if not args.check:
        return 0
    image = Path(args.output_path)
    judged = _sha256(image.read_bytes())  # the bytes vlcheck.py is about to read
    record = {
        "image": str(image),
        # The captured camera prim, which verify-bake --check pairs with the reopened scene's; None for a viewport.
        "camera": getattr(args, "prim_path", None),
        "rubric": args.check,
        "session_ns": _running_session()[0],
        **_vlcheck([image], args.check),
    }
    if _sha256(image.read_bytes()) != judged:
        raise SystemExit(f"{args.command}: {image} changed while it was being checked; capture it again")
    if args.command == "capture-viewport":
        record["viewport"] = _viewport_framing(image, checked=False)
    _write_vlcheck_record(image, record, judged)
    if record["status"] == "unverified":
        print(
            f"visual validation unverified: {record['error']} (it replied: {record['verdict'][:200]!r}); ask a "
            "clearer yes/no question with capture again, and never report it as checked"
        )
    elif record["status"] == "deferred":
        print(f"visual validation deferred: {record['error']}; report it as deferred, never as verified")
    else:
        print("vlcheck verdict: " + record["verdict"])
        if re.match(r"^\W*no\b", record["verdict"], re.IGNORECASE):
            print(
                "vlcheck NO is a recorded finding, not a failed command. If the view or the question is wrong (it asks "
                "for something the scene does not hold), correct it and check once more; then report the verdict as it "
                "is. export-scene needs a recorded check, not a YES."
            )
            # WF-AI-078 at 783e15de: the agent moved the room camera without turning it, guessed angles, removed it, and
            # the scene was saved without the camera the user asked for.
            if args.command == "capture-camera" and "/Robot/" not in args.prim_path:
                print(
                    f"To aim {args.prim_path}: set-view --eye <x,y,z> --target <x,y,z>, with a target such as the "
                    f"middle of the table top, then camera-from-view --prim-path {args.prim_path}. Repeat the "
                    "--alias, size and lens options it was made with, if any. It replaces the camera; do not guess "
                    "its angles with set-transform, and do not remove a camera the user asked for."
                )
            # WF-AI-078 at dc6862d8: asked whether "the robot head camera is visible", the head camera got a NO twice,
            # and the agent undid the pose the user had asked for.
            elif args.command == "capture-camera":
                print(
                    f"{args.prim_path} is the robot's own camera: it looks out from the robot and cannot show its own "
                    "head or camera. Ask what should lie in front of the robot. Keep the pose the user asked for: do "
                    "not change joints or the robot's place to get a YES."
                )
    print(f"vlcheck_record={_vlcheck_record(image)}")
    return 0


def _bridge_state() -> Path:
    return WORKFLOWS_ROOT / ".run" / "local-agent-bridge"


def _is_launcher(pid_file: Path) -> bool:
    """Whether this pid file's process runs and is the launcher bridge.sh recorded, not one that got its PID later."""
    try:
        pid = int(pid_file.read_text(encoding="utf-8"))
        os.kill(pid, 0)
    except (OSError, ValueError):
        return False
    try:
        recorded = pid_file.with_suffix(".pid-start").read_text(encoding="utf-8").strip()
        return not recorded or Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19] == recorded
    except (OSError, IndexError):
        return True  # a session started before the launcher's start time was recorded


def _require_prepared_scene() -> None:
    """Refuse while a bridge session's start is unfinished: its physics still runs, so the scene moves and cannot be
    exported, and the reset that ends the start would undo an edit (NVBug 7184853, WF-AI-023)."""
    for marker in sorted(_bridge_state().glob("*.preparing")):
        if not _is_launcher(marker.with_suffix(".pid")):
            continue  # that session is gone
        scene = marker.name.removesuffix(".preparing")
        raise SystemExit(
            f"the live scene {scene} is not ready: its start has not finished, so nothing ran. Run "
            f"./local-agent/bridge.sh start {scene} and wait for READY; it continues an interrupted start."
        )


def _live_edit_stamp() -> Path:
    """Touched by every edit to the live stage under the Local Agent; one bridge session serves port 8226."""
    return _bridge_state() / "live_edit.stamp"


def _content_edit_stamp() -> Path:
    """Touched by every live edit that can change what a camera shows: assets, primitives, transforms, scale and
    removals. A new camera from the viewport is a live edit but leaves every other camera's image as it was."""
    return _bridge_state() / "live_content_edit.stamp"


def _touch(*stamps: Path) -> None:
    if os.environ.get("I4H_LOCAL_AGENT") != "1":
        return
    for stamp in stamps:
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.touch()


def _mark_live_edit(args: argparse.Namespace) -> None:
    _touch(_live_edit_stamp(), _content_edit_stamp())


ENVIRONMENT_PRIM = re.compile(r"^/World/envs/env_0/[^/]")


def _require_environment_prim(args: argparse.Namespace) -> None:
    """Under the Local Agent, add prims only under the supported env_0 root: export-scene, and so the bake, reads only
    that root, and a prim beside it is lost at bake without a word (NVBug 7184853)."""
    if os.environ.get("I4H_LOCAL_AGENT") != "1" or ENVIRONMENT_PRIM.match(args.prim_path):
        return
    name = args.prim_path.rstrip("/").rsplit("/", 1)[-1] or "<Name>"
    raise SystemExit(
        f"{args.command}: {args.prim_path} is outside the environment root /World/envs/env_0, which is all "
        "export-scene bakes, so it would be lost at bake. Nothing was added. Use "
        f"--prim-path /World/envs/env_0/{name}."
    )


def _mark_prim_added(args: argparse.Namespace) -> None:
    _require_environment_prim(args)
    _mark_live_edit(args)


def _mark_camera_added(args: argparse.Namespace) -> None:
    """A camera added from the viewport needs a visual check of its own, but does not void earlier checks of
    other cameras: it changes no geometry they see (NVBug 7184853). Aimed again under its name, it needs a new one."""
    _require_environment_prim(args)
    _touch(_live_edit_stamp())
    if os.environ.get("I4H_LOCAL_AGENT") != "1":
        return  # edits are stamped only under the Local Agent
    edits = {**_camera_edits(), args.prim_path.rstrip("/"): _last_live_edit()}
    target = _bridge_state() / "camera-edits.json"
    written = target.with_suffix(f".{os.getpid()}.tmp")  # a write that fails leaves the earlier times as they were
    written.write_text(json.dumps(edits) + "\n", encoding="utf-8")
    os.replace(written, target)


def _camera_edits() -> dict[str, int]:
    """When the Local Agent last made each camera from the view (ns)."""
    try:
        edits = json.loads((_bridge_state() / "camera-edits.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return edits if isinstance(edits, dict) else {}


def _visual_check_dir(args: argparse.Namespace) -> Path:
    """The run directory of the scene's bridge session, or else the directory the export is written to."""
    recorded = _bridge_state() / f"{args.workflow}.run-dir"
    try:
        text = recorded.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        text = ""
    if text and Path(text).is_dir():
        return Path(text).resolve()
    return Path(args.output_path).resolve().parent


def _vlcheck_records(run_dir: Path) -> list[Path]:
    """The run directory's ``--check`` records, in it and its direct subdirectories, never the whole checkout.

    Never from ``verify_bake/``, where verify-bake writes the reopened captures: a live check there could be
    overwritten by the reopened image it is compared with.
    """
    records = [*run_dir.glob("*" + VLCHECK_SUFFIX), *run_dir.glob("*/*" + VLCHECK_SUFFIX)]
    return [record for record in records if record.parent.name != "verify_bake" or record.parent.parent != run_dir]


def _last_live_edit() -> int:
    """When the Local Agent last edited the live stage (ns), or 0 when no edit was stamped."""
    try:
        return _live_edit_stamp().stat().st_mtime_ns
    except OSError:
        return 0


def _last_content_edit() -> int:
    """When the Local Agent last changed what a camera shows in the live stage (ns), or 0 when no such edit."""
    try:
        return _content_edit_stamp().stat().st_mtime_ns
    except OSError:
        return 0


def _capture_checks(run_dir: Path) -> list[tuple[int, str | None, Path]]:
    """(mtime, camera prim or None for a viewport, image) of the checks this helper wrote."""
    checks = []
    ledger = _ledger_entries()
    for record in _vlcheck_records(run_dir):
        data = _trusted_check(record, ledger, run_dir)
        if data is None or "camera" not in data:
            continue
        try:
            image = Path(data["image"])
            camera = data["camera"]
            # A fresh sidecar cannot make an old image current, for a camera as for a viewport.
            mtime = min(record.stat().st_mtime_ns, image.stat().st_mtime_ns)
        except (OSError, KeyError, TypeError):
            continue
        checks.append((mtime, camera.rstrip("/") if camera else None, image))
    return checks


def _require_snapshot_in_run_dir(args: argparse.Namespace, run_dir: Path) -> None:
    """Write a bake's snapshot into the live session's run directory (NVBug 7184853).

    export-scene accepts the attached cameras' checks from the session's run directory, but verify-bake looks for
    the live captures beside the snapshot, so a snapshot written anywhere else can never be verified. The scene-edit
    skill exports into ``$(./local-agent/bridge.sh rundir <scene>)``.
    """
    output_dir = Path(args.output_path).resolve().parent
    recorded = _bridge_state() / f"{args.workflow}.run-dir"
    if not recorded.is_file() or output_dir == run_dir:
        return
    raise SystemExit(
        f"export-scene: a bake's snapshot belongs in the live session's run directory {run_dir}, where its visual "
        f"checks are; verify-bake compares the reopened scene with the captures beside the snapshot, so nothing was "
        f'written to {output_dir}. Export with --output-path "$(./local-agent/bridge.sh rundir {args.workflow})'
        f'/live_scene.json" and pass that file to authoring_info.py snapshot and verify-bake.'
    )


def _require_visual_check(args: argparse.Namespace) -> None:
    """Under the Local Agent, bake only a scene a capture was checked in since its last edit (NVBug 7184853).

    Only checks this helper wrote count (``_trusted_check``): a record the agent wrote itself, or one whose image
    changed, is no check. A deferred check is run again here, so a vision model that answers now gives its verdict
    instead of an old "deferred".
    """
    if os.environ.get("I4H_LOCAL_AGENT") != "1":
        return
    run_dir = _visual_check_dir(args)
    _require_snapshot_in_run_dir(args, run_dir)
    records = _vlcheck_records(run_dir)
    last_edit = _last_live_edit()
    ledger = _ledger_entries()
    fresh = []
    for record in records:
        data = _trusted_check(record, ledger, run_dir)
        try:
            if (
                data is not None
                and record.stat().st_mtime_ns >= last_edit
                and Path(data["image"]).stat().st_mtime_ns >= last_edit
            ):
                fresh.append((record.stat().st_mtime_ns, record, data))
        except (OSError, KeyError, TypeError):
            continue
    if not fresh:
        if records and not any(_trusted_check(record, ledger, run_dir) for record in records):
            found = "no visual check made by live_scene_edit.py"
        else:
            found = "only checks older than the last live edit" if records else "no visual check"
        raise SystemExit(
            f"export-scene: {found} in {run_dir}. Capture the live scene into this run directory with "
            "`live_scene_edit.py capture-camera ... --check '<bounded rubric>'` (or capture-viewport) first; it "
            "runs local-agent/vlcheck.py and records the verdict, or that visual validation is deferred."
        )
    if all(data.get("status") == "deferred" for _, _, data in fresh):
        _, record, data = max(fresh, key=lambda item: item[0])
        image = Path(data["image"])
        again = _vlcheck([image], data["rubric"])
        if _sha256(image.read_bytes()) != data["image_sha256"]:
            raise SystemExit(f"export-scene: {image} changed while its check was run again; capture it again")
        if again["status"] == "verdict":
            _write_vlcheck_record(image, {**data, **again}, data["image_sha256"])
            print(f"visual check run again at export: vlcheck verdict: {again['verdict']}")
        else:
            print(f"visual validation still deferred at export: {again['error']}; report it as deferred, not verified")


def _preset_camera_optics(preset: str | None, alias: str) -> dict | None:
    """The optics a known asset's preset gives its attached camera ``alias``, as ``export-scene`` records them."""
    asset = AUTHORING_ASSETS.get(preset or "")
    for camera in asset.attached_cameras if asset else ():
        if camera.alias == alias:
            width, height = camera.resolution
            return {
                "focal_length": camera.focal_length,
                "focus_distance": camera.focus_distance,
                "horizontal_aperture": camera.horizontal_aperture,
                "vertical_aperture": camera.horizontal_aperture * height / width,
                "clipping_range_m": list(camera.clipping_range_m),
            }
    return None


def _wrong_optics_remedy(item: dict, camera: dict) -> str:
    """Which lookup found an attached camera with other optics, and the remedy for that one."""
    found = camera["prim_path"].rstrip("/")
    for paths in _attached_camera_paths().get(item.get("preset") or "", []):
        if paths["alias"] != camera["alias"]:
            continue
        if found.endswith("/" + paths["live"]):
            return (
                "This is the live preview's camera (add-known-asset): re-add the asset with "
                "`live_scene_edit.py add-known-asset`, which creates it with the preset's optics."
            )
        if found.endswith("/" + paths["runtime"]):
            preview = found.removesuffix(paths["runtime"]) + paths["live"]
            return (
                f"This is the registered embodiment's camera path; the live preview's own camera ({preview}) "
                "was not found. If you added a live preview with add-known-asset, its camera was removed and this "
                "one is left over from the embodiment it replaced: re-add the asset with `live_scene_edit.py "
                "add-known-asset`. If the scene spawns the registered embodiment, reopen the scene."
            )
    return (
        "Re-add the asset with `live_scene_edit.py add-known-asset`, which creates the camera with the preset's optics."
    )


def _require_attached_cameras(args: argparse.Namespace) -> int:
    """Refuse a snapshot in which a known asset lacks a camera its preset attaches, or has it with other optics.

    NVBug 7184853.

    The G1's head camera is what its policies see; a bake without it loses the ``head`` camera. Under the
    Local Agent each attached camera also needs a ``capture-camera --check`` of it made after the last edit.
    """
    output = Path(args.output_path)
    if not output.is_file():
        raise SystemExit(f"export-scene: the live session wrote no snapshot at {output}")
    snapshot = json.loads(output.read_text(encoding="utf-8"))
    attached = [(item, camera) for item in snapshot.get("items", []) for camera in item.get("attached_cameras", [])]
    missing = [
        f"{item['relative_prim_path']} ({item.get('preset')}): no {camera['alias']} camera at {camera['expected']}"
        for item, camera in attached
        if camera.get("prim_path") is None
    ]
    if missing:
        output.unlink()
        raise SystemExit(
            "export-scene: a known asset lacks the camera its preset attaches, so nothing was written:\n  "
            + "\n  ".join(missing)
            + "\nFor a live preview, re-add the asset with `live_scene_edit.py add-known-asset`, which creates the "
            "camera. For a scene that spawns the registered embodiment, declare the camera in "
            f"arena/i4h_arena/scenes/manifest/{args.workflow}.yaml and reopen it. Then check the camera with "
            "`capture-camera --check` and export again."
        )
    # Kit recreates a removed camera that a viewport or render product still points at, with USD's default optics
    # (focal length 50, clipping 1 to 1e6), so a camera at the expected path is not enough (NVBug 7184853).
    wrong = []
    for item, camera in attached:
        preset = _preset_camera_optics(item.get("preset"), camera["alias"])
        differing = [
            f"{key} {camera.get(key)} (preset {preset[key]})"
            for key in CAMERA_OPTICS
            if preset and _differs(preset[key], camera.get(key), 0.01)
        ]
        if differing:
            wrong.append(
                f"{item['relative_prim_path']} ({item.get('preset')}): {camera['alias']} camera at "
                f"{camera['prim_path']} has " + ", ".join(differing) + "\n    " + _wrong_optics_remedy(item, camera)
            )
    if wrong:
        output.unlink()
        raise SystemExit(
            "export-scene: a known asset's attached camera does not have its preset's optics, so nothing was "
            "written:\n  "
            + "\n  ".join(wrong)
            + "\nKit recreates a removed camera that a viewport or sensor still uses, with USD's default optics. "
            "After the fix, check the camera with `capture-camera --check` and export again."
        )
    if os.environ.get("I4H_LOCAL_AGENT") == "1":
        # A camera's check stays valid until an edit changes what it shows; a new room camera does not. WF-AI-078 at
        # 9adcaa45: the robot was moved after the room camera's check, only the head camera was checked again, and
        # verify-bake could then call the saved room view neither equal nor different.
        run_dir, last_edit, edits = _visual_check_dir(args), _last_content_edit(), _camera_edits()
        session = _running_session()[0]

        def checked(camera: str) -> bool:  # by the rule verify-bake will apply to the same picture
            image, stale = _live_capture(run_dir, camera, max(last_edit, edits.get(camera, 0)), session=session)
            return image is not None and not stale

        unchecked = [
            f"{item['relative_prim_path']}:{camera['alias']} ({camera['prim_path']})"
            for item, camera in attached
            if not checked(camera["prim_path"].rstrip("/"))
        ]
        exported = json.loads(output.read_text(encoding="utf-8"))
        for item in exported.get("items", []):
            path = f"{exported['environment_root'].rstrip('/')}/{item['relative_prim_path']}"
            if item.get("kind") == "camera" and not checked(path):
                unchecked.append(f"{item['relative_prim_path']} ({path})")
        if unchecked:
            output.unlink()
            raise SystemExit(
                "export-scene: no visual check of a camera since the last live edit, so nothing was "
                "written:\n  "
                + "\n  ".join(unchecked)
                + "\nCapture each with `live_scene_edit.py capture-camera --prim-path <that prim> --output-path "
                "<run dir>/<name>.png --check 'Is the table in front of the robot, within reach?'` (your own yes/no "
                "question about the scene) and export again."
            )
    if os.environ.get("I4H_LOCAL_AGENT") == "1":
        # authoring_info.py snapshot grants an apply only for a file this export wrote after its checks passed.
        receipt = _bridge_state() / f"{args.workflow}.export"
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(
            json.dumps({"snapshot": str(output.resolve()), "sha256": _sha256(output.read_bytes())}) + "\n",
            encoding="utf-8",
        )
    for item, camera in attached:
        print(f"attached_camera {item['relative_prim_path']}:{camera['alias']}={camera['prim_path']}")
    return 0


def _quaternion_angle_deg(first: list[float], second: list[float]) -> float:
    dot = abs(sum(a * b for a, b in zip(first, second, strict=True)))
    norm = math.sqrt(sum(a * a for a in first) * sum(b * b for b in second)) or 1.0
    return math.degrees(2.0 * math.acos(min(1.0, dot / norm)))


CAMERA_OPTICS = ("focal_length", "focus_distance", "horizontal_aperture", "vertical_aperture", "clipping_range_m")


def _differs(live: float | list[float], baked: float | list[float] | None, relative: float) -> bool:
    live = live if isinstance(live, list) else [live]
    baked = baked if isinstance(baked, list) else [baked]
    return len(baked) != len(live) or any(
        b is None or abs(a - b) > relative * max(abs(a), 1e-6) for a, b in zip(live, baked, strict=True)
    )


def compare_world_poses(expected: dict, actual: dict, name: str, position_m: float, rotation_deg: float) -> list[str]:
    """Compare measured world poses, rejecting absent/invalid evidence rather than assuming a match."""
    differences = []
    for key, size in (("world_position_m", 3), ("world_rotation_xyzw", 4)):
        live, reopened = expected.get(key), actual.get(key)
        if any(
            not isinstance(value, list)
            or len(value) != size
            or any(not isinstance(x, int | float) or not math.isfinite(x) for x in value)
            for value in (live, reopened)
        ):
            differences.append(f"{name}: missing or invalid {key}; export a fresh paused snapshot")
            continue
        if size == 3:
            differs = math.dist(live, reopened) > position_m
        else:
            differs = (
                sum(x * x for x in live) < 1e-12
                or sum(x * x for x in reopened) < 1e-12
                or _quaternion_angle_deg(live, reopened) > rotation_deg
            )
        if differs:
            differences.append(f"{name}: {key} {reopened}, live {live}")
    return differences


def compare_snapshots(
    expected: dict,
    actual: dict,
    *,
    position_m: float = 0.005,
    rotation_deg: float = 1.0,
    relative: float = 0.01,
    joint_position: float = 0.001,
    configured_joints: bool = False,
) -> list[str]:
    """Differences between the exported live scene and the reopened, baked one, one line each."""
    reopened = {item["relative_prim_path"]: item for item in actual.get("items", [])}
    expected_paths = {item["relative_prim_path"] for item in expected.get("items", [])}
    mismatches = [f"{path}: unexpected in the reopened scene" for path in sorted(reopened.keys() - expected_paths)]
    for item in expected.get("items", []):
        path = item["relative_prim_path"]
        other = reopened.get(path)
        if other is None:
            mismatches.append(f"{path}: missing from the reopened scene")
            continue
        if not configured_joints:
            offset = max(abs(a - b) for a, b in zip(item["position_m"], other["position_m"], strict=True))
            if offset > position_m:
                mismatches.append(f"{path}: position {other['position_m']} m, live {item['position_m']} m")
            angle = _quaternion_angle_deg(item["rotation_xyzw"], other["rotation_xyzw"])
            if angle > rotation_deg:
                mismatches.append(f"{path}: rotation differs by {angle:.1f} deg (xyzw {other['rotation_xyzw']})")
        preset = AUTHORING_ASSETS.get(item.get("preset")) if item["kind"] == "known_asset" else None
        if preset is not None and preset.embodiment is not None:
            live_joints, baked_joints = (
                item.get("joint_positions"),
                other.get("configured_joint_positions" if configured_joints else "joint_positions"),
            )
            if not live_joints:
                mismatches.append(f"{path}: live snapshot lacks joint_positions; export a fresh snapshot")
            elif not baked_joints and configured_joints:
                mismatches.append(
                    f"{path}: reopened robot has no configured_joint_positions, so its default pose is not known: "
                    "no articulation of the scene is at this path"
                )
            elif not baked_joints:
                mismatches.append(f"{path}: reopened robot lacks joint_positions")
            else:
                for name in sorted(live_joints.keys() - baked_joints.keys()):
                    mismatches.append(f"{path}: joint {name} missing from the reopened robot")
                for name in sorted(baked_joints.keys() - live_joints.keys()):
                    mismatches.append(f"{path}: unexpected joint {name} in the reopened robot")
                for name in sorted(live_joints.keys() & baked_joints.keys()):
                    live, baked = live_joints[name], baked_joints[name]
                    if not math.isfinite(live) or not math.isfinite(baked) or abs(live - baked) > joint_position:
                        mismatches.append(f"{path}: joint {name} position {baked}, live {live} (radians/metres)")
        if configured_joints:
            continue
        mismatches.extend(compare_world_poses(item, other, path, position_m, rotation_deg))
        for key in ("scale", *CAMERA_OPTICS):
            if key in item and _differs(item[key], other.get(key), relative):
                mismatches.append(f"{path}: {key} {other.get(key)}, live {item[key]}")
        reopened_cameras = {camera["alias"]: camera for camera in other.get("attached_cameras", [])}
        for camera in item.get("attached_cameras", []):
            baked_camera = reopened_cameras.get(camera["alias"], {})
            if baked_camera.get("prim_path") is None:
                mismatches.append(
                    f"{path}: attached {camera['alias']} camera missing from the reopened scene "
                    "(bake the registered embodiment and declare the camera in the scene manifest)"
                )
                continue
            mismatches.extend(
                compare_world_poses(camera, baked_camera, f"{path}:{camera['alias']}", position_m, rotation_deg)
            )
            for key in CAMERA_OPTICS:
                if key in camera and _differs(camera[key], baked_camera.get(key), relative):
                    mismatches.append(
                        f"{path}: {camera['alias']} camera {key} {baked_camera.get(key)}, live {camera[key]}"
                    )
    return mismatches


def _verify_bake_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    snapshot = Path(args.snapshot).resolve()
    return snapshot.with_name("reopened_scene.json"), snapshot.with_name("verify_bake.json")


def _session_started(pid_file: Path) -> int | None:
    """When bridge.sh launched the session of this pid file (ns), or None when it is not running."""
    try:
        return pid_file.stat().st_mtime_ns if _is_launcher(pid_file) else None
    except OSError:
        return None


def _reopened_since(workflow: str, snapshot: Path) -> int | None:
    """When the session verify-bake talks to was launched, or None without a session of bridge.sh.

    A scene can be started under its workflow's name and exported under its scene id (locomanip_push_cart, g1_cart):
    the snapshot names the session it came from. The session of any other scene is refused, because one with the same
    objects at the same places would pass.
    """
    own = _session_started(_bridge_state() / f"{workflow}.pid")
    if own is not None:
        return own
    started, scene = _running_session()
    try:
        exported_from = json.loads(snapshot.read_text(encoding="utf-8")).get("session_scene")
    except (OSError, ValueError, AttributeError):
        exported_from = None
    if started is not None and exported_from and scene != exported_from:
        raise SystemExit(
            f"verify-bake: the running session is {scene}, not {workflow}, so nothing was verified. Run "
            f"./local-agent/bridge.sh stop {scene}, then ./local-agent/bridge.sh start {exported_from}, then repeat "
            "this command"
        )
    return started


def _running_session() -> tuple[int | None, str | None]:
    """Launch time and scene of the bridge session that serves the port; it tells sessions' captures apart."""
    sessions = [(started, pid.stem) for pid in _bridge_state().glob("*.pid") if (started := _session_started(pid))]
    return max(sessions, default=(None, None))


def _exported_ns(snapshot: Path) -> int:
    """When the live session wrote this snapshot. The file's own time only for an older one: a copy is newer."""
    try:
        exported = json.loads(snapshot.read_text(encoding="utf-8")).get("exported_ns")
    except (OSError, ValueError, AttributeError):
        exported = None
    return exported if isinstance(exported, int) else snapshot.stat().st_mtime_ns


def _recorded_bake(workflow: str) -> Path | None:
    """The snapshot of the newest bake, as bridge.sh recorded it at the reopen."""
    try:
        recorded = (_bridge_state() / f"{workflow}.unverified-bake").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    snapshot = Path(recorded) / "live_scene.json"
    return snapshot.resolve() if recorded and snapshot.is_file() else None


def _bake_to_verify(workflow: str) -> str:
    """Where the snapshot to verify is. After the reopen the agent named the new session's run directory; told only
    that export-scene writes the snapshot, it tried to export again and verified nothing (WF-AI-023, NVBug 7184853)."""
    snapshot = _recorded_bake(workflow)
    if snapshot is None:
        return "export-scene writes it when baking"
    return (
        f"the bake to verify is in the run directory it was exported to, not in the reopened session's. Do not export "
        f"again. Run arena/.venv/bin/python scripts/live_scene_edit.py verify-bake --workflow {workflow} --snapshot "
        f"{snapshot} --check 'Does the reopened scene show the same objects in the same places as the live one?'"
    )


def _require_reopened_session(workflow: str, snapshot: Path) -> None:
    """Refuse to verify a bake in the session it was exported from: that compares the live scene with itself.

    WF-AI-023 (NVBug 7184853): `bridge.sh start` refused because the session was still open, verify-bake then
    passed in that same session, and the report said the reopened scene matched. bridge.sh writes the pid file when it
    launches, so a running session older than the export is the one that was exported. A person may verify a session
    started without bridge.sh; the Local Agent starts every session with it.
    """
    # WF-AI-078 at ca375081: after a second bake the agent compared the reopened scene with the first snapshot, got a
    # mismatch and stopped without comparing it with its own.
    newest = _recorded_bake(workflow)
    if newest is not None and newest != snapshot.resolve() and _exported_ns(newest) > _exported_ns(snapshot):
        raise SystemExit(
            f"verify-bake: {snapshot} is an earlier bake; {workflow} was baked again since, so nothing was compared: "
            + _bake_to_verify(workflow)
        )
    started = _reopened_since(workflow, snapshot)
    if started is None:
        if os.environ.get("I4H_LOCAL_AGENT") == "1":
            raise SystemExit(
                f"verify-bake: no session of {workflow} started with bridge.sh is running, so there is no reopened "
                f"scene to verify. Run ./local-agent/bridge.sh start {workflow}, then repeat this command"
            )
        return
    if started <= _exported_ns(snapshot):
        raise SystemExit(
            f"verify-bake: {workflow} has not been reopened: the bake was exported from this same live session, "
            "so it would be compared with itself. Nothing was verified. Once the sources hold the bake, run "
            f"./local-agent/bridge.sh stop {workflow}, then ./local-agent/bridge.sh start {workflow}, then repeat this "
            "command"
        )


def _verify_bake_code(args: argparse.Namespace) -> str:
    snapshot = Path(args.snapshot).resolve()
    if not snapshot.is_file():
        raise SystemExit(f"verify-bake: no snapshot at {snapshot}; {_bake_to_verify(args.workflow)}")
    _require_reopened_session(args.workflow, snapshot)
    reopened, _ = _verify_bake_paths(args)
    export = argparse.Namespace(
        workflow=args.workflow,
        root_path=None,
        baseline=str(snapshot),
        output_path=str(reopened),
        # A camera at the live preview's path means the G1 was baked as a plain USD, not as the embodiment.
        attached_paths=("runtime",),
        verification=True,
    )
    return _export_scene_code(export)


def declared_cameras(expected: dict, actual: dict) -> list[dict[str, str | None]]:
    """Every camera the live snapshot holds, with its live prim and the reopened scene's (None if missing)."""
    root = expected.get("environment_root", "")
    reopened = {item["relative_prim_path"]: item for item in actual.get("items", [])}
    cameras = []
    for item in expected.get("items", []):
        path = item["relative_prim_path"]
        other = reopened.get(path, {})
        if item.get("kind") == "camera":
            live = item.get("prim_path") or f"{root}/{path}"
            cameras.append(
                {"name": path, "live": live, "reopened": (other.get("prim_path") or live) if other else None}
            )
        attached = {camera["alias"]: camera for camera in other.get("attached_cameras", [])}
        for camera in item.get("attached_cameras", []):
            baked = attached.get(camera["alias"], {}).get("prim_path")
            cameras.append({"name": f"{path}:{camera['alias']}", "live": camera["prim_path"], "reopened": baked})
    return cameras


def _capture_session(image: Path) -> int | None:
    try:
        return json.loads(_vlcheck_record(image).read_text(encoding="utf-8")).get("session_ns")
    except (OSError, ValueError, AttributeError):
        return None


def _live_capture(
    run_dir: Path, camera: str | None, last_edit: int, exported: int | None = None, session: int | None = None
) -> tuple[Path | None, bool]:
    """The newest checked capture of a camera (None for the viewport), and whether it is stale.

    A capture older than the bake's last live edit shows the scene before that edit, not the one that was baked;
    prefer a newer one, and flag an older one so its MISMATCH is not read as the bake's. The live side is a
    capture of the exporting ``session``; without that record, one made before the snapshot was ``exported``.
    """

    def live(mtime: int, image: Path) -> bool:
        made_in = _capture_session(image)
        if session is not None and made_in is not None:
            return made_in == session
        return exported is None or mtime <= exported

    captures = sorted(
        (
            (mtime >= last_edit, mtime, image)
            for mtime, prim, image in _capture_checks(run_dir)
            if prim == (camera.rstrip("/") if camera is not None else None) and live(mtime, image)
        ),
        key=lambda capture: capture[:2],
    )
    if not captures:
        return None, False
    fresh, _, image = captures[-1]
    return image, not fresh


PAIR_PROMPT = (
    "{rubric}\n\nImage 1 is the {name} view in the live session the bake was made from. Image 2 is that view "
    "in the scene reopened from the baked source. Answer the question for each image and name each difference. Then "
    "end with one line that holds only your verdict: 'VERDICT: MATCH' if both show the same objects in the same "
    "places, or 'VERDICT: MISMATCH' if they do not."
)


def _compare_captures(args: argparse.Namespace, expected: dict, actual: dict) -> list[dict]:
    """Compare declared cameras, or the viewport when none are declared, with live captures (NVBug 7184853).

    One Kit call per camera, so a capture that fails or writes nothing voids only that camera's check.
    """
    run_dir = Path(args.snapshot).resolve().parent
    captures = run_dir / "verify_bake"
    # The last live edit before the export, as the snapshot recorded it: the shared stamp has moved on if the
    # reopened session or another scene was edited since. Edits are stamped only under the Local Agent.
    # A camera's capture is stale only after an edit that changes what it shows (last_content_edit_ns); older
    # snapshots recorded only the last live edit of any kind.
    last_edit = expected.get("last_content_edit_ns", expected.get("last_live_edit_ns"))
    if not isinstance(last_edit, int):
        last_edit = _last_content_edit()
    checks = []
    aimed = expected.get("camera_edits_ns") or {}
    cameras = declared_cameras(expected, actual)
    viewport = not cameras
    if viewport:
        cameras = [{"name": "viewport", "live": None, "reopened": None}]
    for camera in cameras:
        check = {"camera": camera["name"], "live_prim": camera["live"], "reopened_prim": camera["reopened"]}
        live_image, stale = _live_capture(
            run_dir,
            None if viewport else camera["live"] or "",
            max(last_edit, 0 if viewport else aimed.get((camera["live"] or "").rstrip("/"), 0)),
            _exported_ns(Path(args.snapshot)),
            expected.get("session_ns"),
        )
        framing = _viewport_framing(live_image) if viewport and live_image else None
        check["live_image"] = str(live_image or "")
        if stale:
            check["live_capture_stale"] = True
        if not live_image:
            check.update(
                status="no live capture",
                verdict="",
                error="no capture-viewport --check"
                if viewport
                else f"no capture-camera --check of {check['live_prim']}",
            )
        elif not viewport and not camera["reopened"]:
            check.update(status="no reopened camera", verdict="", error="missing from the reopened scene")
        elif viewport and framing is None:
            check.update(
                status="no viewport framing",
                verdict="",
                error="recapture the live viewport with capture-viewport --check to record its framing",
            )
        else:
            image = captures / (re.sub(r"[^A-Za-z0-9_.-]+", "_", camera["name"]) + ".png")
            check["reopened_image"] = str(image)
            capture = argparse.Namespace(
                prim_path=camera["reopened"],
                output_path=str(image),
                steps=args.steps,
                framing=framing,
                timeout=args.timeout,
            )
            try:
                code = _capture_viewport_code(capture) if viewport else _capture_camera_code(capture)
                # Rendering must not advance physics between the state measurement and the image evidence.
                state = actual.get("execution_state")
                guard = (
                    (
                        "from i4h_arena.authoring_joints import authoring_execution_state\n"
                        f"if authoring_execution_state(require_paused=True) != {state!r}:\n"
                        "    raise RuntimeError('scene advanced during bake verification; recapture paused scene')\n"
                    )
                    if state is not None
                    else ""
                )
                _send(guard + code + "\n" + guard, args.timeout)
            except subprocess.CalledProcessError as error:
                check.update(status="capture failed", verdict="", error=f"Kit capture exited {error.returncode}")
            else:
                if not image.is_file() or not image.stat().st_size:
                    check.update(status="capture failed", verdict="", error=f"Kit wrote no {image}")
                else:
                    prompt = PAIR_PROMPT.format(rubric=args.check, name=check["camera"])
                    check.update(_vlcheck([live_image, image], prompt))
                    if stale:
                        check["error"] = "the live capture predates the last live edit, so a MISMATCH may be that edit"
        checks.append(check)
    return checks


def _one_line(reply: str) -> str:
    """The verdict first and the whole reply on one line, so a line-based reader of the output keeps both."""
    verdict, text = compared_verdict(reply), " ".join(reply.split())
    return text if verdict is None or text.startswith(verdict) else f"{verdict} | {text}"


def _checks_summary(checks: list[dict]) -> str:
    """How many cameras were compared, and which were not: a report that only lists verdicts leaves that open."""
    open_checks = [
        f"{check['camera']} ({'stale' if check['status'] == 'verdict' else check['status']})"
        for check in checks
        if check["status"] != "verdict" or check.get("live_capture_stale")
    ]
    return (
        f"{len(checks) - len(open_checks)} of {len(checks)} cameras compared with a current live picture; "
        f"unverified (missing, deferred or stale): {', '.join(open_checks) or 'none'}"
    )


def _saved_joints(expected: dict, actual: dict, tolerance: float) -> list[str]:
    """Per robot, whether the joints measured in the reopened scene are the ones measured live, and by how much not.

    A report that only gave "mismatches=0" left open whether the saved pose had been compared (NVBug 7184853).
    """
    reopened = {item["relative_prim_path"]: item for item in actual.get("items", [])}
    lines = []
    for item in expected.get("items", []):
        live = item.get("joint_positions")
        if not live:
            continue
        path = item["relative_prim_path"]
        saved = reopened.get(path, {}).get("joint_positions") or {}
        if live.keys() != saved.keys():
            lines.append(f"{path}: the reopened robot does not have the same measured joints as the live one")
            continue
        name = max(live, key=lambda joint: _joint_error(live[joint], saved[joint]))
        largest = _joint_error(live[name], saved[name])
        verdict = "match" if largest <= tolerance else "DO NOT match"
        lines.append(
            f"{path}: the {len(live)} joints measured live and after reopening {verdict} "
            f"(largest difference {largest:.6f} at {name}, tolerance {tolerance:g}, radians/metres)"
        )
        # WF-AI-078 at 4c5d7dca: a report that has to compare the joints by name had only this verdict to go by.
        configured = reopened[path].get("configured_joint_positions") or {}
        values = "; ".join(
            f"{joint} {live[joint]:.4f} / {saved[joint]:.4f} / "
            + (f"{configured[joint]:.4f}" if joint in configured else "unknown")
            for joint in sorted(live)
        )
        lines.append(f"{path}, saved / measured after reopening / configured default: {values}")
    return lines


def _joint_error(live: float, saved: float) -> float:
    return abs(live - saved) if math.isfinite(live) and math.isfinite(saved) else math.inf


def _verify_bake(args: argparse.Namespace) -> int:
    """Compare the reopened, baked scene with the live snapshot it was baked from (NVBug 7184853)."""
    reopened, report = _verify_bake_paths(args)
    expected = json.loads(Path(args.snapshot).read_text(encoding="utf-8"))
    actual = json.loads(reopened.read_text(encoding="utf-8"))
    mismatches = compare_snapshots(
        expected, actual, position_m=args.position_tolerance, joint_position=args.joint_position_tolerance
    )
    configured_mismatches = compare_snapshots(
        expected,
        actual,
        position_m=args.position_tolerance,
        joint_position=args.joint_position_tolerance,
        configured_joints=True,
    )
    # Configuration and actual pose are independent requirements. Neither may mask the other.
    for label, snapshot_data in (("live", expected), ("reopened", actual)):
        state = snapshot_data.get("execution_state")
        if not isinstance(state, dict) or state.get("timeline_paused") is not True:
            mismatches.append(f"{label}: missing paused execution state; export a fresh paused snapshot")
    measured_mismatches = mismatches
    mismatches = list(dict.fromkeys(measured_mismatches + configured_mismatches))
    result = {
        "measured_pose_mismatches": measured_mismatches,
        "configured_pose_mismatches": configured_mismatches,
        "live_execution_state": expected.get("execution_state"),
        "reopened_execution_state": actual.get("execution_state"),
        "snapshot": str(Path(args.snapshot).resolve()),
        "reopened": str(reopened),
        "items_checked": len(expected.get("items", [])),
        "mismatches": mismatches,
        "bounds_passed": not mismatches,
        "passed": not mismatches and not args.check,
        # a finding that the bake differs, not a check that is pending or failed to run (bridge.sh bake reads it)
        "mismatch": bool(mismatches),
    }
    if args.check:
        result["rubric"] = args.check
        result["visual_checks"] = "pending"
    # Written before the captures too, so a Kit failure while capturing keeps the transform and optics result.
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.check:
        result["visual_checks"] = _compare_captures(args, expected, actual)
        result["verified"] = (
            not mismatches
            and bool(result["visual_checks"])
            and all(
                check.get("status") == "verdict"
                and not check.get("live_capture_stale")
                and compared_verdict(check.get("verdict", "")) == "MATCH"
                for check in result["visual_checks"]
            )
        )
        result["passed"] = result["verified"]
        result["mismatch"] = bool(mismatches) or any(
            check.get("status") == "verdict"
            and not check.get("live_capture_stale")
            and compared_verdict(check.get("verdict", "")) == "MISMATCH"
            for check in result["visual_checks"]
        )
        report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for line in mismatches:
        print("bake_mismatch " + line)
    for line in _saved_joints(expected, actual, args.joint_position_tolerance):
        print("bake_joints " + line)
    for check in result.get("visual_checks", []):
        if check["status"] == "verdict" and check.get("live_capture_stale"):
            print(
                f"bake_visual {check['camera']} (stale live capture: {check['error']}): {_one_line(check['verdict'])}"
            )
        elif check["status"] == "verdict":
            print(f"bake_visual {check['camera']}: {_one_line(check['verdict'])}")
        else:
            print(f"bake_visual {check['camera']} {check['status']}: {check['error']}; report it as unverified")
    if result.get("visual_checks"):
        print("bake_checks " + _checks_summary(result["visual_checks"]))
    print(
        f"verify_bake {'passed' if result['passed'] else 'FAILED'} items={result['items_checked']} "
        f"mismatches={len(mismatches)} report={report}"
    )
    return 0 if result["passed"] else 1


def _activate_camera_code(args: argparse.Namespace) -> str:
    return f"""
import omni.usd
from isaacsim.core.experimental.utils import app as app_utils
from omni.kit.viewport.utility import get_active_viewport
stage = omni.usd.get_context().get_stage()
path = {args.prim_path!r}
prim = stage.GetPrimAtPath(path)
{CAMERA_PRIM}
require_camera(prim, path)
get_active_viewport().camera_path = path
app_utils.update_app(steps={args.steps})
print("live_edit_complete active_camera=" + path)
"""


# Kit-side: a capture shows the scene, not the editor. Each edit leaves its prim selected, and the viewport outlines the
# selection: the live image had the robot's outline, the reopened one had not, and verify-bake called the same scene a
# MISMATCH (NVBug 7184853, WF-AI-078). The selection comes back after the capture.
def _without_selection(code: str) -> str:
    """``code`` run with nothing selected, and the selection back afterwards, also when it fails."""
    return f"""
selection = omni.usd.get_context().get_selection()
selected_paths = list(selection.get_selected_prim_paths())
selection.set_selected_prim_paths([], True)
try:
{textwrap.indent(code.strip(chr(10)), "    ")}
finally:
    selection.set_selected_prim_paths(selected_paths, True)
"""


# Kit writes the picture on a thread of its own. On a DGX Spark that shared its GPU with the model, 20 updates were over
# before the file was there: every capture was reported as failed, and nothing could be saved (NVBug 7184853,
# WF-AI-023 at 783e15de). Such a late file could also pass for the next capture's. So each capture has a file of its
# own, is waited for until its last bytes are there, and takes its place only then.
TAKE_PICTURE = """
def picture_complete(path, last_size):
    size = os.path.getsize(path) if os.path.isfile(path) else 0
    if size < 16:
        return False, size
    with open(path, "rb") as stream:
        start = stream.read(8)
        stream.seek(-12, os.SEEK_END)
        end = stream.read()
    if start == bytes.fromhex("89504e470d0a1a0a"):  # a PNG ends with its empty IEND chunk
        return end == bytes.fromhex("0000000049454e44ae426082"), size
    if start[:2] == bytes.fromhex("ffd8"):  # a JPEG ends with its end-of-image marker
        return end[-2:] == bytes.fromhex("ffd9"), size
    if path.lower().endswith((".png", ".jpg", ".jpeg")):
        return False, size  # its beginning is not there yet
    return size == last_size, size


capture_path = os.path.join(parent, ".capturing-" + str(time.time_ns()) + "-" + os.path.basename(output_path))
capture_deadline, capture_size = time.monotonic() + WAIT, 0
viewport.schedule_capture(FileCapture(capture_path))
app_utils.update_app(steps=STEPS)
while True:
    complete, capture_size = picture_complete(capture_path, capture_size)
    if complete:
        break
    if time.monotonic() > capture_deadline:
        raise RuntimeError("KIND capture did not create a complete picture within WAIT s: " + output_path)
    app_utils.update_app(steps=1)
    time.sleep(0.1)
os.replace(capture_path, output_path)
"""


def _picture(args: argparse.Namespace, kind: str, before: str = "") -> str:
    """The code that takes one picture after ``before``, with nothing selected."""
    wait = min(CAPTURE_WAIT_S, 0.6 * (args.timeout or CAPTURE_TIMEOUT_S))
    code = "app_utils.update_app(steps=STEPS)\n" + before.strip("\n") + TAKE_PICTURE
    return _without_selection(
        code.replace("STEPS", str(int(args.steps))).replace("WAIT", f"{wait:g}").replace("KIND", kind)
    )


def _capture_camera_code(args: argparse.Namespace) -> str:
    return f"""
import os
import time
import omni.usd
from isaacsim.core.experimental.utils import app as app_utils
from omni.kit.viewport.utility import get_active_viewport
from omni.kit.widget.viewport.capture import FileCapture
stage = omni.usd.get_context().get_stage()
path = {args.prim_path!r}
prim = stage.GetPrimAtPath(path)
{CAMERA_PRIM}
require_camera(prim, path)
output_path = {args.output_path!r}
parent = os.path.dirname(output_path)
if parent:
    os.makedirs(parent, exist_ok=True)
viewport = get_active_viewport()
viewport.camera_path = path
{_picture(args, "camera")}
print(
    "live_edit_complete captured_camera="
    + path
    + " output="
    + output_path
    + " bytes="
    + str(os.path.getsize(output_path))
)
"""


VIEWPORT_FRAMING = """
source = UsdGeom.Camera(stage.GetPrimAtPath(viewport.camera_path))
if not source:
    raise RuntimeError("active viewport has no camera; run set-view --eye <x,y,z> --target <x,y,z> first")
# GetCamera records the world transform, including the live camera's parent transforms.
saved = Usd.Stage.CreateInMemory()
UsdGeom.Camera.Define(saved, "/Camera").SetFromCamera(
    source.GetCamera(Usd.TimeCode.Default()), Usd.TimeCode.Default()
)
framing = {"camera": saved.GetRootLayer().ExportToString(), "resolution": [int(v) for v in viewport.resolution]}
"""


def _capture_viewport_code(args: argparse.Namespace) -> str:
    return f"""
import hashlib
import json
import os
import time
import omni.usd
from isaacsim.core.experimental.utils import app as app_utils
from omni.kit.viewport.utility import get_active_viewport
from omni.kit.widget.viewport.capture import FileCapture
from pxr import Usd, UsdGeom
output_path = {args.output_path!r}
parent = os.path.dirname(output_path)
if parent:
    os.makedirs(parent, exist_ok=True)
viewport = get_active_viewport()
stage = omni.usd.get_context().get_stage()
framing = {getattr(args, 'framing', None)!r}
if framing is not None:
    saved = Usd.Stage.CreateInMemory()
    if not saved.GetRootLayer().ImportFromString(framing["camera"]):
        raise RuntimeError("invalid saved viewport camera")
    source = UsdGeom.Camera(saved.GetPrimAtPath("/Camera"))
    if not source:
        raise RuntimeError("saved viewport framing has no camera")
    # A session-layer UI camera does not alter a baked asset or require a saved scene camera.
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        camera = UsdGeom.Camera.Define(stage, "/OmniverseKit_Persp")
        camera.SetFromCamera(source.GetCamera(Usd.TimeCode.Default()), Usd.TimeCode.Default())
    viewport.camera_path = "/OmniverseKit_Persp"
    viewport.fill_frame = False
    viewport.resolution = tuple(framing["resolution"])
{_picture(args, "viewport", VIEWPORT_FRAMING)}
with open(output_path, "rb") as stream:
    framing["image_sha256"] = hashlib.sha256(stream.read()).hexdigest()
with open(output_path + ".viewport.json", "w", encoding="utf-8") as stream:
    json.dump(framing, stream)
print(
    "live_edit_complete captured_viewport="
    + str(viewport.camera_path)
    + " output="
    + output_path
    + " bytes="
    + str(os.path.getsize(output_path))
)
if str(viewport.camera_path).startswith("/OmniverseKit_"):
    print(
        "This is the editor's view. It is not in the scene and is not saved. When the user asked for a camera, make "
        "one from this view: camera-from-view --prim-path /World/envs/env_0/<Name>, then capture-camera --check."
    )
"""


def _inspect_code(args: argparse.Namespace) -> str:
    return f"""
import omni.usd
from pxr import Usd, UsdGeom
stage = omni.usd.get_context().get_stage()
path = {args.prim_path!r}
prim = stage.GetPrimAtPath(path)
if not prim or not prim.IsValid():
    raise RuntimeError("missing prim: " + path)
bounds = UsdGeom.BBoxCache(
    Usd.TimeCode.Default(),
    [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
    useExtentsHint=True,
).ComputeWorldBound(prim).ComputeAlignedRange()
print("prim=" + path)
print("type=" + prim.GetTypeName())
print("bounds_min=" + str(tuple(bounds.GetMin())))
print("bounds_max=" + str(tuple(bounds.GetMax())))
print("children=" + str([(p.GetName(), p.GetTypeName()) for p in prim.GetChildren()]))
"""


def _remove_code(args: argparse.Namespace) -> str:
    return f"""
import omni.usd
from isaacsim.core.experimental.utils import app as app_utils
stage = omni.usd.get_context().get_stage()
path = {args.prim_path!r}
if not stage.GetPrimAtPath(path).IsValid():
    raise RuntimeError("missing prim: " + path)
{RELEASE_VIEWPORT}
release_viewport(path)
stage.RemovePrim(path)
omni.usd.get_context().get_selection().set_selected_prim_paths([], True)
app_utils.update_app(steps={args.steps})
print("live_edit_complete removed=" + path)
"""


def _vec3(raw: str) -> tuple[float, float, float]:
    values = tuple(float(value.strip()) for value in raw.split(","))
    if len(values) != 3:
        raise argparse.ArgumentTypeError("expected three comma-separated numbers")
    return values


def _degrees3(raw: str) -> tuple[float, float, float]:
    """A rotation in degrees. `--rotation=0,0,1.5708` turned a G1 by 1.6 degrees instead of 90: it looked away from the
    table, and the agent reported it as facing it (NVBug 7184853, WF-AI-004). Values that are all round angles in
    radians (multiples of 30 or 45 degrees), and no round number of degrees, are refused; ``0,0,1.57deg`` says that a
    small turn is meant."""
    values = _vec3(raw.strip().removesuffix("deg"))
    if raw.strip().endswith("deg"):
        return values
    turned = [value for value in values if value]
    in_degrees = [math.degrees(value) for value in values]
    if turned and all(
        abs(value) <= 2 * math.pi + 0.002
        and abs(value - round(value, 1)) > 1e-9
        and any(abs(value - math.radians(step * round(math.degrees(value) / step))) < 0.002 for step in (30, 45))
        and round(math.degrees(value) / 15) != 0
        for value in turned
    ):
        same = ",".join(f"{15 * round(value / 15):g}" for value in in_degrees)
        raise argparse.ArgumentTypeError(
            f"{raw} looks like radians, and this option takes degrees: use {same}, or {raw}deg for that small turn"
        )
    return values


def _vec2(raw: str) -> tuple[float, float]:
    values = tuple(float(value) for value in raw.split(","))
    if len(values) != 2:
        raise argparse.ArgumentTypeError("expected two comma-separated numbers")
    if values[0] <= 0.0 or values[1] <= values[0]:
        raise argparse.ArgumentTypeError("expected positive near,far values with far > near")
    return values


def _positive_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return value


# Kit keeps applying an edit after the client stops waiting, so a timeout is not "did not happen"
# (local-agent/agent-guidance.md:63). Loading an asset's USD can take longer than other edits (WF-AI-023 on DGX Spark,
# Dec-19: add-known-asset surgical_table took over 30 s and was applied after the client gave up).
DEFAULT_TIMEOUT_S = 30.0
# A picture may take this long on a busy GPU, and Kit's answer a little longer.
CAPTURE_WAIT_S = 60.0
CAPTURE_TIMEOUT_S = 120.0
CAPTURES = {"capture-camera", "capture-viewport", "verify-bake"}
ASSET_LOAD_TIMEOUT_S = 120.0
ASSET_LOADS = {"add-usd", "add-known-asset"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=f"seconds to wait for Kit (default {DEFAULT_TIMEOUT_S:g}; {ASSET_LOAD_TIMEOUT_S:g} for asset loads, "
        f"{CAPTURE_TIMEOUT_S:g} for captures and verify-bake)",
    )
    parser.add_argument("--steps", type=int, default=20, help="render updates after this edit")
    subparsers = parser.add_subparsers(dest="command", required=True)

    add_usd = subparsers.add_parser("add-usd", help="add one transformed USD reference")
    add_usd.add_argument("--prim-path", required=True)
    add_usd.add_argument("--usd-path", required=True)
    add_usd.add_argument("--position", type=_vec3, default=(0.0, 0.0, 0.0))
    add_usd.add_argument("--rotation", type=_degrees3, default=(0.0, 0.0, 0.0))
    add_usd.add_argument("--scale", type=_vec3, default=(1.0, 1.0, 1.0))
    add_usd.add_argument("--name", type=_source_identifier)
    add_usd.add_argument("--physics", choices=("static", "rigid"), default="static")
    add_usd.add_argument("--mass", type=_positive_float)
    add_usd.set_defaults(code_builder=_guarded(_add_usd_code), before=_mark_prim_added)

    known = subparsers.add_parser("add-known-asset", help="add one asset with its canonical scale")
    known.add_argument("--asset", choices=sorted(AUTHORING_ASSETS), required=True)
    known.add_argument("--prim-path", required=True)
    known.add_argument("--position", type=_vec3, default=(0.0, 0.0, 0.0))
    known.add_argument("--rotation", type=_degrees3)
    known.add_argument("--tilted", action="store_true", help="the user wants this robot leaning or lying")
    known.add_argument("--name", type=_source_identifier)
    known.set_defaults(code_builder=_guarded(_add_known_asset_code), before=_mark_prim_added)

    transform = subparsers.add_parser("set-transform", help="change one live prim transform")
    transform.add_argument("--prim-path", required=True)
    transform.add_argument("--position", type=_vec3)
    transform.add_argument("--rotation", type=_degrees3)
    transform.add_argument("--tilted", action="store_true", help="the user wants this robot leaning or lying")
    transform.add_argument("--scale", type=_vec3)
    transform.set_defaults(code_builder=_transform_code, before=_mark_live_edit)

    facing = subparsers.add_parser(
        "place-facing",
        help="move a robot to a set distance from the nearest edge of a target's bounds, upright and facing its centre",
    )
    facing.add_argument("--prim-path", required=True, help="the robot, e.g. /World/envs/env_0/Robot")
    facing.add_argument("--target", required=True, help="the prim to face, e.g. /World/envs/env_0/SurgicalTable")
    facing.add_argument(
        "--edge-distance", type=float, required=True, help="metres from the target's nearest edge to the robot base"
    )
    facing.add_argument(
        "--side",
        choices=("-x", "+x", "-y", "+y"),
        help="the target edge to stand at; default: the edge nearest the robot now",
    )
    facing.set_defaults(code_builder=_place_facing_code, before=_mark_live_edit)

    scale_by = subparsers.add_parser("scale-by", help="multiply one live prim's current scale")
    scale_by.add_argument("--prim-path", required=True)
    scale_by.add_argument("--factor", type=_positive_float, required=True)
    scale_by.set_defaults(code_builder=_scale_by_code, before=_mark_live_edit)

    add_cube = subparsers.add_parser("add-cube", help="add one colored collision box")
    add_cube.add_argument("--prim-path", required=True)
    add_cube.add_argument("--position", type=_vec3, default=(0.0, 0.0, 0.0))
    add_cube.add_argument("--size", type=_positive_float, default=0.1, help="edge length in metres")
    add_cube.add_argument(
        "--size-xyz",
        type=_vec3,
        help="box dimensions in metres; overrides --size and requires three positive values",
    )
    add_cube.add_argument("--color", type=_vec3, default=(1.0, 0.0, 0.0))
    add_cube.add_argument("--name", type=_source_identifier)
    add_cube.add_argument("--physics", choices=("static", "rigid"), default="static")
    add_cube.add_argument("--mass", type=_positive_float)
    add_cube.set_defaults(code_builder=_guarded(_add_cube_code), before=_mark_prim_added)

    set_view = subparsers.add_parser("set-view", help="move and activate the perspective camera")
    set_view.add_argument("--eye", type=_vec3, required=True)
    set_view.add_argument("--target", type=_vec3, required=True)
    set_view.set_defaults(code_builder=_set_view_code)

    camera = subparsers.add_parser("camera-from-view", help="copy the active view into a camera")
    camera.add_argument("--prim-path", required=True)
    camera.add_argument("--focal-length", type=_positive_float)
    camera.add_argument("--focus-distance", type=float)
    camera.add_argument("--horizontal-aperture", type=_positive_float)
    camera.add_argument("--vertical-aperture", type=_positive_float)
    camera.add_argument("--clipping-range", type=_vec2)
    camera.add_argument("--alias", type=_source_identifier)
    camera.add_argument("--width", type=int, default=640)
    camera.add_argument("--height", type=int, default=480)
    camera.set_defaults(code_builder=_guarded(_camera_from_view_code), before=_mark_camera_added)

    export_scene = subparsers.add_parser(
        "export-scene",
        help="write all tagged live edits to one deterministic JSON snapshot",
    )
    export_scene.add_argument("--workflow", required=True)
    export_scene.add_argument("--output-path", required=True)
    export_scene.add_argument(
        "--root-path",
        help="environment root; required when the workflow has no authoring baseline",
    )
    export_scene.add_argument("--baseline")
    export_scene.set_defaults(
        code_builder=_export_scene_code, before=_require_visual_check, after=_require_attached_cameras
    )

    verify = subparsers.add_parser(
        "verify-bake",
        help="on the reopened scene, compare every exported prim and camera with the live snapshot it was baked from",
    )
    verify.add_argument("--workflow", required=True)
    verify.add_argument("--snapshot", required=True, help="the live_scene.json that export-scene wrote at bake time")
    verify.add_argument("--position-tolerance", type=_positive_float, default=0.005, help="metres")
    verify.add_argument(
        "--joint-position-tolerance",
        type=_positive_float,
        default=0.001,
        help="absolute joint error, radians for revolute joints and metres for prismatic joints",
    )
    verify.add_argument(
        "--check",
        metavar="RUBRIC",
        help="also capture every declared camera in the reopened scene and judge it beside its live capture "
        "with local-agent/vlcheck.py",
    )
    verify.set_defaults(code_builder=_verify_bake_code, after=_verify_bake)

    activate = subparsers.add_parser("activate-camera", help="show a camera in the active viewport")
    activate.add_argument("--prim-path", required=True)
    activate.set_defaults(code_builder=_activate_camera_code)

    capture = subparsers.add_parser(
        "capture-camera",
        help="activate a camera and synchronously capture its viewport image",
    )
    capture.add_argument("--prim-path", required=True)
    capture.add_argument("--output-path", required=True)
    capture.add_argument("--check", metavar="RUBRIC", help="judge the capture with local-agent/vlcheck.py")
    capture.set_defaults(code_builder=_capture_camera_code, after=_visual_check)

    capture_viewport = subparsers.add_parser(
        "capture-viewport",
        help="synchronously capture the currently active viewport",
    )
    capture_viewport.add_argument("--output-path", required=True)
    capture_viewport.add_argument("--check", metavar="RUBRIC", help="judge the capture with local-agent/vlcheck.py")
    capture_viewport.set_defaults(code_builder=_capture_viewport_code, after=_visual_check)

    joint_state = subparsers.add_parser(
        "joint-state", help="print one live robot's measured and configured joint positions (radians / metres)"
    )
    joint_state.add_argument("--prim-path", required=True)
    joint_state.set_defaults(code_builder=_joint_state_code)

    set_joints = subparsers.add_parser(
        "set-joints", help="pose one live robot by named joints within their limits, then print the measured joints"
    )
    set_joints.add_argument("--prim-path", required=True)
    set_joints.add_argument(
        "--joint", type=_joint_value, action="append", required=True, help="<name>=<value>, repeat per joint"
    )
    set_joints.set_defaults(code_builder=_set_joints_code, before=_mark_live_edit)

    inspect = subparsers.add_parser("inspect", help="print one live prim's type and world bounds")
    inspect.add_argument("--prim-path", required=True)
    inspect.set_defaults(code_builder=_inspect_code)

    remove = subparsers.add_parser("remove", help="remove one live prim")
    remove.add_argument("--prim-path", required=True)
    remove.set_defaults(code_builder=_remove_code, before=_mark_live_edit)
    return parser


def _refuse_evidence_output(args: argparse.Namespace) -> None:
    """No helper output may replace visual-check evidence (NVBug 7184853): records, the ledger, the bake report."""
    path = Path(getattr(args, "output_path", None) or "")
    if not str(path) or str(path) == ".":
        return
    resolved = path.resolve()
    if (
        path.name.endswith(VLCHECK_SUFFIX)
        or path.name in {"verify_bake.json", _vlcheck_ledger().name}
        or resolved.is_relative_to(_bridge_state().resolve())
    ):
        raise SystemExit(f"{args.command}: --output-path {path} would replace visual-check evidence; no operation ran")


def _refuse_unwritable_output(args: argparse.Namespace) -> None:
    """Refuse an output path Kit cannot write, before the 60 s wait for a picture that never comes.

    Each command of an agent runs in a new shell, so ``$I4H_RUN_DIR`` set at bridge start is empty later and
    ``"$I4H_RUN_DIR/head.png"`` names a file in ``/`` (NVBug 7184853, WF-AI-078 at 5d7ae204).
    """
    raw = getattr(args, "output_path", None)
    if not raw:
        return
    path = Path(raw)
    parent = path.resolve().parent
    existing = next(folder for folder in (parent, *parent.parents) if folder.exists())
    in_root = path.is_absolute() and path.parent == Path(path.anchor)
    if not in_root and existing.is_dir() and os.access(existing, os.W_OK | os.X_OK):
        return
    recorded = [file for file in sorted(_bridge_state().glob("*.run-dir")) if file.with_suffix(".pid").is_file()]
    folders = "; ".join(f"{file.stem}: {file.read_text(encoding='utf-8').strip()}" for file in recorded)
    raise SystemExit(
        f"{args.command}: no operation ran, because {path} cannot be written"
        + (": it is in the root folder. A variable such as $I4H_RUN_DIR is empty in a new shell" if in_root else "")
        + ". Write the full path of the open scene's run directory"
        + (f" ({folders})" if folders else ", which ./local-agent/bridge.sh rundir <scene> prints")
        + f", for example <run directory>/{path.name}, and repeat the command."
    )


# The options whose value is a comma-separated number list (place-facing --target is a prim path, not one of them).
VECTOR_OPTIONS = {"--position", "--rotation", "--scale", "--size-xyz", "--color", "--eye", "--clipping-range"}
VECTOR_COMMANDS_WITH_TARGET = {"set-view"}
# A value list that starts with a minus sign: argparse reads "-0.5,0.0,0.2" after an option as another option.
NEGATIVE_VALUES = re.compile(r"^-(?:\d|\.\d)[\d.eE+-]*(?:,\s*[-+]?[\d.eE+-]+)*(?:deg)?$")


def _join_negative_values(argv: list[str]) -> list[str]:
    """`--position -0.5,0,0.2` as `--position=-0.5,0,0.2`, so the documented vector options take negative values."""
    joined: list[str] = []
    vector_options = VECTOR_OPTIONS | (
        {"--target"} if any(word in VECTOR_COMMANDS_WITH_TARGET for word in argv) else set()
    )
    index = 0
    while index < len(argv):
        word = argv[index]
        following = argv[index + 1] if index + 1 < len(argv) else None
        if word in vector_options and following is not None and NEGATIVE_VALUES.match(following):
            joined.append(f"{word}={following}")
            index += 2
            continue
        joined.append(word)
        index += 1
    return joined


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(_join_negative_values(list(sys.argv[1:] if argv is None else argv)))
    if args.timeout is None:
        args.timeout = (
            ASSET_LOAD_TIMEOUT_S
            if args.command in ASSET_LOADS
            else CAPTURE_TIMEOUT_S
            if args.command in CAPTURES
            else DEFAULT_TIMEOUT_S
        )
    _refuse_evidence_output(args)
    _refuse_unwritable_output(args)
    if getattr(args, "size_xyz", None) is not None and any(value <= 0.0 for value in args.size_xyz):
        raise SystemExit("--size-xyz requires three positive values")
    if (
        os.environ.get("I4H_LOCAL_AGENT") == "1"
        and args.command in {"capture-camera", "capture-viewport", "verify-bake"}
        and not args.check
    ):
        raise SystemExit(f"{args.command}: Local Agent requires --check '<bounded rubric>'; no operation ran")
    _require_prepared_scene()
    code = args.code_builder(args)  # a refusal here changed nothing, so it must not count as an edit below
    before = getattr(args, "before", None)
    if before is not None:
        before(args)
    started = time.monotonic()
    try:
        _send(code, args.timeout)
    except subprocess.CalledProcessError:
        if time.monotonic() - started >= args.timeout:
            target = getattr(args, "prim_path", None) or "the scene"
            print(
                f"{args.command}: Kit did not answer within {args.timeout:g} s, so this edit's outcome is unknown: Kit "
                f"may still apply it. Run `live_scene_edit.py inspect --prim-path {target}` before retrying or "
                "reporting it as not applied.",
                file=sys.stderr,
            )
        raise
    after = getattr(args, "after", None)
    return after(args) if after is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
