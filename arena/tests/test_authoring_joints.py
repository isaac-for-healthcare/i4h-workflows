# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure authored joint poses using real USD joint/link frames."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from i4h_arena.authoring_joints import robot_joint_positions, usd_joint_positions


def robot_stage(angle=0.65, slide=0.12):
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/World/envs/env_0/Robot")
    root.AddTransformOp().Set(
        Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 1, 0), 35)).SetTranslateOnly(Gf.Vec3d(3, -2, 1))
    )
    base = UsdGeom.Xform.Define(stage, str(root.GetPath()) + "/Base")
    link = UsdGeom.Xform.Define(stage, str(root.GetPath()) + "/Arm")
    # Nonidentity joint frames: the hinge's origin is 20 cm along X.
    link.AddTransformOp().Set(
        Gf.Matrix4d()
        .SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(angle)))
        .SetTranslateOnly(Gf.Vec3d(0.2, 0, 0))
    )
    hinge = UsdPhysics.RevoluteJoint.Define(stage, str(root.GetPath()) + "/hinge")
    hinge.CreateBody0Rel().SetTargets([base.GetPath()])
    hinge.CreateBody1Rel().SetTargets([link.GetPath()])
    hinge.CreateAxisAttr("Z")
    hinge.CreateLocalPos0Attr(Gf.Vec3f(0.2, 0, 0))
    # A drive target deliberately disagrees with the visible arm pose.
    UsdPhysics.DriveAPI.Apply(hinge.GetPrim(), "angular").CreateTargetPositionAttr(97)
    tip = UsdGeom.Xform.Define(stage, str(root.GetPath()) + "/Tip")
    tip.AddTranslateOp().Set(Gf.Vec3d(0, slide, 0))
    slider = UsdPhysics.PrismaticJoint.Define(stage, str(root.GetPath()) + "/slider")
    slider.CreateBody0Rel().SetTargets([base.GetPath()])
    slider.CreateBody1Rel().SetTargets([tip.GetPath()])
    slider.CreateAxisAttr("Y")
    return stage, root.GetPrim()


@pytest.mark.parametrize("angle", [0.0, 0.65, -2.5, 2.9])
def test_preview_pose_uses_visible_frames_and_returns_radians_and_metres(angle):
    stage, root = robot_stage(angle)
    assert usd_joint_positions(root) == pytest.approx({"hinge": angle, "slider": 0.12}, abs=1e-6)


def test_preview_pose_survives_usd_save_and_reopen(tmp_path):
    stage, root = robot_stage()
    path = tmp_path / "robot.usda"
    stage.GetRootLayer().Export(str(path))
    reopened = Usd.Stage.Open(str(path))
    assert usd_joint_positions(reopened.GetPrimAtPath(root.GetPath())) == pytest.approx(
        {"hinge": 0.65, "slider": 0.12}, abs=1e-6
    )


def test_export_refuses_an_unreadable_robot_instead_of_assuming_zero():
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/Robot", "Xform")
    with pytest.raises(ValueError, match="cannot read joint positions"):
        usd_joint_positions(root)


def test_duplicate_joint_names_cannot_silently_overwrite_each_other():
    stage, root = robot_stage()
    original = stage.GetPrimAtPath(str(root.GetPath()) + "/hinge")
    duplicate = UsdPhysics.RevoluteJoint.Define(stage, str(root.GetPath()) + "/Other/hinge")
    duplicate.CreateBody0Rel().SetTargets(original.GetRelationship("physics:body0").GetTargets())
    duplicate.CreateBody1Rel().SetTargets(original.GetRelationship("physics:body1").GetTargets())
    with pytest.raises(ValueError, match="duplicate authored joint name"):
        usd_joint_positions(root)


def test_managed_robot_uses_measured_state_not_usd_or_default_state(monkeypatch):
    import torch

    from i4h_arena.ui import live

    stage, root = robot_stage()
    robot = SimpleNamespace(
        cfg=SimpleNamespace(prim_path="/World/envs/env_.*/Robot"),
        joint_names=["slider", "hinge"],
        data=SimpleNamespace(joint_pos=torch.tensor([[0.08, -0.3]])),
    )
    monkeypatch.setattr(
        live, "current_env", lambda: SimpleNamespace(scene=SimpleNamespace(articulations={"robot": robot}))
    )
    assert robot_joint_positions(root, "robot") == pytest.approx({"hinge": -0.3, "slider": 0.08}, abs=1e-6)


def test_another_managed_robot_does_not_replace_the_preview_state(monkeypatch):
    from i4h_arena.ui import live

    stage, root = robot_stage()
    robot = SimpleNamespace(cfg=SimpleNamespace(prim_path="/World/envs/env_.*/DifferentRobot"))
    monkeypatch.setattr(
        live, "current_env", lambda: SimpleNamespace(scene=SimpleNamespace(articulations={"robot": robot}))
    )
    assert robot_joint_positions(root, "robot") == pytest.approx({"hinge": 0.65, "slider": 0.12}, abs=1e-6)


def test_preview_poses_links_using_arena_forward_kinematics():
    from i4h_arena.authoring_joints import pose_usd_preview

    stage, root = robot_stage()
    pose_usd_preview(root, {"hinge": -1.2, "slider": 0.3})
    assert usd_joint_positions(root) == pytest.approx({"hinge": -1.2, "slider": 0.3}, abs=1e-6)


def test_a_preview_outside_joint_limits_cannot_be_baked():
    stage, root = robot_stage()
    joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(str(root.GetPath()) + "/hinge"))
    joint.CreateUpperLimitAttr(10.0)
    with pytest.raises(ValueError, match="outside limits"):
        usd_joint_positions(root)
