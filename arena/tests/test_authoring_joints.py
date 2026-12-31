# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure authored joint poses using real USD joint/link frames."""

from __future__ import annotations

import math
import sys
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
    duplicate.CreateAxisAttr("Z")
    duplicate.CreateLocalPos0Attr(Gf.Vec3f(0.2, 0, 0))
    with pytest.raises(ValueError, match="duplicate authored joint name"):
        usd_joint_positions(root)


ENV_PATHS = [f"/World/envs/env_{index}" for index in range(12)]


def managed_robot(monkeypatch, joint_pos, default_joint_pos=None):
    import torch

    from i4h_arena.ui import live

    robot = SimpleNamespace(
        cfg=SimpleNamespace(prim_path="/World/envs/env_.*/Robot"),
        joint_names=["slider", "hinge"],
        data=SimpleNamespace(
            joint_pos=torch.tensor(joint_pos),
            default_joint_pos=torch.tensor(default_joint_pos if default_joint_pos is not None else joint_pos),
        ),
    )
    scene = SimpleNamespace(articulations={"robot": robot}, env_prim_paths=ENV_PATHS[: len(joint_pos)])
    monkeypatch.setattr(live, "current_env", lambda: SimpleNamespace(scene=scene))
    return robot


def test_managed_robot_uses_measured_state_not_usd_or_default_state(monkeypatch):
    stage, root = robot_stage()
    managed_robot(monkeypatch, [[0.08, -0.3]], default_joint_pos=[[0.0, 0.0]])
    assert robot_joint_positions(root, "robot") == pytest.approx({"hinge": -0.3, "slider": 0.08}, abs=1e-6)


def test_configured_pose_is_separate_from_measured_pose(monkeypatch):
    # franka_ultrasound's relative IK holds whatever the arm sagged to, so the measured pose drifts after startup.
    stage, root = robot_stage()
    managed_robot(monkeypatch, [[0.05, -0.31]], default_joint_pos=[[0.08, -0.3]])
    assert robot_joint_positions(root, "robot", initial=True) == pytest.approx({"hinge": -0.3, "slider": 0.08})


@pytest.mark.parametrize("env_index", [1, 10])
def test_export_reads_the_row_of_the_environment_it_exports(monkeypatch, env_index):
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim(f"/World/envs/env_{env_index}/Robot", "Xform")
    rows = [[float(row), -float(row)] for row in range(12)]
    managed_robot(monkeypatch, rows)
    assert robot_joint_positions(root, "robot") == {"hinge": -env_index, "slider": env_index}


def test_export_refuses_a_robot_outside_the_scene_environments(monkeypatch):
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/World/envs/env_5/Robot", "Xform")
    managed_robot(monkeypatch, [[0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="cannot tell which environment"):
        robot_joint_positions(root, "robot")


def test_another_managed_robot_does_not_replace_the_preview_state(monkeypatch):
    from i4h_arena.ui import live

    stage, root = robot_stage()
    robot = SimpleNamespace(cfg=SimpleNamespace(prim_path="/World/envs/env_.*/DifferentRobot"))
    scene = SimpleNamespace(articulations={"robot": robot}, env_prim_paths=ENV_PATHS[:1])
    monkeypatch.setattr(live, "current_env", lambda: SimpleNamespace(scene=scene))
    assert robot_joint_positions(root, "robot") == pytest.approx({"hinge": 0.65, "slider": 0.12}, abs=1e-6)
    assert robot_joint_positions(root, "robot", initial=True) == {}  # a USD pose is no configuration


def test_preview_poses_links_using_arena_forward_kinematics():
    from i4h_arena.authoring_joints import pose_usd_preview

    stage, root = robot_stage()
    pose_usd_preview(root, {"hinge": -1.2, "slider": 0.3})
    assert usd_joint_positions(root) == pytest.approx({"hinge": -1.2, "slider": 0.3}, abs=1e-6)


def test_a_preview_outside_joint_limits_cannot_be_baked():
    stage, root = robot_stage()
    joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(str(root.GetPath()) + "/hinge"))
    # Bound both sides: with an unbounded lower limit, a negative full-turn equivalent is legal.
    joint.CreateLowerLimitAttr(0.0)
    joint.CreateUpperLimitAttr(10.0)
    with pytest.raises(ValueError, match="outside limits"):
        usd_joint_positions(root)


def _move(stage, path, matrix):
    prim = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    prim.ClearXformOpOrder()
    prim.AddTransformOp().Set(matrix)


@pytest.mark.parametrize(
    "link, matrix",
    [
        # The arm shifted 5 cm off its hinge point, at the same hinge angle.
        ("Arm", Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 37.24)).SetTranslateOnly(Gf.Vec3d(0.25, 0, 0))),
        # The arm tilted 10 deg about X, which the Z hinge cannot turn.
        (
            "Arm",
            Gf.Matrix4d()
            .SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 37.24) * Gf.Rotation(Gf.Vec3d(1, 0, 0), 10))
            .SetTranslateOnly(Gf.Vec3d(0.2, 0, 0)),
        ),
        # The tip moved 2 cm along X, off its Y slider.
        ("Tip", Gf.Matrix4d().SetTranslate(Gf.Vec3d(0.02, 0.12, 0))),
        # The tip turned 5 deg, which a slider cannot.
        ("Tip", Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 5)).SetTranslateOnly(Gf.Vec3d(0, 0.12, 0))),
    ],
)
def test_a_link_moved_where_its_joint_cannot_go_is_refused_not_dropped(link, matrix):
    stage, root = robot_stage()
    _move(stage, f"{root.GetPath()}/{link}", matrix)
    with pytest.raises(ValueError, match="cannot hold its link's pose"):
        usd_joint_positions(root)


def test_link_moves_along_its_joint_are_kept():
    stage, root = robot_stage()
    _move(stage, f"{root.GetPath()}/Tip", Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, 0.3, 0)))
    _move(
        stage,
        f"{root.GetPath()}/Arm",
        Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), -70)).SetTranslateOnly(Gf.Vec3d(0.2, 0, 0)),
    )
    assert usd_joint_positions(root) == pytest.approx({"hinge": math.radians(-70), "slider": 0.3}, abs=1e-6)


def _timeline(monkeypatch, paused=True):
    import sys
    from types import ModuleType

    module = ModuleType("omni.timeline")
    timeline = SimpleNamespace(paused=paused)
    timeline.is_playing = lambda: not timeline.paused
    timeline.is_stopped = lambda: False
    timeline.get_current_time = lambda: 1.25
    timeline.pause = lambda: setattr(timeline, "paused", True)
    module.get_timeline_interface = lambda: timeline
    # These are CPU contract tests; no Kit or simulator is started.
    omni = ModuleType("omni")
    omni.timeline = module
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.timeline", module)
    return timeline


def test_verification_state_refuses_running_physics_without_resetting(monkeypatch):
    from i4h_arena.authoring_joints import authoring_execution_state

    _timeline(monkeypatch, paused=False)
    with pytest.raises(ValueError, match="requires a paused timeline"):
        authoring_execution_state(require_paused=True)


def test_startup_resets_and_renders_before_ready_without_advancing_physics(monkeypatch):
    from i4h_arena.authoring_joints import authoring_execution_state, prepare_live_authoring
    from i4h_arena.ui import live

    timeline = _timeline(monkeypatch, paused=False)
    calls = []

    def record(name):
        def called(*args):
            assert timeline.paused
            calls.append(name)

        return called

    env = SimpleNamespace(
        common_step_counter=0,
        reset=record("reset"),
        sim=SimpleNamespace(forward=record("forward"), render=record("render")),
        scene=SimpleNamespace(update=record("update")),
    )
    monkeypatch.setattr(live, "current_env", lambda: env)
    monkeypatch.setattr("i4h_arena.authoring_joints.draw_managed_robots", record("draw"))
    prepare_live_authoring()
    assert calls == ["reset", "forward", "update", "draw", "render"]
    assert authoring_execution_state(require_paused=True) == {
        "timeline_paused": True,
        "timeline_time_s": 1.25,
        "control_step": 0,
    }


def test_a_session_opened_for_authoring_is_paused_before_its_first_step(monkeypatch):
    from i4h_arena.authoring_joints import pause_before_first_step

    timeline = _timeline(monkeypatch, paused=False)
    updates = []
    app = SimpleNamespace(update=lambda: updates.append(timeline.paused))
    kit = SimpleNamespace(app=SimpleNamespace(get_app=lambda: app))
    sys.modules["omni"].kit = kit
    monkeypatch.setitem(sys.modules, "omni.kit", kit)
    monkeypatch.setitem(sys.modules, "omni.kit.app", kit.app)
    monkeypatch.delenv("I4H_LIVE_START_PAUSED", raising=False)
    pause_before_first_step()
    assert not timeline.paused and not updates
    monkeypatch.setenv("I4H_LIVE_START_PAUSED", "1")
    pause_before_first_step()
    # Kit applies a pause with its next update: without one a physics step still ran.
    assert timeline.paused and updates == [True]


def test_attached_camera_world_pose_reflects_joint_link_rotation():
    from i4h_arena.authoring_joints import world_pose

    stage, root = robot_stage(angle=0.0)
    camera = UsdGeom.Camera.Define(stage, f"{root.GetPath()}/Arm/Camera")
    before = world_pose(camera.GetPrim())
    pose_usd = UsdGeom.Xformable(stage.GetPrimAtPath(f"{root.GetPath()}/Arm"))
    pose_usd.MakeMatrixXform().Set(
        Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 60)).SetTranslateOnly(Gf.Vec3d(0.2, 0, 0))
    )
    after = world_pose(camera.GetPrim())
    assert after["world_rotation_xyzw"] != pytest.approx(before["world_rotation_xyzw"])


def test_two_consecutive_pose_saves_restore_joints_and_attached_camera(tmp_path):
    from i4h_arena.authoring_joints import pose_usd_preview, world_pose

    stage, root = robot_stage(angle=0.0, slide=0.0)
    path = str(root.GetPath())
    camera_path = f"{path}/Arm/Camera"
    UsdGeom.Camera.Define(stage, camera_path)
    for index, positions in enumerate(({"hinge": -0.5, "slider": 0.1}, {"hinge": 1.0, "slider": 0.2})):
        pose_usd_preview(root, positions)
        captured = usd_joint_positions(root)
        assert captured == pytest.approx(positions, abs=1e-6)
        camera_pose = world_pose(stage.GetPrimAtPath(camera_path))
        output = tmp_path / f"save-{index}.usda"
        stage.GetRootLayer().Export(str(output))
        stage = Usd.Stage.Open(str(output))
        root = stage.GetPrimAtPath(path)
        assert usd_joint_positions(root) == pytest.approx(captured, abs=1e-6)
        for key, value in camera_pose.items():
            assert world_pose(stage.GetPrimAtPath(camera_path))[key] == pytest.approx(value, abs=1e-6)


@pytest.mark.parametrize(
    "angle,lower,upper,expected",
    [
        (3.5, -0.018, 3.753, 3.5),  # Franka joint 6: valid beyond pi.
        (-3.5, -3.753, -0.018, -3.5),
        (7.5, 7.0, 8.0, 7.5),
        (-7.5, -8.0, -7.0, -7.5),
        (3.5, 0.0, math.inf, 3.5),
        (-3.5, -math.inf, -3.0, -3.5),
        (0.65, -math.inf, math.inf, 0.65),
        (3.5, -math.inf, math.inf, 3.5 - math.tau),
        (3.5, 3.5, 3.6, 3.5),
        (-3.5, -3.6, -3.5, -3.5),
    ],
)
def test_preview_hinge_selects_equivalent_angle_inside_declared_limits(angle, lower, upper, expected, tmp_path):
    stage, root = robot_stage(angle=angle)
    hinge = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"{root.GetPath()}/hinge"))
    hinge.CreateLowerLimitAttr(math.degrees(lower))
    hinge.CreateUpperLimitAttr(math.degrees(upper))
    assert usd_joint_positions(root)["hinge"] == pytest.approx(expected, abs=1e-6)
    # The same extraction must work after USD serialization as well as in memory.
    output = tmp_path / "wrapped-pose.usda"
    stage.GetRootLayer().Export(str(output))
    reopened = Usd.Stage.Open(str(output))
    assert usd_joint_positions(reopened.GetPrimAtPath(root.GetPath()))["hinge"] == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("angle,lower,upper", [(3.5, 0.0, 3.0), (-3.5, -3.0, 0.0), (0.65, 1.0, 2.0)])
def test_preview_hinge_without_any_equivalent_in_limits_is_still_refused(angle, lower, upper):
    stage, root = robot_stage(angle=angle)
    hinge = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"{root.GetPath()}/hinge"))
    hinge.CreateLowerLimitAttr(math.degrees(lower))
    hinge.CreateUpperLimitAttr(math.degrees(upper))
    with pytest.raises(ValueError, match="outside limits"):
        usd_joint_positions(root)


def test_preview_slider_is_not_wrapped_like_an_angle():
    stage, root = robot_stage(slide=0.12)
    slider = UsdPhysics.PrismaticJoint(stage.GetPrimAtPath(f"{root.GetPath()}/slider"))
    slider.CreateLowerLimitAttr(6.3)
    slider.CreateUpperLimitAttr(6.6)
    with pytest.raises(ValueError, match="outside limits"):
        usd_joint_positions(root)


def test_a_preview_pose_outside_limits_is_refused_before_anything_moves():
    """WF-AI-078 (Dec-19): set-joints wrote an out-of-limit pose, then every later joint read refused the robot."""
    from i4h_arena.authoring_joints import pose_usd_preview_checked, usd_joint_limits

    stage, root = robot_stage()
    joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(str(root.GetPath()) + "/hinge"))
    joint.CreateLowerLimitAttr(-30.0)
    joint.CreateUpperLimitAttr(60.0)
    assert usd_joint_limits(root)["hinge"] == pytest.approx((math.radians(-30), math.radians(60)))
    before = usd_joint_positions(root)
    with pytest.raises(ValueError, match="outside its limits.*nothing was moved"):
        pose_usd_preview_checked(root, {"hinge": -1.0, "slider": 0.3})
    assert usd_joint_positions(root) == pytest.approx(before)


def test_a_preview_pose_that_fails_after_posing_is_rolled_back(monkeypatch):
    from i4h_arena import authoring_joints

    stage, root = robot_stage()
    before = usd_joint_positions(root)
    arm = str(root.GetPath()) + "/Arm"

    def off_axis(root, joint_positions):  # a pose its links cannot hold: the arm shifted off its hinge
        _move(stage, arm, Gf.Matrix4d().SetTranslate(Gf.Vec3d(0.5, 0, 0)))

    monkeypatch.setattr(authoring_joints, "pose_usd_preview", off_axis)
    with pytest.raises(ValueError, match="cannot hold"):
        authoring_joints.pose_usd_preview_checked(root, {"hinge": 0.2})
    assert usd_joint_positions(root) == pytest.approx(before)


def test_a_camera_on_a_managed_robot_link_is_measured_where_the_simulation_holds_the_link(monkeypatch):
    # NVBug 7184853 (WF-AI-078, second G1 save): set-joints turned the waist 0.3 -> -0.2 rad on the paused managed
    # robot; USD kept the head link where the last physics step left it, so the export put the head camera 0.5 rad off.
    import sys
    import types

    import torch

    from i4h_arena.authoring_joints import world_pose
    from i4h_arena.ui import live

    stage = Usd.Stage.CreateInMemory()
    robot_prim = UsdGeom.Xform.Define(stage, "/World/envs/env_0/Robot").GetPrim()
    head = UsdGeom.Xform.Define(stage, "/World/envs/env_0/Robot/head_link")
    head.AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 1.0))  # where USD last saw the link
    camera = UsdGeom.Camera.Define(stage, "/World/envs/env_0/Robot/head_link/RobotHeadCam")
    camera.AddTranslateOp().Set(Gf.Vec3d(0.1, 0.0, 0.3))  # fixed on the link
    yaw = -0.5
    simulated = [2.0, 0.5, 1.0, 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]  # xyzw, the link's live pose
    robot = SimpleNamespace(
        cfg=SimpleNamespace(prim_path="/World/envs/env_.*/Robot"),
        body_names=["pelvis", "head_link"],
        data=SimpleNamespace(body_link_pose_w=torch.tensor([[[0.0, 0, 0, 0, 0, 0, 1], simulated]])),
    )
    scene = SimpleNamespace(articulations={"robot": robot}, env_prim_paths=["/World/envs/env_0"])
    monkeypatch.setattr(live, "current_env", lambda: SimpleNamespace(scene=scene))
    monkeypatch.setitem(sys.modules, "i4h_arena.tensor_utils", types.SimpleNamespace(to_torch=lambda value: value))

    pose = world_pose(camera.GetPrim())

    # the camera's 0.1 m forward offset turned with the link: (2 + 0.1 cos yaw, 0.5 + 0.1 sin yaw, 1.3)
    assert pose["world_position_m"] == pytest.approx(
        [2 + 0.1 * math.cos(yaw), 0.5 + 0.1 * math.sin(yaw), 1.3], abs=1e-6
    )
    assert pose["world_rotation_xyzw"] == pytest.approx(simulated[3:], abs=1e-6)
    # the robot's own prim and anything outside it stay on USD
    assert world_pose(robot_prim)["world_position_m"] == pytest.approx([0, 0, 0])
    monkeypatch.setattr(live, "current_env", lambda: None)
    assert world_pose(camera.GetPrim())["world_position_m"] == pytest.approx([1.1, 0, 1.3])


def test_a_pose_the_links_did_not_take_is_undone(monkeypatch):
    """The comparison with the asked-for joints came after the undo: a pose half taken stayed on the stage."""
    from i4h_arena import authoring_joints

    stage, root = robot_stage(angle=0.0, slide=0.0)
    before = {str(p.GetPath()): UsdGeom.Xformable(p).GetLocalTransformation() for p in stage.Traverse()}
    pose = authoring_joints.pose_usd_preview
    monkeypatch.setattr(authoring_joints, "pose_usd_preview", lambda root, _: pose(root, {"hinge": 0.4, "slider": 0.0}))
    with pytest.raises(ValueError, match=r"did not take the joint pose.*slider"):
        authoring_joints.pose_usd_preview_checked(root, {"hinge": 0.4, "slider": 0.1})
    assert {str(p.GetPath()): UsdGeom.Xformable(p).GetLocalTransformation() for p in stage.Traverse()} == before


def _edge(parent, child, fixed=True):
    edge = SimpleNamespace(parent=parent, child=child, fixed=fixed)
    edge.reversed = lambda: _edge(child, parent)
    return edge


def test_a_fixed_joint_written_backwards_still_carries_its_body():
    """The Franka's asset has TCP -> hand -> link 8: the hand stayed at the elbow of a posed arm (WF-AI-078)."""
    from i4h_arena.authoring_joints import joints_away_from_base

    edges = [
        _edge("TCP", "hand"),
        _edge("hand", "link8"),
        _edge("link7", "link8"),
        _edge("base", "link1", fixed=False),
        _edge("link1", "link7", fixed=False),
        _edge("hand", "finger", fixed=False),
        _edge("", "base"),
    ]
    walked = [(edge.parent, edge.child) for edge in joints_away_from_base(edges, {"link1", "link7", "finger"})]
    assert walked == [
        ("base", "link1"),
        ("link1", "link7"),
        ("link7", "link8"),
        ("link8", "hand"),
        ("hand", "TCP"),
        ("hand", "finger"),
    ]


def test_joints_the_usual_way_round_keep_their_direction():
    from i4h_arena.authoring_joints import joints_away_from_base

    edges = [_edge("base", "mount"), _edge("mount", "link1", fixed=False), _edge("link1", "tool")]
    assert joints_away_from_base(edges, {"link1"}) == edges
    # a slider that stands in the world has no body0; a second path to a body (a closed loop) is dropped
    rail = [
        _edge("", "cart", fixed=False),
        _edge("cart", "arm", fixed=False),
        _edge("cart", "arm2"),
        _edge("arm2", "arm"),
    ]
    walked = joints_away_from_base(rail, {"cart", "arm"})
    assert walked[0] is rail[0] and len({edge.child for edge in walked}) == len(walked) == 3


def test_paused_robots_are_drawn_at_their_simulated_links(monkeypatch):
    """A set-joints in a reopened scene moved the robot in physics and left the picture as it was (WF-AI-078)."""
    from i4h_arena import authoring_joints

    stage = Usd.Stage.CreateInMemory()
    for env in (0, 1):
        UsdGeom.Xform.Define(stage, f"/World/envs/env_{env}")
        UsdGeom.Xform.Define(stage, f"/World/envs/env_{env}/Robot")
        for link in ("base", "hand"):
            prim = UsdGeom.Xform.Define(stage, f"/World/envs/env_{env}/Robot/{link}").GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdGeom.Xform.Define(stage, f"/World/envs/env_{env}/Robot/base/hand")  # same name, no body
    drawn, updated = {}, []

    hierarchy = SimpleNamespace(
        set_world_xform=lambda path, world: drawn.__setitem__(path, Gf.Transform(Gf.Matrix4d(*world))),
        update_world_xforms=lambda: updated.append(len(drawn)),
    )
    fabric = SimpleNamespace(GetFabricId=lambda: 1, GetStageIdAsStageId=lambda: 2)
    usdrt = SimpleNamespace(
        Usd=SimpleNamespace(Stage=SimpleNamespace(Attach=lambda _: fabric)),
        Gf=SimpleNamespace(Matrix4d=lambda *values: values),
        Sdf=SimpleNamespace(Path=str),
        hierarchy=SimpleNamespace(IFabricHierarchy=lambda: SimpleNamespace(get_fabric_hierarchy=lambda *_: hierarchy)),
    )
    context = SimpleNamespace(get_stage=lambda: stage, get_stage_id=lambda: 7)
    omni = SimpleNamespace(usd=SimpleNamespace(get_context=lambda: context))
    tensors = SimpleNamespace(to_torch=lambda value: value)
    for name, module in {
        "omni": omni,
        "omni.usd": omni.usd,
        "usdrt": usdrt,
        "i4h_arena.tensor_utils": tensors,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    torch = pytest.importorskip("torch")
    poses = torch.tensor(
        [[[0, 0, 0, 0, 0, 0, 1.0], [1, 2, 3, 0, 0, 1, 0]], [[5, 0, 0, 0, 0, 0, 1.0], [6, 2, 3, 0, 0, 1, 0]]]
    )
    robot = SimpleNamespace(
        body_names=["base", "hand"],
        cfg=SimpleNamespace(prim_path="/World/envs/env_.*/Robot"),
        data=SimpleNamespace(body_link_pose_w=poses),
    )
    scene = SimpleNamespace(articulations={"robot": robot}, env_prim_paths=["/World/envs/env_0", "/World/envs/env_1"])
    authoring_joints.draw_managed_robots(SimpleNamespace(scene=scene))
    assert {path: tuple(pose.GetTranslation()) for path, pose in drawn.items()} == {
        "/World/envs/env_0/Robot/base": (0, 0, 0),
        "/World/envs/env_0/Robot/hand": (1, 2, 3),
        "/World/envs/env_1/Robot/base": (5, 0, 0),
        "/World/envs/env_1/Robot/hand": (6, 2, 3),
    }
    turn = drawn["/World/envs/env_0/Robot/hand"].GetRotation()
    assert tuple(turn.TransformDir(Gf.Vec3d(1, 0, 0))) == pytest.approx((-1, 0, 0))  # half a turn about z
    assert all(tuple(pose.GetScale()) == pytest.approx((1, 1, 1)) for pose in drawn.values())
    assert updated == [4]
    # The simulated pose has no scale: a robot added at twice its size stays that size.
    UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World/envs/env_1/Robot")).SetScale(Gf.Vec3f(2, 2, 2))
    authoring_joints.draw_managed_robots(SimpleNamespace(scene=scene))
    assert tuple(drawn["/World/envs/env_1/Robot/hand"].GetScale()) == pytest.approx((2, 2, 2))
    assert tuple(drawn["/World/envs/env_1/Robot/hand"].GetTranslation()) == pytest.approx((6, 2, 3))
    assert tuple(drawn["/World/envs/env_0/Robot/hand"].GetScale()) == pytest.approx((1, 1, 1))
    authoring_joints.draw_managed_robots(SimpleNamespace(scene=SimpleNamespace()))  # a scene without robots
