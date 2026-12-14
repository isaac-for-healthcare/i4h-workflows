# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dVRK PSM lift workflows under the Newton preset (NVBug 6928490).

Most of the PSM scene wiring is checked from source; the Newton settings, the
dual-arm env tuning and the mesh handling are exercised directly.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from pxr import Sdf, Usd

from i4h_arena import newton_meshes
from i4h_arena.embodiments import _psm_newton

ARENA = Path(__file__).parents[1] / "i4h_arena"


def _psm_cfg() -> SimpleNamespace:
    return SimpleNamespace(
        spawn=SimpleNamespace(rigid_props=SimpleNamespace(disable_gravity=True)),
        actuators={"psm": SimpleNamespace(armature=0.0), "psm_tool": SimpleNamespace(stiffness=500.0)},
    )


def test_the_arm_is_weightless_through_mujoco_gravity_compensation() -> None:
    """Newton ignores physxRigidBody:disableGravity; the insertion joint sagged 7-8 mm."""
    cfg = _psm_cfg()

    _psm_newton.configure_psm_articulation(cfg)

    assert cfg.spawn.rigid_props.gravcomp == 1.0
    assert cfg.spawn.rigid_props.disable_gravity is True


def test_the_jaw_drive_is_critically_damped_with_armature_on_the_light_links() -> None:
    """Without armature and damping the jaws swung past their limits from the first step."""
    cfg = _psm_cfg()

    _psm_newton.configure_psm_articulation(cfg)

    jaw = cfg.actuators["psm_tool"]
    critical = 2.0 * math.sqrt(jaw.stiffness * jaw.armature)
    assert jaw.damping == pytest.approx(critical, rel=0.1)
    assert jaw.armature > 0.0
    assert cfg.actuators["psm"].armature == _psm_newton.ARM_ARMATURE


@pytest.mark.parametrize("disabled", [True, False])
def test_only_objects_physx_holds_weightless_get_gravity_compensation(disabled: bool) -> None:
    original = SimpleNamespace(disable_gravity=disabled)
    asset = SimpleNamespace(spawn=SimpleNamespace(rigid_props=original))

    _psm_newton.compensate_gravity_if_disabled(asset)

    assert (asset.spawn.rigid_props is not original) is disabled


def _source(path: Path) -> str:
    return path.read_text()


def test_the_psm_applies_newton_settings_and_the_ik_offset_only_when_asked() -> None:
    source = _source(ARENA / "embodiments" / "psm.py")
    assert "if newton:\n            configure_psm_articulation(self.scene_config.robot)" in source
    assert "configure_psm_articulation(self.scene_config.robot_1)" in source
    assert "configure_psm_articulation(self.scene_config.robot_2)" in source
    assert "body_offset=(" in source and "if ik_body_offset is not None" in source


def test_surgical_scenes_select_newton_settings_from_the_preset() -> None:
    text = _source(ARENA / "scenes" / "_surgical.py")
    cls = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "SurgicalScene")
    newton = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_newton")
    assert 'getattr(self.args, "presets", None) == "newton"' in ast.get_source_segment(text, newton)
    embodiment = ast.get_source_segment(
        text, next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_embodiment")
    )
    assert 'shared["ik_body_offset"] = (0.0, 0.0, _psm_newton.GRASP_DEPTH_M)' in embodiment
    # The needle closes to the scene's own pose under both backends (NVBug 7192053): closing
    # fully under Newton drove the jaws through the wire.
    assert "NEEDLE_GRIPPER_CLOSE" not in embodiment
    assert not hasattr(_psm_newton, "NEEDLE_GRIPPER_CLOSE")


def test_the_needle_gets_mujocos_stiffest_stable_contact_and_takes_precedence() -> None:
    """At MuJoCo's default 20 ms the jaws pressed 1.2 mm into the 1.65 mm wire and it slipped out (NVBug 7192053)."""
    from isaaclab.sim.schemas import UsdPhysicsCollisionCfg
    from isaaclab_newton.sim.schemas import MujocoCollisionCfg

    authored = UsdPhysicsCollisionCfg(collision_enabled=True)
    asset = SimpleNamespace(spawn=SimpleNamespace(collision_props=[authored]))

    _psm_newton.stiffen_needle_contacts(asset, solver_dt=0.0025)

    kept, contact = asset.spawn.collision_props
    assert kept is authored
    assert isinstance(contact, MujocoCollisionCfg)
    # Two solver steps: shorter, MuJoCo's refsafe clamps it back to this.
    assert contact.solref == pytest.approx((0.005, 1.0))
    assert contact.priority > 0  # equal priorities would average in the jaws' 20 ms


def test_the_needle_contact_joins_every_form_isaac_lab_accepts_for_collision_props() -> None:
    """A bare fragment or a pattern mapping keeps its fragments; a legacy cfg is refused, not mangled."""
    from isaaclab.sim.schemas import CollisionPropertiesCfg, UsdPhysicsCollisionCfg
    from isaaclab_newton.sim.schemas import MujocoCollisionCfg

    authored = UsdPhysicsCollisionCfg(collision_enabled=True)

    bare = SimpleNamespace(spawn=SimpleNamespace(collision_props=authored))
    _psm_newton.stiffen_needle_contacts(bare, solver_dt=0.0025)
    kept, contact = bare.spawn.collision_props
    assert kept is authored and isinstance(contact, MujocoCollisionCfg)

    mapping = SimpleNamespace(spawn=SimpleNamespace(collision_props={"/.*": [authored], "": []}))
    _psm_newton.stiffen_needle_contacts(mapping, solver_dt=0.0025)
    props = mapping.spawn.collision_props
    assert set(props) == {"/.*", ""}
    assert props["/.*"][0] is authored
    assert all(isinstance(fragments[-1], MujocoCollisionCfg) for fragments in props.values())

    legacy = SimpleNamespace(spawn=SimpleNamespace(collision_props=CollisionPropertiesCfg()))
    with pytest.raises(TypeError, match="legacy CollisionPropertiesCfg"):
        _psm_newton.stiffen_needle_contacts(legacy, solver_dt=0.0025)


def test_the_needle_scene_needs_the_newton_substep_count() -> None:
    """Falling back to one substep would silently halve the needle's contact stiffness."""
    import argparse

    from i4h_arena.scenes.base import load_scene

    scene = load_scene("psm_needle", argparse.Namespace(presets="newton"), register_assets=False)
    env_cfg = _lift_env_cfg()
    env_cfg.sim.physics = SimpleNamespace()

    with pytest.raises(AttributeError, match="num_substeps"):
        scene.configure_env_cfg(env_cfg)


def _lift_env_cfg() -> SimpleNamespace:
    obj = SimpleNamespace(
        spawn=SimpleNamespace(rigid_props=SimpleNamespace(disable_gravity=False), collision_props=None)
    )
    # The lift scenes step at 200 Hz; Arena's Newton preset takes two solver substeps per step.
    return SimpleNamespace(
        scene=SimpleNamespace(object=obj), sim=SimpleNamespace(dt=1.0 / 200.0, physics=SimpleNamespace(num_substeps=2))
    )


@pytest.mark.parametrize(
    ("scene_name", "presets", "stiffened"),
    [
        ("psm_needle", "newton", True),
        ("psm_needle_organs", "newton", True),
        ("psm_block", "newton", False),
        ("psm_needle", "physx", False),
    ],
)
def test_only_the_needle_scenes_stiffen_its_contacts_and_only_under_newton(
    monkeypatch: pytest.MonkeyPatch, scene_name: str, presets: str, stiffened: bool
) -> None:
    import argparse

    from i4h_arena.scenes.base import load_scene

    monkeypatch.setattr(newton_meshes, "decompose_bodies", lambda *suffixes: None)
    scene = load_scene(scene_name, argparse.Namespace(presets=presets), register_assets=False)
    env_cfg = _lift_env_cfg()

    scene.configure_env_cfg(env_cfg)

    props = env_cfg.scene.object.spawn.collision_props
    if stiffened:
        (contact,) = props
        assert contact.solref == pytest.approx((2 * (1.0 / 200.0) / 2, 1.0))
    else:
        assert props is None


_IDENTITY = [0.0, 0.0, 0.0, 1.0]
#: The dual-PSM arm 1 after a reset: root at (0.2, 0, 0.15), tool tip 59.3 mm below it.
_ROOT_W = [0.2, 0.0, 0.15]
_TIP_W = [0.2, 0.0, 0.0907]


def _reach_env(
    steps_since_reset: list[int],
    sensor_pos_w: list[float],
    sensor_quat_w: list[float],
    *,
    target_link: str = "psm_tool_tip_link",
    offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> SimpleNamespace:
    """A reach env whose frame sensor reads ``sensor_*`` while the tool-tip link is at ``_TIP_W``."""
    n = len(steps_since_reset)
    link_pose_w = torch.tensor([[[9.0, 9.0, 9.0, *_IDENTITY], [*_TIP_W, *_IDENTITY]]]).repeat(n, 1, 1)
    robot = SimpleNamespace(
        body_names=["psm_base_link", "psm_tool_tip_link"],
        data=SimpleNamespace(
            root_state_w=torch.tensor([[*_ROOT_W, *_IDENTITY, *([0.0] * 6)]]).repeat(n, 1),
            body_link_pose_w=link_pose_w,
        ),
    )
    frame = SimpleNamespace(
        cfg=SimpleNamespace(
            target_frames=[
                SimpleNamespace(
                    prim_path=f"{{ENV_REGEX_NS}}/Robot_1/{target_link}",
                    offset=SimpleNamespace(pos=offset_pos, rot=tuple(_IDENTITY)),
                )
            ]
        ),
        data=SimpleNamespace(
            target_pos_w=torch.tensor([[sensor_pos_w]]).repeat(n, 1, 1),
            target_quat_w=torch.tensor([[sensor_quat_w]]).repeat(n, 1, 1),
        ),
    )
    return SimpleNamespace(
        scene={"robot_1": robot, "ee_frame": frame},
        episode_length_buf=torch.tensor(steps_since_reset),
    )


def _tool_tip(env: SimpleNamespace) -> tuple[torch.Tensor, torch.Tensor]:
    from i4h_arena.envcfg._surgical import tcp_pose_in_root

    return tcp_pose_in_root(env, "ee_frame", "robot_1")


def test_the_tool_tip_before_the_first_newton_step_is_the_links_pose_not_the_unevaluated_sensor() -> None:
    """Newton fills the frame sensor inside the physics step; before it the sensor reads zeros.

    The reach policy held that reading on its first tick: (-0.2, 0, -0.15) with a zero
    quaternion, which kicked both dual-PSM arms and ended in BADQACC on DGX Spark, seed 9.
    """
    unevaluated = _reach_env([0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])

    pos, quat = _tool_tip(unevaluated)

    assert torch.allclose(pos, torch.tensor([[0.0, 0.0, -0.0593]]), atol=1e-6)
    assert torch.allclose(quat, torch.tensor([_IDENTITY]))


def test_the_tool_tip_after_a_step_is_the_frame_sensors_reading() -> None:
    measured = [0.21, 0.0, 0.05]
    env = _reach_env([0, 3], measured, _IDENTITY)

    pos, _ = _tool_tip(env)

    assert torch.allclose(pos[0], torch.tensor([0.0, 0.0, -0.0593]), atol=1e-6), "reset, not stepped: the link"
    assert torch.allclose(pos[1], torch.tensor([0.01, 0.0, -0.1]), atol=1e-6), "stepped: the sensor"


def test_the_tool_tip_before_the_first_step_keeps_the_frames_offset() -> None:
    env = _reach_env([0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], offset_pos=(0.0, 0.0, 0.005))

    pos, _ = _tool_tip(env)

    assert torch.allclose(pos, torch.tensor([[0.0, 0.0, -0.0543]]), atol=1e-6)


def test_a_frame_that_is_not_on_a_robot_link_keeps_the_sensors_reading() -> None:
    env = _reach_env([0], [0.21, 0.0, 0.05], _IDENTITY, target_link="TCP")

    pos, _ = _tool_tip(env)

    assert torch.allclose(pos, torch.tensor([[0.01, 0.0, -0.1]]), atol=1e-6)


@pytest.mark.parametrize("newton", [False, True])
def test_the_dual_psm_keeps_physics_replication_only_on_newton(newton: bool) -> None:
    """Isaac Lab 3 builds the Newton model only through replication; without it neither arm was in the model."""
    from i4h_arena.embodiments.psm import DualPsmEmbodiment
    from i4h_arena.envcfg._surgical import SurgicalReachEnvCfg

    env_cfg = SimpleNamespace(
        scene=SimpleNamespace(replicate_physics=True, env_spacing=1.0),
        sim=SimpleNamespace(physics=SimpleNamespace()),
    )
    embodiment = DualPsmEmbodiment(enable_cameras=False, enable_material_randomization=False, newton=newton)

    # The order the scene's env cfg callback applies them in: task, then embodiment.
    env_cfg = embodiment.tune_env_cfg(SurgicalReachEnvCfg.dual_psm().tune_env_cfg(env_cfg))

    assert env_cfg.scene.replicate_physics is newton


# -- newton_meshes -------------------------------------------------------------
MESH, BOX = 8, 7  # newton.GeoType values
COLLIDE = 2  # newton.ShapeFlags.COLLIDE_SHAPES
DYNAMIC, KINEMATIC = 1, 2  # newton.BodyFlags values


def _builder() -> SimpleNamespace:
    return SimpleNamespace(
        body_label=[
            "/World/envs/env_0/Robot/psm_tool_gripper1_link",
            "/World/envs/env_0/Object",
            "/World/envs/env_0/Organs/models_topo_blender/Back_muscles_topo_blender",
        ],
        body_flags=[DYNAMIC, DYNAMIC, KINEMATIC],
        shape_type=[MESH, MESH, MESH, BOX, MESH, MESH],
        shape_flags=[COLLIDE, COLLIDE, COLLIDE, COLLIDE, 0, COLLIDE],
        shape_body=[0, 1, -1, 1, 1, 2],
        shape_label=["jaw", "Object/Needle", "table", "Object/box", "Object/visual", "Back_muscles"],
    )


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(newton_meshes, "_SUFFIXES", set())
    monkeypatch.setattr(newton_meshes, "_keep_static", False)


def test_a_registered_body_is_decomposed_and_every_other_collision_mesh_hulled(registry) -> None:
    newton_meshes._SUFFIXES.add("/Object")

    decompose, hull = newton_meshes._split(_builder())

    assert decompose == [1]
    assert hull == [0, 2, 5]  # the box and the non-colliding mesh are left alone


def test_static_meshes_can_stay_triangle_meshes(registry) -> None:
    newton_meshes._SUFFIXES.add("/Object")
    newton_meshes._keep_static = True

    assert newton_meshes._split(_builder()) == ([1], [0])


def test_a_kinematic_bodys_mesh_is_static_scenery_too(registry) -> None:
    """The organ bed's only collider sits on a kinematic body; as a hull it enclosed the needle and the tool."""
    newton_meshes._keep_static = True

    decompose, hull = newton_meshes._split(_builder())

    assert 5 not in decompose + hull
    assert hull == [0, 1]  # dynamic bodies' meshes are still hulled


def test_only_the_cloners_blanket_hull_request_is_split(registry) -> None:
    calls: list[tuple] = []

    def original(builder, method, shape_indices, **kwargs):
        calls.append((method, shape_indices, kwargs))
        return set(shape_indices or ())

    approximate = newton_meshes._wrap(original)
    newton_meshes._SUFFIXES.add("/Object")

    approximate(_builder(), "convex_hull", keep_visual_shapes=True)
    approximate(_builder(), "convex_hull", [0])

    assert calls[0] == ("convex_hull", [0, 2, 5], {"keep_visual_shapes": True})
    assert calls[1] == ("coacd", [1], {"keep_visual_shapes": True, "threshold": newton_meshes.COACD_THRESHOLD})
    assert calls[2] == ("convex_hull", [0], {})


def _l_prism() -> tuple[list[tuple[float, float, float]], list[int]]:
    """A closed L-shaped prism, 2 cm across: concave, so CoACD splits it into parts."""
    outline = [(0.0, 0.0), (0.02, 0.0), (0.02, 0.005), (0.005, 0.005), (0.005, 0.02), (0.0, 0.02)]
    vertices = [(x, y, z) for z in (0.0, 0.005) for x, y in outline]
    cap = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5)]
    indices = [i for a, b, c in cap for i in (a, c, b)] + [i for a, b, c in cap for i in (a + 6, b + 6, c + 6)]
    for i in range(6):
        j = (i + 1) % 6
        indices += [i, j, j + 6, i, j + 6, i + 6]
    return vertices, indices


def test_newtons_own_builder_keeps_the_kinematic_bed_a_mesh_and_the_parts_gap(registry) -> None:
    """The kinematic organ bed stays a triangle mesh; the decomposed object's parts keep the configured gap.

    Newton before 1.5 gave the extra parts its 0.1 m default gap: about 100 speculative
    contacts a step with the organ bed, and NaN every few episodes (NVBug 6928490).
    """
    newton = pytest.importorskip("newton")
    vertices, indices = _l_prism()
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(gap=0.01)
    bed = builder.add_body(label="/World/envs/env_0/Organs/Back_muscles", is_kinematic=True)
    builder.add_shape_mesh(bed, mesh=newton.Mesh(vertices, indices), cfg=cfg)
    needle = builder.add_body(label="/World/envs/env_0/Object")
    builder.add_shape_mesh(needle, mesh=newton.Mesh(vertices, indices), cfg=cfg)
    newton_meshes._SUFFIXES.add("/Object")
    newton_meshes._keep_static = True

    newton_meshes._wrap(newton.ModelBuilder.approximate_meshes)(builder, "convex_hull", keep_visual_shapes=True)

    assert builder.shape_type[0] == newton.GeoType.MESH
    parts = [
        shape
        for shape, body in enumerate(builder.shape_body)
        if body == needle and builder.shape_flags[shape] & COLLIDE
    ]
    assert len(parts) > 1
    assert all(builder.shape_type[shape] == newton.GeoType.CONVEX_MESH for shape in parts)
    assert [builder.shape_gap[shape] for shape in parts] == pytest.approx([0.01] * len(parts))


def test_payloads_without_a_file_format_plugin_are_found(tmp_path: Path) -> None:
    layer = Sdf.Layer.CreateNew(str(tmp_path / "organs.usda"))
    stage = Usd.Stage.Open(layer)
    world = stage.DefinePrim("/World", "Xform")
    stage.SetDefaultPrim(world)
    stage.DefinePrim("/World/Operating_table", "Xform").GetPayloads().AddPayload("./models/table.obj")
    stage.DefinePrim("/World/Liver", "Xform").GetPayloads().AddPayload("./models/liver.usd")
    layer.Save()

    assert newton_meshes.unreadable_payload_prims(str(tmp_path / "organs.usda")) == ["Operating_table"]


def test_destinations_cover_every_environment_a_regex_spawn_reaches() -> None:
    stage = Usd.Stage.CreateInMemory()
    for env in range(2):
        stage.DefinePrim(f"/World/envs/env_{env}", "Xform")

    assert newton_meshes._destinations(stage, "/World/envs/env_.*/Organs") == [
        "/World/envs/env_0/Organs",
        "/World/envs/env_1/Organs",
    ]
    assert newton_meshes._destinations(stage, "/World/Organs") == ["/World/Organs"]
