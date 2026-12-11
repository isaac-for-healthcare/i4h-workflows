# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""STAR reach under the Newton preset (NVBugs 7192060, 7227148)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ARENA = Path(__file__).parents[1] / "i4h_arena"


def _module_cfg_is_physx(star) -> bool:
    from isaaclab_physx.sim.schemas import PhysxRigidBodyPropertiesCfg

    props = star.STAR_HIGH_PD_CFG.spawn.rigid_props
    return isinstance(props, PhysxRigidBodyPropertiesCfg) and props.disable_gravity is True


@pytest.mark.parametrize("newton", [False, True])
def test_the_star_arm_is_weightless_on_both_backends(newton: bool) -> None:
    """Newton ignores physxRigidBody:disableGravity; without gravcomp the arm hung and missed its 3 cm target."""
    from isaaclab_physx.sim.schemas import PhysxRigidBodyPropertiesCfg

    from i4h_arena.embodiments import star

    embodiment = star.StarEmbodiment(enable_cameras=False, enable_material_randomization=False, newton=newton)
    props = embodiment.scene_config.robot.spawn.rigid_props

    assert props.disable_gravity is True
    if newton:
        assert props.gravcomp == 1.0
    else:  # PhysX builds exactly today's cfg
        assert isinstance(props, PhysxRigidBodyPropertiesCfg)
        assert props.max_depenetration_velocity == 5.0
    # No shared-state leak into the module-level cfg.
    assert _module_cfg_is_physx(star)


def test_the_star_arm_joints_get_armature_only_under_newton() -> None:
    """MuJoCo steps drive stiffness explicitly; without armature the light wrist blew up at k = 400, dt = 1/60 s."""
    from i4h_arena.embodiments import _star_newton, star

    k, dt = 400.0, 1.0 / 60.0
    wrist_inertia = 0.0037  # star_link_7's largest principal inertia [kg m^2]
    assert _star_newton.STAR_ARM_ARMATURE > 0.0
    assert (k / (wrist_inertia + _star_newton.STAR_ARM_ARMATURE)) ** 0.5 * dt < 2.0

    newton = star.StarEmbodiment(enable_cameras=False, enable_material_randomization=False, newton=True)
    physx = star.StarEmbodiment(enable_cameras=False, enable_material_randomization=False, newton=False)

    newton_actuators = newton.scene_config.robot.actuators
    assert newton_actuators["star"].armature == _star_newton.STAR_ARM_ARMATURE
    assert newton_actuators["star"].stiffness == 400.0 and newton_actuators["star"].damping == 80.0
    assert newton_actuators["star"].effort_limit_sim == 87.0
    assert physx.scene_config.robot.actuators["star"].armature in (None, 0.0)
    assert star.STAR_HIGH_PD_CFG.actuators["star"].armature in (None, 0.0)


def test_the_star_tool_joint_gets_armature_only_under_newton() -> None:
    """MuJoCo-Warp 4.1 stops on |qacc| > 1e10; the near-massless endo360 tool joint crossed it (NVBug 7227148)."""
    from i4h_arena.embodiments import _star_newton, star

    k, dt, effort = 2e3, 1.0 / 60.0, 200.0  # the endo360 drive in star.py; reach scenes step at 1/60 s
    armature = _star_newton.STAR_TOOL_ARMATURE
    assert armature > 0.0
    # The tool links weigh 1e-5 kg, so the armature alone must keep the explicit stiffness step stable ...
    assert (k / armature) ** 0.5 * dt < 2.0
    # ... and the drive's own acceleration far below MuJoCo's BADQACC bound (mjMAXVAL = 1e10).
    assert effort / armature < 1e10 / 1e6

    newton = star.StarEmbodiment(enable_cameras=False, enable_material_randomization=False, newton=True)
    physx = star.StarEmbodiment(enable_cameras=False, enable_material_randomization=False, newton=False)

    tool = newton.scene_config.robot.actuators["endo360"]
    assert tool.armature == armature
    assert (tool.stiffness, tool.damping, tool.effort_limit_sim, tool.velocity_limit_sim) == (2e3, 1e2, 200.0, 0.2)
    assert physx.scene_config.robot.actuators["endo360"].armature in (None, 0.0)
    assert star.STAR_HIGH_PD_CFG.actuators["endo360"].armature in (None, 0.0)


def test_a_newton_star_leaves_later_physx_stars_unchanged() -> None:
    """Building a Newton STAR first must not turn a later PhysX STAR into a MuJoCo one."""
    from isaaclab_physx.sim.schemas import PhysxRigidBodyPropertiesCfg

    from i4h_arena.embodiments import star

    star.StarEmbodiment(enable_cameras=False, enable_material_randomization=False, newton=True)
    physx = star.StarEmbodiment(enable_cameras=False, enable_material_randomization=False, newton=False)

    props = physx.scene_config.robot.spawn.rigid_props
    assert isinstance(props, PhysxRigidBodyPropertiesCfg)
    assert props.disable_gravity is True and props.max_depenetration_velocity == 5.0
    assert _module_cfg_is_physx(star)


def test_surgical_scenes_pass_the_newton_preset_to_the_star() -> None:
    text = (ARENA / "scenes" / "_surgical.py").read_text()
    cls = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "SurgicalScene")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_embodiment")
    call = next(n for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "StarEmbodiment")
    kw = {k.arg: ast.unparse(k.value) for k in call.keywords if k.arg}

    assert kw.get("newton") == "self._newton()"
