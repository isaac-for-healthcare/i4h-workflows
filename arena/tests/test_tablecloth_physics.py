# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The coupled tablecloth physics keeps the cloth out of MuJoCo (NVBug 7163495).

Newton's SolverMuJoCo turns cloth with active particles into MuJoCo flexes, and
MuJoCo 4 refuses the tablecloth's ``implicitfast`` integrator for them, so both
tablecloth workflows exited while the scene was built.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

newton = pytest.importorskip("newton")
wp = pytest.importorskip("warp")

CLOTH_PHYSICS = Path(__file__).parents[1] / "i4h_arena" / "envcfg" / "tablecloth" / "cloth_physics.py"


def _robot_and_cloth() -> newton.Model:
    """One jointed rigid body (the robot's part) beside a small cloth grid (VBD's part)."""
    builder = newton.ModelBuilder()
    body = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
    joint = builder.add_joint_revolute(parent=-1, child=body, axis=(0.0, 1.0, 0.0))
    builder.add_articulation([joint])
    builder.add_cloth_grid(
        pos=wp.vec3(0.5, 0.0, 0.5),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=3,
        dim_y=3,
        cell_x=0.05,
        cell_y=0.05,
        mass=0.01,
    )
    return builder.finalize(device="cpu")


def _flags(model: newton.Model):
    return model.particle_flags.numpy().copy()


def test_mujoco_refuses_the_cloth_it_is_handed():
    """The failure on main: SolverMuJoCo converts the cloth and MuJoCo rejects implicitfast for it."""
    model = _robot_and_cloth()
    with pytest.raises(ValueError, match="flex elasticity"):
        newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True, integrator="implicitfast")


def test_mujoco_builds_the_robot_only_while_the_particles_are_hidden():
    from i4h_arena.envcfg.tablecloth.rigid_mjwarp import particles_inactive

    model = _robot_and_cloth()
    before = _flags(model)
    assert (before & int(newton.ParticleFlags.ACTIVE)).all()

    with particles_inactive(model):
        solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True, integrator="implicitfast")

    assert solver.mj_model.nflex == 0
    assert solver.mj_model.njnt == 1  # the robot's joint; no particle slide joints
    assert (_flags(model) == before).all()  # VBD, built next, still sees active cloth


def test_the_particle_flags_come_back_when_the_build_fails():
    from i4h_arena.envcfg.tablecloth.rigid_mjwarp import particles_inactive

    model = _robot_and_cloth()
    before = _flags(model)
    with pytest.raises(RuntimeError), particles_inactive(model):
        raise RuntimeError("solver build failed")
    assert (_flags(model) == before).all()


def test_the_rigid_manager_gives_mujoco_no_cloth():
    from isaaclab_newton.physics import MJWarpSolverCfg

    from i4h_arena.envcfg.tablecloth.rigid_mjwarp import RigidOnlyMJWarpManager

    model = _robot_and_cloth()
    before = _flags(model)
    cfg = MJWarpSolverCfg(class_type=RigidOnlyMJWarpManager, use_mujoco_cpu=True, integrator="implicitfast")

    solver = RigidOnlyMJWarpManager._create_solver(model, cfg)

    assert solver.mj_model.nflex == 0
    assert (_flags(model) == before).all()


def test_the_tablecloth_physics_uses_the_rigid_manager():
    """Both G1 and H2 tablecloth scenes take their physics from make_newton_physics()."""
    tree = ast.parse(CLOTH_PHYSICS.read_text())
    make = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "make_newton_physics")
    rigid = next(
        kw.value
        for call in ast.walk(make)
        if isinstance(call, ast.Call)
        for kw in call.keywords
        if kw.arg == "rigid_solver_cfg"
    )
    class_type = next(kw.value for kw in rigid.keywords if kw.arg == "class_type")
    assert isinstance(class_type, ast.Name) and class_type.id == "RigidOnlyMJWarpManager"
