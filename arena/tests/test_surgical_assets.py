# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
from pathlib import Path

import pytest


def test_default_surgical_table_uses_static_usd_spawner() -> None:
    source_path = Path(__file__).parents[1] / "i4h_arena" / "assets" / "_surgical.py"
    module = ast.parse(source_path.read_text())
    scene_cfg = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "SurgicalSceneCfg")
    table_assignment = next(
        node
        for node in scene_cfg.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "table" for target in node.targets)
    )

    assert isinstance(table_assignment.value, ast.Call)
    assert isinstance(table_assignment.value.func, ast.Name)
    assert table_assignment.value.func.id == "AssetBaseCfg"
    spawn_keyword = next(keyword for keyword in table_assignment.value.keywords if keyword.arg == "spawn")
    assert isinstance(spawn_keyword.value, ast.Call)
    func_keyword = next(keyword for keyword in spawn_keyword.value.keywords if keyword.arg == "func")
    assert isinstance(func_keyword.value, ast.Name)
    assert func_keyword.value.id == "_spawn_static_usd"


def test_organs_needle_uses_collision_ready_asset() -> None:
    source_path = Path(__file__).parents[1] / "i4h_arena" / "assets" / "_surgical.py"
    module = ast.parse(source_path.read_text())
    scene_cfg = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "SurgicalSceneCfg")
    needle_assignment = next(
        node
        for node in scene_cfg.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "organs_needle_object" for target in node.targets)
    )
    spawn_keyword = next(keyword for keyword in needle_assignment.value.keywords if keyword.arg == "spawn")
    usd_keyword = next(keyword for keyword in spawn_keyword.value.keywords if keyword.arg == "usd_path")

    assert isinstance(usd_keyword.value, ast.Name)
    assert usd_keyword.value.id == "NEEDLE_SDF_USD"


ARENA = Path(__file__).parents[1] / "i4h_arena"
#: The suture needle's wire is 1.65 mm thick at the scene's 0.4 scale (see embodiments/_psm_newton.py).
NEEDLE_WIRE_RADIUS_M = 0.5 * 1.65e-3


def _rigid_prop(scene_object: str, name: str) -> ast.expr:
    """The ``name`` keyword of ``scene_object``'s ``rigid_props`` in ``SurgicalSceneCfg``."""
    module = ast.parse((ARENA / "assets" / "_surgical.py").read_text())
    scene_cfg = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "SurgicalSceneCfg")
    assignment = next(
        node
        for node in scene_cfg.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == scene_object for target in node.targets)
    )
    spawn = next(keyword.value for keyword in assignment.value.keywords if keyword.arg == "spawn")
    rigid_props = next(keyword.value for keyword in spawn.keywords if keyword.arg == "rigid_props")
    return next(keyword.value for keyword in rigid_props.keywords if keyword.arg == name)


def _module_constant(path: Path, name: str) -> float:
    module = ast.parse(path.read_text())
    assignment = next(
        node
        for node in module.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
    )
    return float(ast.literal_eval(assignment.value))


def _lift_scene_sim_dt() -> float:
    module = ast.parse((ARENA / "scenes" / "_surgical.py").read_text())
    lift_scene = next(
        node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "SurgicalLiftScene"
    )
    sim_dt = next(
        node.value
        for node in lift_scene.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "sim_dt"
    )
    assert isinstance(sim_dt, ast.BinOp) and isinstance(sim_dt.op, ast.Div)
    return float(ast.literal_eval(sim_dt.left)) / float(ast.literal_eval(sim_dt.right))


@pytest.mark.parametrize("needle", ["needle_object", "organs_needle_object"])
def test_needle_depenetration_cannot_carry_it_past_its_own_wire_in_one_solver_step(needle: str) -> None:
    """NVBug 7233927: the jaws hold the needle by an overlap of about 0.1 mm at their tips.

    At the source task's 1.0 m/s PhysX could move the 0.13 g needle 5 mm in one 5 ms solver step to
    resolve that overlap. The needle rattled between the jaw pads instead of resting in them, and on
    DGX Spark at the default seed it was thrown out of them 28 mm above the table.
    """
    value = _rigid_prop(needle, "max_depenetration_velocity")

    assert isinstance(value, ast.Name) and value.id == "NEEDLE_MAX_DEPENETRATION_VELOCITY"
    speed = _module_constant(ARENA / "assets" / "_surgical.py", "NEEDLE_MAX_DEPENETRATION_VELOCITY")
    assert 0.0 < speed * _lift_scene_sim_dt() <= NEEDLE_WIRE_RADIUS_M


def test_block_keeps_the_source_task_depenetration_speed() -> None:
    """The block lifts on every host with the source value; the needle's limit is the needle's alone."""
    value = _rigid_prop("block_object", "max_depenetration_velocity")

    assert isinstance(value, ast.Constant) and value.value == 1.0
