# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""scripts/apply_authored_snapshot.py: the documented scaffold bake (local-agent/agent-guidance.md:69-70), by a script.

NVBug 7184853: on DGX Station the Local Agent wrote the G1 bake by hand; the robot was missing after the reopen and the
hand-written source called Pose(position_m=...), which the runtime does not accept.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

ROOT = Path(__file__).parents[1]


def _load(name: str) -> ModuleType:
    sys.path.insert(0, str(ROOT / "scripts"))
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _snapshot(robot: bool = True) -> dict:
    items = [
        {
            "kind": "known_asset",
            "name": "table",
            "preset": "surgical_table",
            "relative_prim_path": "Table",
            "position_m": [0.0, 0.0, 0.237744],
            "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
            "scale": [0.7, 0.7, 0.52],
        },
        {
            "kind": "camera",
            "name": "room_cam",
            "alias": "room_cam",
            "relative_prim_path": "RoomCam",
            "position_m": [5, -3, 3],
            "rotation_xyzw": [0.5, 0.5, 0.5, 0.5],
            "scale": [1, 1, 1],
            "resolution": [640, 480],
            "clipping_range_m": [0.1, 5],
            "focal_length": 47,
            "focus_distance": 3,
            "horizontal_aperture": 22,
            "vertical_aperture": 16,
        },
    ]
    if robot:
        items.insert(
            1,
            {
                "kind": "known_asset",
                "name": "robot",
                "preset": "g1",
                "relative_prim_path": "Robot",
                "position_m": [-2.64008, 0.0, 0.792273],
                "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
                "scale": [1.0, 1.0, 1.0],
            },
        )
    return {"schema_version": 1, "workflow": "my_workflow", "environment_root": "/World/envs/env_0", "items": items}


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """A checkout holding the scaffold create_blank_environment.py writes for my_workflow."""
    blank = _load("create_blank_environment.py")
    scenes = tmp_path / "arena" / "i4h_arena" / "scenes"
    (scenes / "manifest").mkdir(parents=True)
    (scenes / "my_workflow.py").write_text(blank._scene_source("my_workflow"), encoding="utf-8")
    (scenes / "manifest" / "my_workflow.yaml").write_text(
        blank._scene_manifest("my_workflow", "Mine."), encoding="utf-8"
    )
    (tmp_path / "workflows" / "hospital-automation-robotics").mkdir(parents=True)
    (tmp_path / "workflows" / "hospital-automation-robotics" / "my_workflow.yaml").write_text(
        blank._workflow_declaration("my_workflow", "Mine."), encoding="utf-8"
    )
    module = _load("apply_authored_snapshot.py")
    monkeypatch.setattr(module.authoring_info, "WORKFLOWS_ROOT", tmp_path)
    monkeypatch.delenv("I4H_LOCAL_AGENT", raising=False)
    return tmp_path, module


def _items(path: Path) -> tuple:
    (node,) = (
        n for n in ast.parse(path.read_text()).body if isinstance(n, ast.AnnAssign) and n.target.id == "AUTHORED_ITEMS"
    )
    return ast.literal_eval(node.value)


def test_applies_the_snapshot_items_and_manifest_to_the_scaffold(checkout, capsys) -> None:
    root, module = checkout
    snapshot = root / "live_scene.json"
    snapshot.write_text(json.dumps(_snapshot()))
    scene = root / "arena/i4h_arena/scenes/my_workflow.py"
    manifest = root / "arena/i4h_arena/scenes/manifest/my_workflow.yaml"
    before = scene.read_text()

    assert module.main(["my_workflow", str(snapshot)]) == 0

    items = {item["name"]: item for item in _items(scene)}  # load_snapshot orders them by name
    robot, room, table = items["robot"], items["room_cam"], items["table"]
    assert (robot["preset"], robot["position_m"]) == ("g1", (-2.64008, 0.0, 0.792273))
    assert "prim_path" not in robot and "attached_cameras" not in robot
    assert (room["kind"], room["focal_length"], room["resolution"]) == ("camera", 47, (640, 480))
    assert table["scale"] == (0.7, 0.7, 0.52)
    # Everything but the tuple is the scaffold's own (ground, light, the scene class, the builder call).
    assert scene.read_text().replace(
        scene.read_text()[scene.read_text().index("AUTHORED_ITEMS") :].split("\n\n\n")[0], ""
    ) == before.replace(before[before.index("AUTHORED_ITEMS") :].split("\n\n\n")[0], "")
    spec = yaml.safe_load(manifest.read_text())
    assert (spec["embodiment"], spec["dof"], spec["robots"], spec["cameras"]) == (
        "g1",
        50,
        ["robot"],
        ["head", "room_cam"],
    )
    assert (spec["impl"], spec["max_steps"], spec["description"]) == (
        "i4h_arena.scenes.my_workflow:MyWorkflowScene",
        600,
        "Mine.",
    )
    assert manifest.read_text().startswith("# SPDX-FileCopyrightText")
    assert "apply_authored_snapshot applied: 3 authored items" in capsys.readouterr().out


def test_applying_the_same_snapshot_again_changes_nothing(checkout) -> None:
    root, module = checkout
    snapshot = root / "live_scene.json"
    snapshot.write_text(json.dumps(_snapshot()))
    assert module.main(["my_workflow", str(snapshot)]) == 0
    files = {p: p.read_text() for p in (root / "arena/i4h_arena/scenes").rglob("my_workflow.*")}
    assert module.main(["my_workflow", str(snapshot)]) == 0
    assert {p: p.read_text() for p in files} == files


def test_a_later_snapshot_replaces_the_earlier_bake(checkout) -> None:
    """A second bake (the robot removed) replaces the tuple and the robot's manifest keys; nothing is appended."""
    root, module = checkout
    snapshot = root / "live_scene.json"
    snapshot.write_text(json.dumps(_snapshot()))
    assert module.main(["my_workflow", str(snapshot)]) == 0
    snapshot.write_text(json.dumps(_snapshot(robot=False)))
    assert module.main(["my_workflow", str(snapshot)]) == 0
    assert sorted(item["name"] for item in _items(root / "arena/i4h_arena/scenes/my_workflow.py")) == [
        "room_cam",
        "table",
    ]
    spec = yaml.safe_load((root / "arena/i4h_arena/scenes/manifest/my_workflow.yaml").read_text())
    assert (spec["embodiment"], spec["dof"], spec["robots"]) == ("none", 0, [])


def test_dry_run_writes_nothing(checkout, capsys) -> None:
    root, module = checkout
    snapshot = root / "live_scene.json"
    snapshot.write_text(json.dumps(_snapshot()))
    files = {p: p.read_text() for p in (root / "arena/i4h_arena/scenes").rglob("my_workflow.*")}
    assert module.main(["my_workflow", str(snapshot), "--dry-run"]) == 0
    assert {p: p.read_text() for p in files} == files
    out = capsys.readouterr().out
    assert "+++ arena/i4h_arena/scenes/my_workflow.py" in out and "would apply" in out


def test_a_scene_without_the_scaffold_tuple_is_refused(checkout) -> None:
    root, module = checkout
    snapshot = root / "live_scene.json"
    snapshot.write_text(json.dumps(_snapshot()))
    scene = root / "arena/i4h_arena/scenes/my_workflow.py"
    scene.write_text(scene.read_text().replace("AUTHORED_ITEMS", "ITEMS"))
    with pytest.raises(SystemExit, match="bake_plan.robots"):
        module.main(["my_workflow", str(snapshot)])


def test_an_export_older_than_the_last_live_edit_is_refused(checkout, monkeypatch) -> None:
    """The same rule as authoring_info.py snapshot (NVBug 7083316)."""
    root, module = checkout
    snapshot = root / "live_scene.json"
    snapshot.write_text(json.dumps(_snapshot()))
    stamp = root / ".run" / "local-agent-bridge" / "live_edit.stamp"
    stamp.parent.mkdir(parents=True)
    stamp.touch()
    os.utime(snapshot, ns=(stamp.stat().st_mtime_ns - 1_000_000,) * 2)
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    scene = root / "arena/i4h_arena/scenes/my_workflow.py"
    before = scene.read_text()
    with pytest.raises(SystemExit):
        module.main(["my_workflow", str(snapshot)])
    assert scene.read_text() == before
