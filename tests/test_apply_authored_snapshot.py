# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""scripts/apply_authored_snapshot.py: the documented scaffold bake (local-agent/agent-guidance.md:69-70), by a script.

NVBug 7184853: on DGX Station the Local Agent wrote the G1 bake by hand; the robot was missing after the reopen and the
hand-written source called Pose(position_m=...), which the runtime does not accept.
"""

from __future__ import annotations

import ast
import hashlib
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
    assert spec["control_hz"] == 60.0  # back to the scaffold's rate, not the removed G1's 50 Hz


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


def _scaffold_with(root: Path, old: str, new: str, manifest: bool = False) -> None:
    path = root / (
        "arena/i4h_arena/scenes/manifest/my_workflow.yaml" if manifest else "arena/i4h_arena/scenes/my_workflow.py"
    )
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


@pytest.mark.parametrize(
    "old,new,manifest,match",
    [
        (
            "AUTHORED_ITEMS: tuple[dict[str, Any], ...] = ()",
            "AUTHORED_ITEMS: tuple[dict[str, Any], ...] = custom()",
            False,
            "not a literal tuple",
        ),
        (
            "build_authored_content(\n            AUTHORED_ITEMS,",
            "build_authored_content(\n            (),",
            False,
            "does not build from AUTHORED_ITEMS",
        ),
        ("cameras: []", "cameras: []  # the room camera is added later", True, "has a comment"),
        ("cameras: []", "cameras:\n  - room", True, "spans lines"),
        ("max_steps: 600", "max_steps: 600\nmax_steps: 900", True, "repeats"),
        ("cameras: []", '"cameras": []', True, "has a comment, quotes or spans lines"),
        ("AUTHORED_ITEMS: tuple[dict[str, Any], ...] = ()", "OTHER = AUTHORED_ITEMS = ()", False, "assignments"),
    ],
)
def test_what_cannot_be_changed_safely_is_refused_and_nothing_written(checkout, old, new, manifest, match) -> None:
    root, module = checkout
    snapshot = root / "live_scene.json"
    snapshot.write_text(json.dumps(_snapshot()))
    _scaffold_with(root, old, new, manifest)
    files = {p: p.read_bytes() for p in (root / "arena/i4h_arena/scenes").rglob("my_workflow.*")}
    with pytest.raises(SystemExit, match=match):
        module.main(["my_workflow", str(snapshot)])
    assert {p: p.read_bytes() for p in files} == files


def test_crlf_files_are_refused(checkout) -> None:
    root, module = checkout
    snapshot = root / "live_scene.json"
    snapshot.write_text(json.dumps(_snapshot()))
    manifest = root / "arena/i4h_arena/scenes/manifest/my_workflow.yaml"
    manifest.write_bytes(manifest.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(SystemExit, match="CRLF"):
        module.main(["my_workflow", str(snapshot)])


def test_comments_and_other_lines_survive_byte_for_byte(checkout) -> None:
    root, module = checkout
    snapshot = root / "live_scene.json"
    snapshot.write_text(json.dumps(_snapshot()))
    _scaffold_with(root, "max_steps: 600", "# reach budget\nmax_steps: 900  # set by the task", True)
    module.main(["my_workflow", str(snapshot)])
    text = (root / "arena/i4h_arena/scenes/manifest/my_workflow.yaml").read_text()
    assert "# reach budget\nmax_steps: 900  # set by the task\n" in text


def test_a_failed_second_write_leaves_both_files_as_they_were(checkout, monkeypatch) -> None:
    root, module = checkout
    snapshot = root / "live_scene.json"
    snapshot.write_text(json.dumps(_snapshot()))
    files = {p: p.read_bytes() for p in (root / "arena/i4h_arena/scenes").rglob("my_workflow.*")}
    real = os.replace
    calls = []

    def fail_second(src, dst):
        calls.append(dst)
        if len(calls) == 2:
            raise OSError("disk full")
        real(src, dst)

    monkeypatch.setattr(module.os, "replace", fail_second)
    with pytest.raises(OSError):
        module.main(["my_workflow", str(snapshot)])
    assert {p: p.read_bytes() for p in files} == files
    assert not list((root / "arena/i4h_arena/scenes").rglob(".*.apply.*"))


def _exported(root, snapshot, data) -> None:
    """The snapshot and the receipt `live_scene_edit.py export-scene` leaves under the Local Agent."""
    snapshot.write_text(json.dumps(data))
    receipt = root / ".run" / "local-agent-bridge" / "my_workflow.export"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    receipt.write_text(json.dumps({"snapshot": str(snapshot.resolve()), "sha256": digest}))


def test_under_the_local_agent_only_the_authorized_snapshot_is_applied_once(checkout, monkeypatch) -> None:
    """authoring_info.py snapshot (which the shell guard lets run only after a bake request) leaves a one-use grant."""
    root, module = checkout
    snapshot = root / "live_scene.json"
    _exported(root, snapshot, _snapshot())
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    monkeypatch.delenv("I4H_BAKE_SNAPSHOT_RECEIPT", raising=False)
    scene = root / "arena/i4h_arena/scenes/my_workflow.py"
    before = scene.read_text()

    with pytest.raises(SystemExit, match="no bake grant for this snapshot"):
        module.main(["my_workflow", str(snapshot)])
    assert scene.read_text() == before
    assert module.main(["my_workflow", str(snapshot), "--dry-run"]) == 0  # a dry run needs no grant

    # A snapshot without the user's recorded bake request leaves no grant.
    assert module.authoring_info.main(["snapshot", "my_workflow", str(snapshot)]) == 0
    assert not module.authoring_info.apply_grant("my_workflow").exists()
    with pytest.raises(SystemExit, match="no bake grant"):
        module.main(["my_workflow", str(snapshot)])

    # bridge.sh bake records the request; the snapshot taken under it grants one apply.
    request = root / ".run" / "local-agent-bridge" / "my_workflow.bake"
    request.parent.mkdir(parents=True, exist_ok=True)
    request.write_text("bake it\n")
    assert module.authoring_info.main(["snapshot", "my_workflow", str(snapshot)]) == 0
    assert module.authoring_info.apply_grant("my_workflow").is_file()
    assert module.main(["my_workflow", str(snapshot)]) == 0
    assert not module.authoring_info.apply_grant("my_workflow").exists()
    with pytest.raises(SystemExit, match="no bake grant"):
        module.main(["my_workflow", str(snapshot)])  # one grant, one apply


def test_a_grant_does_not_cover_a_changed_snapshot(checkout, monkeypatch) -> None:
    root, module = checkout
    snapshot = root / "live_scene.json"
    _exported(root, snapshot, _snapshot())
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    request = root / ".run" / "local-agent-bridge" / "my_workflow.bake"
    request.parent.mkdir(parents=True, exist_ok=True)
    request.write_text("bake it\n")
    assert module.authoring_info.main(["snapshot", "my_workflow", str(snapshot)]) == 0
    snapshot.write_text(json.dumps(_snapshot(robot=False)))
    with pytest.raises(SystemExit, match="no bake grant"):
        module.main(["my_workflow", str(snapshot)])


def test_a_rate_set_on_a_scene_without_a_robot_is_kept(checkout) -> None:
    root, module = checkout
    snapshot = root / "live_scene.json"
    snapshot.write_text(json.dumps(_snapshot(robot=False)))
    _scaffold_with(root, "control_hz: 60.0", "control_hz: 30.0", True)
    assert module.main(["my_workflow", str(snapshot)]) == 0
    assert yaml.safe_load((root / "arena/i4h_arena/scenes/manifest/my_workflow.yaml").read_text())["control_hz"] == 30.0


def test_one_bake_request_is_applied_once_even_within_one_shell_command(checkout, monkeypatch) -> None:
    """tmux-shell.sh retires the request only after the whole command; a second snapshot in it must grant nothing."""
    root, module = checkout
    snapshot = root / "live_scene.json"
    _exported(root, snapshot, _snapshot())
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    request = root / ".run" / "local-agent-bridge" / "my_workflow.bake"
    request.parent.mkdir(parents=True, exist_ok=True)
    request.write_text("bake it\n")
    assert module.authoring_info.main(["snapshot", "my_workflow", str(snapshot)]) == 0
    assert module.main(["my_workflow", str(snapshot)]) == 0
    _exported(root, snapshot, _snapshot(robot=False))  # an edit and a second export under the same request
    assert module.authoring_info.main(["snapshot", "my_workflow", str(snapshot)]) == 0
    assert not module.authoring_info.apply_grant("my_workflow").exists()
    with pytest.raises(SystemExit, match="no bake grant"):
        module.main(["my_workflow", str(snapshot)])
    request.write_text("bake it again\n")  # the user asks again
    assert module.authoring_info.main(["snapshot", "my_workflow", str(snapshot)]) == 0
    assert module.main(["my_workflow", str(snapshot)]) == 0


def test_the_same_words_asked_again_after_an_applied_bake_are_a_new_request(checkout, monkeypatch) -> None:
    """bridge.sh bake rewrites the record each time: the same wording asked again grants a new apply."""
    root, module = checkout
    snapshot = root / "live_scene.json"
    _exported(root, snapshot, _snapshot())
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    request = root / ".run" / "local-agent-bridge" / "my_workflow.bake"
    request.parent.mkdir(parents=True, exist_ok=True)
    request.write_text("Save it.\n")
    assert module.authoring_info.main(["snapshot", "my_workflow", str(snapshot)]) == 0
    assert module.main(["my_workflow", str(snapshot)]) == 0
    _exported(root, snapshot, _snapshot(robot=False))  # a later live edit
    request.write_text("Save it.\n")  # bridge.sh bake records the same words again
    first = request.stat().st_mtime_ns
    os.utime(request, ns=(first + 1_000_000_000, first + 1_000_000_000))
    assert module.authoring_info.main(["snapshot", "my_workflow", str(snapshot)]) == 0
    assert module.authoring_info.apply_grant("my_workflow").is_file()
    assert module.main(["my_workflow", str(snapshot)]) == 0


def test_a_snapshot_export_scene_did_not_write_gets_no_grant(checkout, monkeypatch, capsys) -> None:
    """NVBug 7184853: a hand-written snapshot passed the schema and could empty the scene."""
    root, module = checkout
    snapshot = root / "live_scene.json"
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    request = root / ".run" / "local-agent-bridge" / "my_workflow.bake"
    request.parent.mkdir(parents=True, exist_ok=True)
    request.write_text("bake it\n")
    snapshot.write_text(json.dumps(_snapshot()))
    argv = ["snapshot", "my_workflow", str(snapshot)]
    with pytest.raises(SystemExit, match="is not the file the last .* wrote"):
        module.authoring_info.main(argv)
    _exported(root, snapshot, _snapshot())
    snapshot.write_text(json.dumps({**_snapshot(), "items": []}))  # changed after the export
    with pytest.raises(SystemExit, match="never write or edit a snapshot"):
        module.authoring_info.main(argv)
    assert not module.authoring_info.apply_grant("my_workflow").exists()


def test_a_run_directory_in_place_of_the_snapshot_is_refused_by_name(checkout, capsys) -> None:
    # WF-AI-078: the agent passed "$I4H_RUN_DIR" and got an IsADirectoryError traceback.
    root, module = checkout
    run_dir = root / "runs" / "my_workflow" / "20261221_031838"
    run_dir.mkdir(parents=True)
    (run_dir / "live_scene.json").write_text(json.dumps(_snapshot()))
    with pytest.raises(SystemExit) as refused:
        module.main(["my_workflow", str(run_dir)])
    assert refused.value.code == 2
    assert f"pass the live_scene.json that export-scene wrote in it ({run_dir / 'live_scene.json'})" in (
        capsys.readouterr().err
    )
