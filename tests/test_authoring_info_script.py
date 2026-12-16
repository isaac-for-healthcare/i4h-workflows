# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import importlib.util
import io
import json
import keyword
import os
import shutil
import subprocess
import sys
import tokenize
import tomllib
from pathlib import Path
from types import ModuleType

import pytest

BLANK = ["create_blank_environment.py"]


def _load_script(name: str) -> ModuleType:
    path = Path(__file__).parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _snapshot() -> dict[str, object]:
    return {
        "schema_version": 1,
        "workflow": "fast_room",
        "environment_root": "/World/CustomEnv",
        "items": [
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
                "kind": "known_asset",
                "name": "robot",
                "preset": "g1",
                "relative_prim_path": "Robot",
                "position_m": [-2.64008, 0.0, 0.792273],
                "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
                "scale": [1.0, 1.0, 1.0],
            },
        ],
    }


def test_snapshot_info_resolves_catalog_and_manifest_facts(tmp_path: Path, capsys) -> None:
    module = _load_script("authoring_info.py")
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps(_snapshot()), encoding="utf-8")

    assert module.main(["snapshot", "fast_room", str(snapshot)]) == 0

    payload = json.loads(capsys.readouterr().out)
    items = {item["name"]: item for item in payload["snapshot"]["items"]}
    assert payload["snapshot"]["environment_root"] == "/World/CustomEnv"
    assert items["robot"]["catalog"]["embodiment"]["registry_name"] == "g1_locomanip_wbc_joint"
    assert payload["manifest_capabilities"] == {
        "action_space": "joint_position",
        "cameras": ["head"],
        "control_hz": 50.0,
        "dof": 50,
        "embodiment": "g1",
        "gripper": False,
        "objects": ["table"],
        "robots": ["robot"],
    }


def test_snapshot_plans_each_robot_as_its_registered_embodiment(tmp_path: Path, capsys) -> None:
    # NVBug 7184853: the Local Agent baked a live G1 as a USD asset with embodiment="g1", which no scene can
    # build. The snapshot names the registered embodiment, its pose, the manifest names and the scenes to copy.
    module = _load_script("authoring_info.py")
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps(_snapshot()), encoding="utf-8")

    assert module.main(["snapshot", "fast_room", str(snapshot)]) == 0

    (robot,) = json.loads(capsys.readouterr().out)["bake_plan"]["robots"]
    assert robot["prim"] == "/World/CustomEnv/Robot"
    assert robot["embodiment_module"] == "i4h_arena.embodiments.g1"
    assert robot["embodiment_registry_name"] == "g1_locomanip_wbc_joint"
    assert robot["initial_pose"] == {"position_xyz": [-2.64008, 0.0, 0.792273], "rotation_xyzw": [0.0, 0.0, 0.0, 1.0]}
    assert robot["manifest"] == {"embodiment": "g1", "cameras": ["head"], "robots": ["robot"]}
    assert "arena/i4h_arena/scenes/g1_cart.py" in robot["pattern"]
    root = Path(__file__).parents[1]
    assert all((root / source).is_file() for source in robot["pattern"])
    assert "Do not add the robot's USD to the asset source" in robot["how"]


def test_snapshot_provides_complete_authored_content_for_scaffold(tmp_path: Path, capsys) -> None:
    module = _load_script("authoring_info.py")
    raw = _snapshot()
    raw["items"][1]["attached_cameras"] = [
        {"alias": "head", "prim_path": "/World/CustomEnv/Robot/Asset/head_link/RobotHeadCam"}
    ]
    raw["items"].append(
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
        }
    )
    snapshot = tmp_path / "live_scene.json"
    snapshot.write_text(json.dumps(raw), encoding="utf-8")

    assert module.main(["snapshot", "fast_room", str(snapshot)]) == 0

    plan = json.loads(capsys.readouterr().out)
    robot, room, table = ast.literal_eval(plan["authored_items_python"])
    assert robot["preset"] == "g1"
    assert robot["position_m"] == (-2.64008, 0, 0.792273)
    assert "attached_cameras" not in robot
    assert "prim_path" not in robot
    assert room["relative_prim_path"] == "RoomCam"
    assert room["focal_length"] == 47
    assert room["resolution"] == (640, 480)
    assert room["vertical_aperture"] == 16
    assert table["preset"] == "surgical_table"
    assert table["scale"] == (0.7, 0.7, 0.52)
    assert plan["manifest_capabilities"]["cameras"] == ["head", "room_cam"]


def test_a_snapshot_without_a_robot_plans_none(tmp_path: Path, capsys) -> None:
    module = _load_script("authoring_info.py")
    data = _snapshot()
    data["items"] = [item for item in data["items"] if item["name"] != "robot"]
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps(data), encoding="utf-8")

    assert module.main(["snapshot", "fast_room", str(snapshot)]) == 0
    assert json.loads(capsys.readouterr().out)["bake_plan"] == {"robots": []}


def test_local_agent_snapshot_refuses_an_export_older_than_the_last_live_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    # NVBug 7083316: after a refused export, the live_scene.json an earlier bake left must not pass as this one.
    module = _load_script("authoring_info.py")
    monkeypatch.setattr(module, "WORKFLOWS_ROOT", tmp_path)
    snapshot = tmp_path / "live_scene.json"
    snapshot.write_text(json.dumps(_snapshot()), encoding="utf-8")
    stamp = tmp_path / ".run" / "local-agent-bridge" / "live_edit.stamp"
    stamp.parent.mkdir(parents=True)
    stamp.touch()
    os.utime(snapshot, ns=(stamp.stat().st_mtime_ns - 1_000_000,) * 2)

    # Outside the Local Agent nothing stamps the live edits, so the file is taken as it is.
    monkeypatch.delenv("I4H_LOCAL_AGENT", raising=False)
    assert module.main(["snapshot", "fast_room", str(snapshot)]) == 0

    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    with pytest.raises(SystemExit, match="exported before the last live edit"):
        module.main(["snapshot", "fast_room", str(snapshot)])

    # The export after the edit.
    os.utime(snapshot, ns=(stamp.stat().st_mtime_ns + 1_000_000,) * 2)
    capsys.readouterr()
    assert module.main(["snapshot", "fast_room", str(snapshot)]) == 0
    assert json.loads(capsys.readouterr().out)["snapshot"]["workflow"] == "fast_room"


def test_snapshot_validation_rejects_noncanonical_robot_runtime_path(tmp_path: Path) -> None:
    module = _load_script("authoring_info.py")
    raw = _snapshot()
    raw["items"][1]["relative_prim_path"] = "PreviewRobot"
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps(raw), encoding="utf-8")

    try:
        module.main(["snapshot", "fast_room", str(snapshot)])
    except ValueError as exc:
        assert "must use runtime path 'Robot'" in str(exc)
    else:
        raise AssertionError("expected mismatched robot path to be rejected")


def test_asset_info_returns_catalog_facts_without_simulator(capsys) -> None:
    module = _load_script("authoring_info.py")

    assert module.main(["asset", "scissors"]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["name"] == "scissors"
    assert payload["physics"] == "rigid"
    assert payload["mass_kg"] == 0.15
    assert payload["canonical_size_m"] == [0.123452, 0.034816, 0.023982]


def test_blank_creator_contract_remains_valid_after_incremental_authoring() -> None:
    module = _load_script("create_blank_environment.py")

    source = module._contract_test("future_room")

    compile(source, "test_future_room_contract.py", "exec")
    assert 'if spec.embodiment == "none":' in source
    assert "assert spec.cameras == ()" not in source
    assert "assert spec.objects == ()" not in source


def test_blank_creator_writes_double_quoted_strings_as_ruff_formats_them() -> None:
    module = _load_script("create_blank_environment.py")
    sources = [
        module._asset_source("future_room"),
        module._scene_source("future_room"),
        module._contract_test("future_room"),
    ]

    strings = []
    for source in sources:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        strings += [token.string for token in tokens if token.type == tokenize.STRING]
    assert [string for string in strings if string.lstrip("bfruBFRU").startswith("'")] == []
    assert 'name = "future_room"' in sources[1]
    assert 'manifests / "future_room.yaml"' in sources[2]


@pytest.mark.parametrize(
    "scene_id",
    ["future_room", "robotic_instrument_reach", "robotic_instrument_reach_with_two_arms_and_an_endoscope_view"],
)
def test_blank_creator_writes_lines_that_ruff_format_leaves_alone(scene_id: str, tmp_path: Path) -> None:
    module = _load_script("create_blank_environment.py")
    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    line_length = tomllib.loads(pyproject.read_text(encoding="utf-8"))["tool"]["ruff"]["line-length"]
    sources = {
        f"{scene_id}_asset.py": module._asset_source(scene_id),
        f"{scene_id}_scene.py": module._scene_source(scene_id),
        f"test_{scene_id}_contract.py": module._contract_test(scene_id),
    }

    long_lines = [line for source in sources.values() for line in source.splitlines() if len(line) > line_length]
    assert long_lines == []
    ruff = shutil.which("ruff")
    if ruff is not None:
        for name, source in sources.items():
            (tmp_path / name).write_text(source, encoding="utf-8")
        result = subprocess.run(
            [ruff, "format", "--check", "--config", str(pyproject), str(tmp_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr


def test_blank_creator_rejects_an_existing_scene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_script("create_blank_environment.py")
    existing = tmp_path / "arena" / "i4h_arena" / "scenes" / "manifest" / "future_room.yaml"
    existing.parent.mkdir(parents=True)
    existing.write_text("impl: a:B\n", encoding="utf-8")

    monkeypatch.setattr(module, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(sys, "argv", [*BLANK, "future_room", "--specialty", "ultrasound-robotics", "--dry-run"])

    with pytest.raises(SystemExit, match="scene 'future_room' already exists"):
        module.main()

    assert not (tmp_path / "arena/i4h_arena/scenes/future_room.py").exists()


def test_blank_creator_rejects_a_workflow_id_of_any_specialty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_script("create_blank_environment.py")
    (tmp_path / "arena" / "i4h_arena" / "scenes" / "manifest").mkdir(parents=True)
    existing = tmp_path / "workflows" / "ultrasound-robotics" / "future_room.yaml"
    existing.parent.mkdir(parents=True)
    existing.write_text("scene: panda_phantom\n", encoding="utf-8")

    monkeypatch.setattr(module, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(sys, "argv", [*BLANK, "future_room", "--specialty", "hospital-automation-robotics"])

    with pytest.raises(SystemExit, match="workflow 'future_room' already exists: workflows/ultrasound-robotics"):
        module.main()

    assert not (tmp_path / "workflows" / "hospital-automation-robotics").exists()


@pytest.mark.parametrize("scene_id", [name for name in keyword.kwlist if name.islower()])
def test_blank_creator_refuses_a_python_keyword_before_writing(
    scene_id: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    module = _load_script("create_blank_environment.py")
    (tmp_path / "arena" / "i4h_arena" / "scenes" / "manifest").mkdir(parents=True)
    monkeypatch.setattr(module, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(sys, "argv", [*BLANK, scene_id, "--specialty", "laparoscopic-robotics"])

    with pytest.raises(SystemExit) as raised:
        module.main()

    assert raised.value.code == 2
    assert "keyword" in capsys.readouterr().err
    assert [path for path in tmp_path.rglob("*") if path.is_file()] == []


@pytest.mark.parametrize("scene_id", ["match", "case", "type"])
def test_blank_creator_accepts_soft_keywords(scene_id: str) -> None:
    module = _load_script("create_blank_environment.py")

    assert module._identifier(scene_id) == scene_id


def test_blank_creator_checks_validation_environments_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script("create_blank_environment.py")
    (tmp_path / "arena" / "i4h_arena" / "scenes" / "manifest").mkdir(parents=True)
    monkeypatch.setattr(module, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(
        sys, "argv", [*BLANK, "future_room", "--specialty", "hospital-automation-robotics", "--validate"]
    )

    with pytest.raises(
        SystemExit, match=r"cannot validate without .*/common/\.venv/bin/python; run \./setup\.sh first"
    ):
        module.main()

    assert [path for path in tmp_path.rglob("*") if path.is_file()] == []


def test_blank_creator_validates_after_writing_when_environments_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script("create_blank_environment.py")
    (tmp_path / "arena" / "i4h_arena" / "scenes" / "manifest").mkdir(parents=True)
    pythons = [tmp_path / project / ".venv" / "bin" / "python" for project in ("common", "arena")]
    for python in pythons:
        python.parent.mkdir(parents=True)
        python.touch()
    commands = []
    monkeypatch.setattr(module.subprocess, "run", lambda command, **kwargs: commands.append(command))
    monkeypatch.setattr(module, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(
        sys, "argv", [*BLANK, "future_room", "--specialty", "hospital-automation-robotics", "--validate"]
    )

    assert module.main() == 0

    created = {path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file()}
    assert created - {python.relative_to(tmp_path).as_posix() for python in pythons} == {
        "arena/i4h_arena/assets/future_room.py",
        "arena/i4h_arena/scenes/future_room.py",
        "arena/i4h_arena/scenes/manifest/future_room.yaml",
        "workflows/hospital-automation-robotics/future_room.yaml",
        "tests/test_future_room_contract.py",
    }
    assert [command[0] for command in commands] == [str(pythons[0]), str(pythons[1]), str(pythons[0])]


def test_blank_creator_needs_a_specialty(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    module = _load_script("create_blank_environment.py")
    monkeypatch.setattr(sys, "argv", [*BLANK, "future_room", "--dry-run"])

    with pytest.raises(SystemExit) as raised:
        module.main()

    assert raised.value.code == 2
    assert "--specialty" in capsys.readouterr().err


def test_blank_creator_declares_the_workflow_so_run_sh_lists_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    module = _load_script("create_blank_environment.py")
    path = Path(__file__).parents[1] / "scripts" / "run_workflow.py"
    spec = importlib.util.spec_from_file_location("i4h_run_workflow_listing", path)
    run_workflow = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, run_workflow)  # its dataclasses resolve through it
    spec.loader.exec_module(run_workflow)
    (tmp_path / "arena" / "i4h_arena" / "scenes" / "manifest").mkdir(parents=True)
    monkeypatch.setattr(module, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(
        sys, "argv", [*BLANK, "future_room", "--specialty", "hospital-automation-robotics", "--dry-run"]
    )

    assert module.main() == 0
    listed = capsys.readouterr().out
    assert "arena/i4h_arena/scenes/manifest/future_room.yaml" in listed
    assert "workflows/hospital-automation-robotics/future_room.yaml" in listed
    assert "tests/test_future_room_contract.py" in listed
    assert not (tmp_path / "workflows").exists()

    monkeypatch.setattr(sys, "argv", [*BLANK, "future_room", "--specialty", "hospital-automation-robotics"])
    assert module.main() == 0

    workflow = run_workflow.load_workflows(tmp_path / "workflows")["future_room"]
    assert workflow.scene == "future_room"
    assert workflow.specialty == "hospital-automation-robotics"
    assert workflow.mode_names() == ["idle", "live", "replay"]


def _config_asset_methods(source: str) -> set[str]:
    classes = [node for node in ast.parse(source).body if isinstance(node, ast.ClassDef)]
    config_asset = next(node for node in classes if node.name == "ConfigAsset")
    return {node.name for node in config_asset.body if isinstance(node, ast.FunctionDef)}


def test_blank_creator_config_asset_keeps_the_arena_asset_contract() -> None:
    module = _load_script("create_blank_environment.py")
    shipped = Path(__file__).parents[1] / "arena" / "i4h_arena" / "assets" / "config_asset.py"

    generated = _config_asset_methods(module._asset_source("future_room"))

    # Arena's Scene.get_events_cfg calls get_event_cfgs() on every asset while it builds the env.
    assert "get_event_cfgs" in generated
    assert generated == _config_asset_methods(shipped.read_text(encoding="utf-8"))


@pytest.mark.parametrize("operation", ["success", "invalid_snapshot", "asset_lookup"])
def test_only_successful_snapshots_write_the_adapter_receipt(tmp_path, monkeypatch, capsys, operation):
    module = _load_script("authoring_info.py")
    receipt = tmp_path / "snapshot-receipt"
    monkeypatch.setenv("I4H_BAKE_SNAPSHOT_RECEIPT", str(receipt))
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps(_snapshot() if operation != "invalid_snapshot" else {}))
    if operation == "invalid_snapshot":
        with pytest.raises(ValueError):
            module.main(["snapshot", "fast_room", str(snapshot)])
    elif operation == "asset_lookup":
        assert module.main(["asset", "scissors"]) == 0
    else:
        assert module.main(["snapshot", "fast_room", str(snapshot)]) == 0
        json.loads(capsys.readouterr().out)  # stdout stays valid JSON
    assert receipt.exists() == (operation == "success")
    if receipt.exists():
        assert receipt.read_text() == "fast_room\n"


def test_snapshot_keeps_joint_positions_in_baked_source(tmp_path, capsys):
    module = _load_script("authoring_info.py")
    raw = _snapshot()
    raw["items"][1]["joint_positions"] = {"left_knee_joint": 0.25, "right_knee_joint": 0.35}
    path = tmp_path / "live_scene.json"
    path.write_text(json.dumps(raw))
    assert module.main(["snapshot", "fast_room", str(path)]) == 0
    source = ast.literal_eval(json.loads(capsys.readouterr().out)["authored_items_python"])
    robot = next(item for item in source if item["name"] == "robot")
    assert robot["joint_positions"] == raw["items"][1]["joint_positions"]


@pytest.mark.parametrize(
    "joints", [{}, [], {"": 0.1}, {"joint": float("nan")}, {"joint": float("inf")}, {"joint": True}, {"joint": "0.5"}]
)
def test_snapshot_rejects_invalid_joint_positions(tmp_path, joints):
    module = _load_script("authoring_info.py")
    raw = _snapshot()
    raw["items"][1]["joint_positions"] = joints
    path = tmp_path / "live_scene.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        module.main(["snapshot", "fast_room", str(path)])
