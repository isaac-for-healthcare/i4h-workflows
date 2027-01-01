# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

NO_LIVE_SESSION = tempfile.TemporaryDirectory(prefix="i4h-no-live-session-")


def _load_script() -> ModuleType:
    """The helper, blind to a live session of this checkout: the scene-edit skill runs these tests while one is open
    (WF-AI-023: 7 failures in a suite that passes without a session). A test that sets WORKFLOWS_ROOT has its own."""
    path = Path(__file__).parents[1] / "scripts" / "live_scene_edit.py"
    spec = importlib.util.spec_from_file_location("live_scene_edit", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checkout, state = module.WORKFLOWS_ROOT, module._bridge_state
    module._bridge_state = lambda: Path(NO_LIVE_SESSION.name) if checkout == module.WORKFLOWS_ROOT else state()
    return module


REMOTE_CLIENT = Path("skills/isaac-sim-remote/scripts/isaacsim_send.py")


def _remote_clients(root: Path, *checkouts: str) -> dict[str, Path]:
    clients = {checkout: root / "third_party" / checkout / REMOTE_CLIENT for checkout in checkouts}
    for client in clients.values():
        client.parent.mkdir(parents=True)
        client.touch()
    return clients


def test_remote_client_is_the_checkout_setup_sh_pins_beside_a_stale_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script()
    # A checkout set up at v0.9.0 and again after the repin keeps both Isaac Sim checkouts.
    clients = _remote_clients(tmp_path, "IsaacSim-045ca8b", "IsaacSim-74a9356")
    (tmp_path / "third_party" / "setup.sh").write_text('ISAACSIM_SKILLS_DIR="IsaacSim-74a9356"\n', encoding="utf-8")
    monkeypatch.setattr(module, "WORKFLOWS_ROOT", tmp_path)

    assert module._remote_client() == clients["IsaacSim-74a9356"]


def test_remote_client_reads_the_pin_from_third_party_setup_sh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_script()
    setup = (Path(__file__).parents[1] / "third_party" / "setup.sh").read_text(encoding="utf-8")
    pinned = re.search(r'^ISAACSIM_SKILLS_DIR="(IsaacSim-[0-9a-f]+)"$', setup, re.MULTILINE)
    assert pinned, "live_scene_edit.py and bridge.sh read the literal ISAACSIM_SKILLS_DIR line of setup.sh"
    clients = _remote_clients(tmp_path, "IsaacSim-045ca8b", pinned.group(1))
    (tmp_path / "third_party" / "setup.sh").write_text(setup, encoding="utf-8")
    monkeypatch.setattr(module, "WORKFLOWS_ROOT", tmp_path)

    assert module._remote_client() == clients[pinned.group(1)]


def test_remote_client_without_the_pinned_checkout_keeps_the_single_match_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script()
    clients = _remote_clients(tmp_path, "IsaacSim-fixture")
    monkeypatch.setattr(module, "WORKFLOWS_ROOT", tmp_path)

    assert module._remote_client() == clients["IsaacSim-fixture"]

    _remote_clients(tmp_path, "IsaacSim-045ca8b")
    (tmp_path / "third_party" / "setup.sh").write_text('ISAACSIM_SKILLS_DIR="IsaacSim-74a9356"\n', encoding="utf-8")

    with pytest.raises(RuntimeError, match=r"expected one pinned Isaac Sim remote client; .*\(found 2\)"):
        module._remote_client()


def test_add_usd_uses_transform_wrapper_and_visible_update() -> None:
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "add-usd",
            "--prim-path",
            "/World/envs/env_0/Table",
            "--usd-path",
            "https://example.test/table.usd",
            "--position",
            "1,2,3",
            "--scale",
            "0.5,0.5,0.5",
        ]
    )

    code = args.code_builder(args)

    assert 'wrapper = stage.DefinePrim(path, "Xform")' in code
    assert 'asset = stage.DefinePrim(path + "/Asset", "Xform")' in code
    assert "asset.GetReferences().AddReference" in code
    assert "set_selected_prim_paths" in code
    assert "app_utils.update_app" in code
    assert "bounds_min=" in code


def test_one_invocation_parses_one_operation() -> None:
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "set-transform",
            "--prim-path",
            "/World/envs/env_0/Robot",
            "--position=-4.64,0,0.8",
        ]
    )

    assert args.command == "set-transform"
    assert args.position == (-4.64, 0.0, 0.8)
    assert args.rotation is None
    assert args.scale is None


def test_red_cube_and_relative_scale_are_separate_operations() -> None:
    module = _load_script()
    cube_args = module.build_parser().parse_args(
        [
            "add-cube",
            "--prim-path",
            "/World/envs/env_0/RedCube",
            "--position",
            "0,0,0.3",
            "--size",
            "0.1",
        ]
    )
    scale_args = module.build_parser().parse_args(
        [
            "scale-by",
            "--prim-path",
            "/World/envs/env_0/RedCube",
            "--factor",
            "2",
        ]
    )

    cube_code = cube_args.code_builder(cube_args)
    scale_code = scale_args.code_builder(scale_args)

    assert "UsdGeom.Cube.Define" in cube_code
    assert '"diffuseColor"' in cube_code
    assert "UsdPhysics.CollisionAPI.Apply" in cube_code
    assert "current * 2.0" in scale_code
    assert cube_args.command == "add-cube"
    assert scale_args.command == "scale-by"


def test_vector_options_take_negative_values_as_documented(tmp_path, monkeypatch) -> None:
    """`--position -0.5,0,0.2` is a position, not another option: the agent typed it and argparse refused it."""
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    argv = [
        "add-cube",
        "--prim-path",
        "/World/envs/env_0/GreenBox",
        "--size-xyz",
        "0.2,0.2,0.2",
        "--position",
        "-0.5,0.0,0.2",
        "--color",
        "0.0,1.0,0.0",
    ]
    assert module.main(argv) == 0
    assert len(sent) == 1 and "-0.5" in sent[0]
    args = module.build_parser().parse_args(
        module._join_negative_values(
            [
                "set-transform",
                "--prim-path",
                "/World/envs/env_0/G1",
                "--position",
                "-1.5, -1.5, 0",
                "--rotation",
                "-90,0,0",
            ]
        )
    )
    assert args.position == (-1.5, -1.5, 0.0) and args.rotation == (-90.0, 0.0, 0.0)
    assert module._join_negative_values(["inspect", "--prim-path", "-not-a-number"]) == [
        "inspect",
        "--prim-path",
        "-not-a-number",
    ]
    view = module.build_parser().parse_args(
        module._join_negative_values(["set-view", "--eye", "-2.5e0,-1,1.5", "--target", "-0.1,0,0.4"])
    )
    assert view.eye == (-2.5, -1.0, 1.5) and view.target == (-0.1, 0.0, 0.4)
    camera = module.build_parser().parse_args(
        module._join_negative_values(
            ["camera-from-view", "--prim-path", "/World/envs/env_0/Cam", "--clipping-range", "0.01,100"]
        )
    )
    assert camera.clipping_range == (0.01, 100.0)
    for argv in (
        ["set-transform", "--prim-path", "/World/envs/env_0/G1", "--position", "-1,2"],  # two values
        ["set-transform", "--prim-path", "/World/envs/env_0/G1", "--position", "--rotation", "0,0,90"],  # missing
    ):
        with pytest.raises(SystemExit):
            module.build_parser().parse_args(module._join_negative_values(argv))


def test_rigid_cube_applies_live_rigid_body_and_mass() -> None:
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "add-cube",
            "--prim-path",
            "/World/envs/env_0/Block",
            "--physics",
            "rigid",
            "--mass",
            "0.25",
        ]
    )

    code = args.code_builder(args)

    assert "UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())" in code
    assert "mass_api.CreateMassAttr(0.25)" in code
    assert '\\"physics\\":\\"rigid\\"' in code


def test_cube_supports_rectangular_dimensions() -> None:
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "add-cube",
            "--prim-path",
            "/World/envs/env_0/TrainingPad",
            "--size-xyz",
            "0.45,0.35,0.04",
        ]
    )

    code = args.code_builder(args)

    assert "xform.SetScale(Gf.Vec3f(*[0.45,0.35,0.04]))" in code


def test_known_asset_uses_catalog_scale_and_bounds_guard() -> None:
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "add-known-asset",
            "--asset",
            "surgical_table",
            "--prim-path",
            "/World/envs/env_0/Table",
        ]
    )

    code = args.code_builder(args)

    assert "Props/Table/table.usd" in code
    assert "xform.SetScale(Gf.Vec3f(*[0.7,0.7,0.52]))" in code
    assert "size_ratio=" in code
    assert "more than 20%" in code
    assert 'SetCustomDataByKey("i4h_authoring"' in code
    assert '\\"kind\\":\\"known_asset\\"' in code
    assert '\\"preset\\":\\"surgical_table\\"' in code


def test_known_asset_bounds_guard_accounts_for_authored_rotation() -> None:
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "add-known-asset",
            "--asset",
            "g1",
            "--prim-path",
            "/World/envs/env_0/Robot",
            "--rotation",
            "0,0,90",
        ]
    )

    code = args.code_builder(args)
    expected = module._expected_rotated_size(
        (0.495829, 0.371414, 1.322845),
        catalog_rotation=(0.0, 0.0, 0.0),
        authored_rotation=(0.0, 0.0, 90.0),
    )

    assert expected == pytest.approx((0.371414, 0.495829, 1.322845))
    assert f"expected = {module._literal(expected)}" in code


def test_known_rigid_asset_applies_catalog_mass_live() -> None:
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "add-known-asset",
            "--asset",
            "scissors",
            "--prim-path",
            "/World/envs/env_0/Scissors",
        ]
    )

    code = args.code_builder(args)

    assert "UsdPhysics.RigidBodyAPI.Apply(wrapper)" in code
    assert "mass_api.CreateMassAttr(0.15)" in code


def test_names_are_derived_generically_without_asset_or_camera_special_cases() -> None:
    module = _load_script()
    scissors = module.build_parser().parse_args(
        [
            "add-known-asset",
            "--asset",
            "scissors",
            "--prim-path",
            "/World/envs/env_0/SurgicalScissors",
        ]
    )
    camera = module.build_parser().parse_args(
        [
            "camera-from-view",
            "--prim-path",
            "/World/envs/env_0/RoomCamera",
        ]
    )

    assert module._logical_name(scissors) == "surgical_scissors"
    assert module._logical_name(camera) == "room_camera"


def test_g1_known_asset_adds_its_standard_head_camera() -> None:
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "add-known-asset",
            "--asset",
            "g1",
            "--prim-path",
            "/World/envs/env_0/Robot",
        ]
    )

    code = args.code_builder(args)

    assert "camera_parent_path = path + \"/\" + 'Asset/head_link'" in code
    assert "camera_path = camera_parent_path + \"/\" + 'RobotHeadCam'" in code
    assert "camera.GetFocalLengthAttr().Set(15.0)" in code
    assert "attached_camera=head:" in code


def test_registered_robot_rejects_a_noncanonical_runtime_path() -> None:
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "add-known-asset",
            "--asset",
            "g1",
            "--prim-path",
            "/World/envs/env_0/G1",
        ]
    )

    with pytest.raises(ValueError, match="must use runtime path.*Robot"):
        args.code_builder(args)


def test_capture_camera_uses_synchronous_viewport_file_capture() -> None:
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "capture-camera",
            "--prim-path",
            "/World/envs/env_0/RoomCamera",
            "--output-path",
            "/tmp/room.png",
        ]
    )

    code = args.code_builder(args)

    assert "FileCapture" in code
    assert "viewport.schedule_capture" in code
    assert "capture_viewport_screenshot_async" not in code
    assert "camera capture did not create a complete picture" in code


def test_camera_from_view_copies_optics_unless_explicitly_overridden() -> None:
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "camera-from-view",
            "--prim-path",
            "/World/envs/env_0/RoomCamera",
        ]
    )

    code = args.code_builder(args)

    compile(code, "camera_from_view_remote.py", "exec")
    assert "source_camera.GetFocalLengthAttr().Get()" in code
    assert "source_camera.GetClippingRangeAttr().Get()" in code
    assert "focal_length = None" in code
    assert "Gf.Vec2f(0.1, 100000.0)" not in code


def test_export_scene_serializes_tagged_live_edits() -> None:
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "export-scene",
            "--workflow",
            "my_workflow",
            "--output-path",
            "/tmp/my_workflow.json",
            "--baseline",
            "/tmp/previous_live_scene.json",
        ]
    )

    code = args.code_builder(args)

    compile(code, "export_scene_remote.py", "exec")
    assert 'GetCustomDataByKey("i4h_authoring")' in code
    assert "GetLocalTransformation" in code
    assert '"schema_version": 1' in code
    assert "\"workflow\": 'my_workflow'" in code
    assert "seed_by_path" in code
    assert "/tmp/previous_live_scene.json" in code
    assert 'baseline["environment_root"]' in code
    assert 'payload["world"] = baseline["world"]' in code
    assert "os.replace(temporary, output_path)" in code


def test_first_export_requires_explicit_environment_root(tmp_path: Path) -> None:
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "export-scene",
            "--workflow",
            "no_baseline",
            "--output-path",
            str(tmp_path / "scene.json"),
        ]
    )

    try:
        args.code_builder(args)
    except ValueError as exc:
        assert "requires --root-path" in str(exc)
    else:
        raise AssertionError("expected root-free first export to be rejected")


def test_agents_md_export_scene_command_runs_without_an_authoring_baseline(tmp_path: Path) -> None:
    module = _load_script()
    guide = (Path(__file__).parents[1] / "AGENTS.md").read_text(encoding="utf-8")
    commands = [span for span in guide.split("`")[1::2] if "live_scene_edit.py export-scene" in span]
    assert commands

    for command in commands:
        argv = command.replace("<scene>", "my_workflow").replace("<run-dir>", str(tmp_path)).split()
        args = module.build_parser().parse_args(argv[argv.index("export-scene") :])

        # No shipped workflow has an authoring baseline, so the command must name the environment root.
        compile(args.code_builder(args), "export_scene_remote.py", "exec")


# NVBug 7184853: the Local Agent captured cameras but never ran vlcheck.py, then reported the scene as
# "visually verified", and never compared the reopened, baked scene with the live one.

VLCHECK_STUB = """import sys
args = sys.argv[1:]
images = [args[i + 1] for i, arg in enumerate(args) if arg == "--image"]
prompt = args[args.index("--prompt") + 1]
if "unavailable" in prompt:
    print("VLCHECK ERROR (http://vlm) after 3 attempt(s): connection refused", file=sys.stderr)
    raise SystemExit(1)
if "refuse" in prompt:
    print("I'm sorry, but after reviewing the available options, I couldn't find a suitable match for your request.")
    raise SystemExit(0)
answer = ("MATCH: " if len(images) > 1 else "YES, ") + "blue cube on the table in " + " + ".join(images)
print(answer)
"""


def test_a_reply_that_answers_nothing_is_unverified_not_a_verdict(tmp_path, monkeypatch, capsys) -> None:
    """WF-AI-023 at afcd077e: vlcheck stored "I'm sorry ... couldn't find a suitable match" as the verdict."""
    module = _load_script()
    _fake_checkout(tmp_path, module, monkeypatch)
    image = tmp_path / "run" / "room.png"
    image.parent.mkdir()
    image.write_bytes(b"png")
    monkeypatch.setattr(module, "_send", lambda code, timeout: None)
    assert module.main(["capture-viewport", "--output-path", str(image), "--check", "Please refuse: table?"]) == 0
    record = json.loads((tmp_path / "run" / "room.png.vlcheck.json").read_text())
    assert record["status"] == "unverified" and "couldn't find a suitable match" in record["verdict"]
    assert "visual validation unverified" in capsys.readouterr().out
    assert (
        module._answer_status({"status": "verdict", "verdict": "MATCH: same", "error": ""}, paired=True)["status"]
        == "verdict"
    )
    assert (
        module._answer_status({"status": "verdict", "verdict": "They look alike.", "error": ""}, paired=True)["status"]
        == "unverified"
    )
    assert module._answer_status({"status": "deferred", "verdict": "", "error": "down"}, paired=False)["status"] == (
        "deferred"
    )


def _written_paths(code: str) -> list[Path]:
    """The files a remote export or capture writes: each ``output_path = '...'`` it assigns."""
    return [Path(ast.literal_eval(value)) for value in re.findall(r"^output_path = (.+)$", code, re.M)]


def _fake_checkout(
    tmp_path: Path, module: ModuleType, monkeypatch: pytest.MonkeyPatch, snapshot: dict | None = None
) -> list[str]:
    (tmp_path / "local-agent").mkdir()
    (tmp_path / "local-agent" / "vlcheck.py").write_text(VLCHECK_STUB, encoding="utf-8")
    monkeypatch.setattr(module, "WORKFLOWS_ROOT", tmp_path)
    sent: list[str] = []

    def fake_kit(code: str, timeout: float) -> None:
        # What Kit leaves behind: an export writes its snapshot (a capture's image is the test's to write).
        sent.append(code)
        if "live_export_complete" in code:
            for path in _written_paths(code):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(snapshot or {"schema_version": 1, "items": []}))

    monkeypatch.setattr(module, "_send", fake_kit)
    return sent


@pytest.mark.parametrize("command", ["capture-camera", "capture-viewport"])
def test_capture_check_runs_vlcheck_and_records_the_verdict(tmp_path, monkeypatch, capsys, command) -> None:
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    image = tmp_path / "run" / "room.png"
    image.parent.mkdir()
    image.write_bytes(b"png")  # what Kit's capture leaves behind
    camera = ["--prim-path", "/World/envs/env_0/RoomCamera"] if command == "capture-camera" else []

    argv = [command, *camera, "--output-path", str(image), "--check", "Is the blue cube on the table?"]
    assert module.main(argv) == 0

    assert len(sent) == 1
    record = json.loads((tmp_path / "run" / "room.png.vlcheck.json").read_text())
    assert record["status"] == "verdict"
    assert record["verdict"] == f"YES, blue cube on the table in {image}"
    assert record["rubric"] == "Is the blue cube on the table?"
    assert "vlcheck verdict: YES" in capsys.readouterr().out


def test_capture_check_records_a_deferred_visual_check(tmp_path, monkeypatch, capsys) -> None:
    module = _load_script()
    _fake_checkout(tmp_path, module, monkeypatch)
    image = tmp_path / "run" / "room.png"
    image.parent.mkdir()
    image.write_bytes(b"png")  # what Kit's capture leaves behind

    argv = ["capture-viewport", "--output-path", str(image), "--check", "unavailable"]
    assert module.main(argv) == 0

    record = json.loads((tmp_path / "run" / "room.png.vlcheck.json").read_text())
    assert record["status"] == "deferred"
    assert "connection refused" in record["error"]
    assert "visual validation deferred" in capsys.readouterr().out


def test_capture_without_check_runs_no_vlcheck(tmp_path, monkeypatch) -> None:
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)

    assert module.main(["capture-viewport", "--output-path", str(tmp_path / "run" / "view.png")]) == 0

    assert len(sent) == 1
    assert not list(tmp_path.rglob("*.vlcheck.json"))


def _export_argv(run_dir: Path) -> list[str]:
    return [
        "export-scene",
        "--workflow",
        "my_workflow",
        "--root-path",
        "/World/envs/env_0",
        "--output-path",
        str(run_dir / "live_scene.json"),
    ]


def test_local_agent_export_needs_a_visual_check_in_the_run_directory(tmp_path, monkeypatch) -> None:
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    run_dir = tmp_path / "runs" / "my_workflow" / "20261207_120000"
    run_dir.mkdir(parents=True)
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")

    with pytest.raises(SystemExit, match="no visual check in .*--check"):
        module.main(_export_argv(run_dir))
    assert sent == []

    (run_dir / "captures").mkdir()
    _check_capture(module, run_dir / "captures" / "room.png")
    assert module.main(_export_argv(run_dir)) == 0
    assert len(sent) == 2


def _check_capture(module: ModuleType, image: Path) -> None:
    image.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(b"png")
    assert module.main(["capture-viewport", "--output-path", str(image), "--check", "Is the cube visible?"]) == 0


def test_local_agent_export_needs_a_visual_check_newer_than_the_last_live_edit(tmp_path, monkeypatch) -> None:
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    run_dir = tmp_path / "runs" / "my_workflow" / "20261207_120000"
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    _check_capture(module, run_dir / "room.png")

    # "Now move the cube": the check above shows the scene before this edit.
    cube = ["--prim-path", "/World/envs/env_0/BlueCube"]
    assert module.main(["set-transform", *cube, "--position=-0.1,0,0.8"]) == 0
    stamp = tmp_path / ".run" / "local-agent-bridge" / "live_edit.stamp"
    assert stamp.is_file()
    record = run_dir / "room.png.vlcheck.json"
    os.utime(record, ns=(stamp.stat().st_mtime_ns - 1_000_000,) * 2)
    sent.clear()

    with pytest.raises(SystemExit, match="only checks older than the last live edit"):
        module.main(_export_argv(run_dir))
    assert sent == []

    _check_capture(module, run_dir / "room-after-move.png")
    sent.clear()
    assert module.main(_export_argv(run_dir)) == 0
    assert len(sent) == 1


def test_local_agent_export_refuses_a_check_record_the_agent_wrote_itself(tmp_path, monkeypatch) -> None:
    """NVBug 7184853 (Spark, v0.10.0-rc6): every capture failed, so the agent wrote capture_dummy.vlcheck.json with
    "status": "deferred" itself, and export-scene accepted it as the visual check."""
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    run_dir = tmp_path / "runs" / "my_workflow" / "20261216_075550"
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    image = run_dir / "capture_dummy.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"png")
    forged = {
        "image": str(image),
        "camera": None,
        "rubric": "Is the table in view?",
        "status": "deferred",
        "verdict": "",
        "error": "VLM unavailable; visual validation deferred",
    }
    (run_dir / "capture_dummy.png.vlcheck.json").write_text(json.dumps(forged))

    with pytest.raises(SystemExit, match="no visual check made by live_scene_edit.py"):
        module.main(_export_argv(run_dir))
    assert sent == []


@pytest.mark.parametrize("change", ["record", "image"])
def test_local_agent_export_refuses_a_check_changed_after_it_was_made(tmp_path, monkeypatch, change) -> None:
    """A helper check counts only as written and only for the image bytes it judged."""
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    run_dir = tmp_path / "runs" / "my_workflow" / "now"
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    _check_capture(module, run_dir / "room.png")
    sent.clear()
    record = run_dir / "room.png.vlcheck.json"
    if change == "record":
        record.write_text(record.read_text().replace('"status": "verdict"', '"status": "deferred"'))
    else:
        (run_dir / "room.png").write_bytes(b"another frame")

    with pytest.raises(SystemExit, match="no visual check made by live_scene_edit.py"):
        module.main(_export_argv(run_dir))
    assert sent == []


def test_local_agent_export_refuses_a_forged_record_with_the_right_image_digest(tmp_path, monkeypatch) -> None:
    """Only the helper's ledger tells its checks apart: a hand-written record may carry the image's real digest."""
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    run_dir = tmp_path / "runs" / "my_workflow" / "now"
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    image = run_dir / "room.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"png")
    forged = {
        "image": str(image),
        "camera": None,
        "rubric": "Is it there?",
        "status": "verdict",
        "verdict": "PASS",
        "error": "",
        "image_sha256": hashlib.sha256(b"png").hexdigest(),
    }
    (run_dir / "room.png.vlcheck.json").write_text(json.dumps(forged, indent=2) + "\n")

    with pytest.raises(SystemExit, match="no visual check made by live_scene_edit.py"):
        module.main(_export_argv(run_dir))
    assert sent == []


def test_local_agent_export_refuses_an_earlier_record_put_back(tmp_path, monkeypatch) -> None:
    """The ledger keeps the latest check per path: an earlier deferred record restored over a later one is no check."""
    module = _load_script()
    _fake_checkout(tmp_path, module, monkeypatch)
    run_dir = tmp_path / "runs" / "my_workflow" / "now"
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    image = run_dir / "room.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"png")
    assert module.main(["capture-viewport", "--output-path", str(image), "--check", "unavailable: is it?"]) == 0
    earlier = (run_dir / "room.png.vlcheck.json").read_text()
    assert module.main(["capture-viewport", "--output-path", str(image), "--check", "Is it there?"]) == 0
    (run_dir / "room.png.vlcheck.json").write_text(earlier)

    with pytest.raises(SystemExit, match="no visual check made by live_scene_edit.py"):
        module.main(_export_argv(run_dir))


def test_a_check_counts_only_in_its_own_run(tmp_path, monkeypatch) -> None:
    module = _load_script()
    _fake_checkout(tmp_path, module, monkeypatch)
    other = tmp_path / "runs" / "my_workflow" / "earlier"
    _check_capture(module, other / "room.png")
    record = other / "room.png.vlcheck.json"
    assert module._trusted_check(record) is not None
    assert module._trusted_check(record, run_dir=tmp_path / "runs" / "my_workflow" / "now") is None


def test_no_live_check_is_taken_from_the_reopened_capture_folder(tmp_path, monkeypatch) -> None:
    """verify-bake writes the reopened captures to verify_bake/; a live check there could be compared with itself."""
    module = _load_script()
    _fake_checkout(tmp_path, module, monkeypatch)
    run_dir = tmp_path / "runs" / "my_workflow" / "now"
    _check_capture(module, run_dir / "verify_bake" / "Robot_head.png")
    _check_capture(module, run_dir / "captures" / "room.png")
    assert [record.name for record in module._vlcheck_records(run_dir)] == ["room.png.vlcheck.json"]


def test_a_capture_that_changes_while_it_is_checked_is_refused(tmp_path, monkeypatch) -> None:
    module = _load_script()
    _fake_checkout(tmp_path, module, monkeypatch)
    image = tmp_path / "run" / "room.png"
    image.parent.mkdir()
    image.write_bytes(b"png")

    def judge_then_change(images, prompt):
        image.write_bytes(b"another frame")
        return {"status": "verdict", "verdict": "PASS", "error": ""}

    monkeypatch.setattr(module, "_vlcheck", judge_then_change)
    with pytest.raises(SystemExit, match="changed while it was being checked"):
        module.main(["capture-viewport", "--output-path", str(image), "--check", "Is it there?"])
    assert not (tmp_path / "run" / "room.png.vlcheck.json").exists()


@pytest.mark.parametrize("name", ["room.png.vlcheck.json", "verify_bake.json", "vlcheck-ledger.jsonl"])
def test_no_helper_output_replaces_visual_check_evidence(tmp_path, monkeypatch, name) -> None:
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    argv = [*_export_argv(tmp_path / "run")]
    argv[argv.index("--output-path") + 1] = str(tmp_path / "run" / name)
    with pytest.raises(SystemExit, match="would replace visual-check evidence"):
        module.main(argv)
    assert sent == []


@pytest.mark.parametrize("command", ["capture-camera", "capture-viewport", "export-scene"])
def test_an_output_path_that_cannot_be_written_is_refused_before_kit_is_asked(tmp_path, monkeypatch, command) -> None:
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    state = module._bridge_state()
    state.mkdir(parents=True, exist_ok=True)
    (state / "g1_pose.pid").write_text("1", encoding="utf-8")
    (state / "g1_pose.run-dir").write_text("/runs/g1_pose/now\n", encoding="utf-8")
    (state / "closed.run-dir").write_text("/runs/closed/then\n", encoding="utf-8")
    argv = {
        "capture-camera": [command, "--prim-path", "/World/cam", "--check", "Is it there?"],
        "capture-viewport": [command, "--check", "Is it there?"],
        "export-scene": [command, "--workflow", "g1_pose", "--root-path", "/World/envs/env_0"],
    }[command]
    # "$I4H_RUN_DIR/head.png" in a shell where the variable is not set
    with pytest.raises(
        SystemExit, match=r"\$I4H_RUN_DIR is empty in a new shell.*g1_pose: /runs/g1_pose/now\)"
    ) as refused:
        module.main([*argv, "--output-path", "/head.png"])
    assert "closed" not in str(refused.value) and "<run directory>/head.png" in str(refused.value)
    (tmp_path / "file").write_text("", encoding="utf-8")
    with pytest.raises(SystemExit, match="cannot be written. Write the full path"):
        module.main([*argv, "--output-path", str(tmp_path / "file" / "head.png")])
    assert sent == []


def test_an_output_path_in_a_folder_still_to_be_made_is_accepted(tmp_path) -> None:
    module = _load_script()
    module._refuse_unwritable_output(
        argparse.Namespace(command="x", output_path=str(tmp_path / "new" / "deep" / "a.png"))
    )
    module._refuse_unwritable_output(argparse.Namespace(command="x", output_path="a.png"))


def test_a_retried_check_whose_image_changed_meanwhile_is_refused(tmp_path, monkeypatch) -> None:
    module = _load_script()
    _fake_checkout(tmp_path, module, monkeypatch)
    run_dir = tmp_path / "runs" / "my_workflow" / "now"
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    image = run_dir / "room.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"png")
    assert module.main(["capture-viewport", "--output-path", str(image), "--check", "unavailable: is it there?"]) == 0

    def change_then_answer(images, prompt):
        image.write_bytes(b"another frame")
        return {"status": "verdict", "verdict": "PASS", "error": ""}

    monkeypatch.setattr(module, "_vlcheck", change_then_answer)
    with pytest.raises(SystemExit, match="changed while its check was run again"):
        module.main(_export_argv(run_dir))


def test_local_agent_export_runs_a_deferred_check_again(tmp_path, monkeypatch, capsys) -> None:
    """A deferred check is retried at export: a vision model that answers now gives its verdict."""
    module = _load_script()
    _fake_checkout(tmp_path, module, monkeypatch)
    run_dir = tmp_path / "runs" / "my_workflow" / "now"
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    image = run_dir / "room.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"png")
    assert module.main(["capture-viewport", "--output-path", str(image), "--check", "unavailable: is it there?"]) == 0
    record = run_dir / "room.png.vlcheck.json"
    assert json.loads(record.read_text())["status"] == "deferred"

    calls = []

    def answers_now(images, prompt):
        calls.append((images, prompt))
        return {"status": "verdict", "verdict": "PASS", "error": ""}

    monkeypatch.setattr(module, "_vlcheck", answers_now)
    assert module.main(_export_argv(run_dir)) == 0
    assert calls == [([image], "unavailable: is it there?")]

    data = json.loads(record.read_text())
    assert (data["status"], data["verdict"]) == ("verdict", "PASS")
    assert module._trusted_check(record) is not None
    assert "visual check run again at export: vlcheck verdict: PASS" in capsys.readouterr().out


def test_local_agent_export_keeps_a_deferred_check_deferred_while_the_model_is_down(tmp_path, monkeypatch, capsys):
    module = _load_script()
    _fake_checkout(tmp_path, module, monkeypatch)
    run_dir = tmp_path / "runs" / "my_workflow" / "now"
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    image = run_dir / "room.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"png")
    assert module.main(["capture-viewport", "--output-path", str(image), "--check", "unavailable: is it there?"]) == 0

    assert module.main(_export_argv(run_dir)) == 0

    assert json.loads((run_dir / "room.png.vlcheck.json").read_text())["status"] == "deferred"
    assert "visual validation still deferred at export" in capsys.readouterr().out


def test_local_agent_export_looks_for_the_check_in_the_bridge_run_directory(tmp_path, monkeypatch) -> None:
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / "runs" / "my_workflow" / "20261207_120000"
    run_dir.mkdir(parents=True)
    state = tmp_path / ".run" / "local-agent-bridge"
    state.mkdir(parents=True)
    (state / "my_workflow.run-dir").write_text(f"{run_dir}\n")
    # A check from an earlier session, deep under the checkout, is not one of this session's.
    _check_capture(module, tmp_path / "runs" / "my_workflow" / "20261201_090000" / "captures" / "room.png")
    sent.clear()
    argv = _export_argv(run_dir)

    with pytest.raises(SystemExit, match=f"no visual check in {run_dir}"):
        module.main(argv)
    assert sent == []

    _check_capture(module, run_dir / "captures" / "room.png")
    sent.clear()
    assert module.main(argv) == 0
    assert len(sent) == 1


def test_local_agent_export_writes_the_bake_snapshot_into_the_session_run_directory(tmp_path, monkeypatch) -> None:
    # NVBug 7184853 (WF-AI-078): the agent exported into a new folder; export-scene took the checks from the session's
    # run directory, verify-bake looked beside the snapshot, found no live capture and left both cameras unverified.
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / "runs" / "my_workflow" / "20261207_120000"
    run_dir.mkdir(parents=True)
    state = tmp_path / ".run" / "local-agent-bridge"
    state.mkdir(parents=True)
    (state / "my_workflow.run-dir").write_text(f"{run_dir}\n")
    _check_capture(module, run_dir / "captures" / "room.png")
    elsewhere = tmp_path / "runs" / "my_workflow" / "20261207_120500"
    elsewhere.mkdir()
    sent.clear()

    with pytest.raises(
        SystemExit, match=r"belongs in the live session's run directory .*bridge\.sh rundir my_workflow"
    ):
        module.main(_export_argv(elsewhere))
    assert sent == []
    assert not (elsewhere / "live_scene.json").exists()

    assert module.main(_export_argv(run_dir)) == 0
    assert len(sent) == 1


def test_live_edits_outside_the_local_agent_leave_no_stamp(tmp_path, monkeypatch) -> None:
    module = _load_script()
    _fake_checkout(tmp_path, module, monkeypatch)
    monkeypatch.delenv("I4H_LOCAL_AGENT", raising=False)

    assert module.main(["add-cube", "--prim-path", "/World/envs/env_0/BlueCube"]) == 0

    assert not (tmp_path / ".run").exists()


@pytest.mark.parametrize(
    ("argv", "hint"),
    [
        (["add-known-asset", "--asset", "g1", "--prim-path", "/World/envs/env_0/Robot", "--name", "G1"], "'g1'"),
        (["add-cube", "--prim-path", "/World/envs/env_0/Box", "--name", "blue-box"], "'blue_box'"),
        (["add-usd", "--usd-path", "/tmp/x.usd", "--prim-path", "/World/envs/env_0/X", "--name", "2nd"], None),
        (["camera-from-view", "--prim-path", "/World/envs/env_0/RoomCamera", "--alias", "RoomCam"], "'room_cam'"),
    ],
)
def test_a_name_the_bake_cannot_use_is_refused_before_the_edit(tmp_path, monkeypatch, capsys, argv, hint) -> None:
    # NVBug 7184853 (WF-AI-078): `add-known-asset ... --name G1` was applied live and exported, then
    # `authoring_info.py snapshot` refused "invalid name 'G1'" at the bake, after the whole scene was built.
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    with pytest.raises(SystemExit) as refused:
        module.main(argv)
    assert refused.value.code == 2
    assert sent == []
    err = capsys.readouterr().err
    assert "cannot name a baked source item: use lower case letters, digits and _, starting with a letter" in err
    if hint:
        assert f"such as {hint}" in err


def test_local_agent_adds_prims_only_under_the_environment_root(tmp_path, monkeypatch) -> None:
    # NVBug 7184853: the Local Agent put the table at /Table and the room camera at /World/RoomCamera; export-scene
    # reads only /World/envs/env_0, so the bake kept the robot alone.
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    for argv in (
        ["add-known-asset", "--asset", "surgical_table", "--prim-path", "/Table"],
        ["add-cube", "--prim-path", "/World/RedCube"],
        ["add-usd", "--prim-path", "/World/Tray", "--usd-path", "tray.usd"],
        ["camera-from-view", "--prim-path", "/World/RoomCamera"],
    ):
        name = argv[argv.index("--prim-path") + 1].rsplit("/", 1)[-1]
        with pytest.raises(SystemExit, match=f"outside the environment root .*--prim-path /World/envs/env_0/{name}"):
            module.main(argv)
    assert sent == []
    assert not (tmp_path / ".run").exists()

    assert module.main(["add-cube", "--prim-path", "/World/envs/env_0/RedCube"]) == 0
    assert module.main(["camera-from-view", "--prim-path", "/World/envs/env_0/RoomCamera"]) == 0
    # Outside the Local Agent the helper stays a plain tool.
    monkeypatch.delenv("I4H_LOCAL_AGENT")
    assert module.main(["add-cube", "--prim-path", "/World/RedCube"]) == 0


def test_export_outside_the_local_agent_needs_no_visual_check(tmp_path, monkeypatch) -> None:
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    monkeypatch.delenv("I4H_LOCAL_AGENT", raising=False)

    assert module.main(_export_argv(tmp_path)) == 0
    assert len(sent) == 1


@pytest.mark.parametrize("environment", ["env_1", "env_01", "env_10"])
@pytest.mark.parametrize("command", ["add-cube", "add-known-asset", "add-usd", "camera-from-view"])
def test_local_agent_rejects_other_environment_roots(tmp_path, monkeypatch, command, environment) -> None:
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    options = {"add-known-asset": ["--asset", "surgical_table"], "add-usd": ["--usd-path", "tray.usd"]}
    argv = [command, "--prim-path", f"/World/envs/{environment}/Object", *options.get(command, [])]

    with pytest.raises(SystemExit, match="outside the environment root /World/envs/env_0"):
        module.main(argv)
    assert not sent
    assert not (tmp_path / ".run").exists()


def _item(path: str, **overrides: object) -> dict:
    item = {
        "kind": "primitive",
        "relative_prim_path": path,
        "position_m": [0.5, 0.0, 0.8],
        "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
        "scale": [1.0, 1.0, 1.0],
        "world_position_m": [0.0, 0.0, 0.0],
        "world_rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
    }
    item.update(overrides)
    return item


CAMERA = {
    "kind": "camera",
    "focal_length": 18.0,
    "focus_distance": 1.5,
    "horizontal_aperture": 20.955,
    "vertical_aperture": 15.29,
    "clipping_range_m": [0.01, 100.0],
}


def _snapshot(*items: dict) -> dict:
    root = "/World/envs/env_0"
    return {
        "schema_version": 1,
        "workflow": "my_workflow",
        "environment_root": root,
        "items": list(items),
        "execution_state": {"timeline_paused": True, "timeline_time_s": 0.0, "control_step": 0},
    }


def test_compare_snapshots_accepts_a_faithful_bake() -> None:
    module = _load_script()
    live = _snapshot(_item("BlueCube"), _item("RoomCamera", **CAMERA))
    baked = _snapshot(_item("BlueCube", position_m=[0.501, 0.0, 0.8]), _item("RoomCamera", **CAMERA))

    assert module.compare_snapshots(live, baked) == []


def test_compare_snapshots_names_each_difference() -> None:
    module = _load_script()
    roll = [math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4)]  # (w, x, y, z) written as (x, y, z, w)
    live = _snapshot(
        _item("BlueCube"),
        _item("Table"),
        _item("Tray", scale=[1.0, 1.0, 1.0]),
        _item("RoomCamera", **CAMERA),
        _item("WristCamera", **CAMERA),
        _item("HeadCamera", **CAMERA),
    )
    baked = _snapshot(
        _item("BlueCube", position_m=[0.6, 0.0, 0.8]),
        _item("Table", rotation_xyzw=roll),
        _item("Tray", scale=[1.2, 1.0, 1.0]),
        _item("RoomCamera", **{**CAMERA, "focal_length": 24.0}),
        _item("WristCamera", **{**CAMERA, "focus_distance": 0.4}),
    )

    mismatches = module.compare_snapshots(live, baked)

    assert len(mismatches) == 6, mismatches
    assert mismatches[0].startswith("BlueCube: position")
    assert mismatches[1].startswith("Table: rotation differs by 90.0 deg")
    assert mismatches[2].startswith("Tray: scale")
    assert mismatches[3].startswith("RoomCamera: focal_length 24.0")
    assert mismatches[4].startswith("WristCamera: focus_distance 0.4")
    assert mismatches[5] == "HeadCamera: missing from the reopened scene"


@pytest.mark.parametrize("faithful", [True, False])
def test_verify_bake_exports_the_reopened_stage_and_writes_its_report(tmp_path, monkeypatch, faithful) -> None:
    module = _load_script()
    run_dir = tmp_path / "runs" / "my_workflow" / "20261207_120000"
    run_dir.mkdir(parents=True)
    live = _snapshot(_item("BlueCube"), _item("RoomCamera", **CAMERA))
    (run_dir / "live_scene.json").write_text(json.dumps(live))
    reopened = live if faithful else _snapshot(_item("BlueCube"))
    sent: list[str] = []

    def fake_kit(code: str, timeout: float) -> None:
        # The reopened stage, exported with the live snapshot as its baseline.
        compile(code, "verify_bake_remote.py", "exec")
        sent.append(code)
        (run_dir / "reopened_scene.json").write_text(json.dumps(reopened))

    monkeypatch.setattr(module, "_send", fake_kit)

    argv = ["verify-bake", "--workflow", "my_workflow", "--snapshot", str(run_dir / "live_scene.json")]
    assert module.main(argv) == (0 if faithful else 1)

    assert str(run_dir / "live_scene.json") in sent[0]
    assert str(run_dir / "reopened_scene.json") in sent[0]
    report = json.loads((run_dir / "verify_bake.json").read_text())
    assert report["passed"] is faithful
    assert report["items_checked"] == 2
    assert report["mismatches"] == ([] if faithful else ["RoomCamera: missing from the reopened scene"])


@pytest.mark.parametrize("change", ["extra_prim", "focus_distance", "missing_focus_distance"])
def test_verify_bake_rejects_extra_prims_and_changed_focus(tmp_path, monkeypatch, change) -> None:
    module = _load_script()
    live = _snapshot(_item("RoomCamera", **CAMERA))
    baked_camera = _item("RoomCamera", **CAMERA)
    if change == "focus_distance":
        baked_camera["focus_distance"] = 50.0
    elif change == "missing_focus_distance":
        del baked_camera["focus_distance"]
    baked = _snapshot(baked_camera)
    if change == "extra_prim":
        baked["items"].append(_item("ShouldHaveBeenRemoved"))
    snapshot = tmp_path / "live_scene.json"
    snapshot.write_text(json.dumps(live))

    def fake_kit(code, timeout):
        (tmp_path / "reopened_scene.json").write_text(json.dumps(baked))

    monkeypatch.setattr(module, "_send", fake_kit)
    assert module.main(["verify-bake", "--workflow", "my_workflow", "--snapshot", str(snapshot)]) == 1
    report = json.loads((tmp_path / "verify_bake.json").read_text())
    assert report["passed"] is False
    assert len(report["mismatches"]) == 1
    expected = "ShouldHaveBeenRemoved: unexpected" if change == "extra_prim" else "RoomCamera: focus_distance"
    assert report["mismatches"][0].startswith(expected)


@pytest.mark.parametrize("reopened", [False, True])
def test_verify_bake_refuses_the_session_the_bake_came_from(tmp_path, monkeypatch, reopened) -> None:
    """WF-AI-023: with the session never stopped, verify-bake compared the live scene with itself and passed."""
    module = _load_script()
    monkeypatch.setattr(module, "WORKFLOWS_ROOT", tmp_path)
    live = _snapshot(_item("BlueCube"))
    snapshot = tmp_path / "live_scene.json"
    snapshot.write_text(json.dumps(live))
    pid_file = tmp_path / ".run" / "local-agent-bridge" / "my_workflow.pid"
    pid_file.parent.mkdir(parents=True)
    pid_file.write_text(f"{os.getpid()}\n")
    exported = snapshot.stat().st_mtime_ns
    started = exported + (10**9 if reopened else -(10**9))
    os.utime(pid_file, ns=(started, started))
    sent: list[str] = []

    def fake_kit(code, timeout):
        sent.append(code)
        (tmp_path / "reopened_scene.json").write_text(json.dumps(live))

    monkeypatch.setattr(module, "_send", fake_kit)
    argv = ["verify-bake", "--workflow", "my_workflow", "--snapshot", str(snapshot)]
    if reopened:
        assert module.main(argv) == 0
        assert sent
    else:
        with pytest.raises(SystemExit, match="has not been reopened.*bridge.sh stop my_workflow"):
            module.main(argv)
        assert not sent
        assert not (tmp_path / "verify_bake.json").exists()


def test_verify_bake_needs_the_bake_snapshot(tmp_path) -> None:
    module = _load_script()

    with pytest.raises(SystemExit, match="no snapshot at"):
        module.main(["verify-bake", "--workflow", "my_workflow", "--snapshot", str(tmp_path / "live_scene.json")])


def test_verify_bake_names_the_bake_when_given_the_reopened_run_directory(tmp_path, monkeypatch) -> None:
    """WF-AI-023 at 06a31803: --snapshot named the new run directory, and the bake was never compared."""
    module = _load_script()
    monkeypatch.setattr(module, "WORKFLOWS_ROOT", tmp_path)
    state, baked = tmp_path / ".run" / "local-agent-bridge", tmp_path / "runs" / "baked"
    state.mkdir(parents=True)
    baked.mkdir(parents=True)
    (state / "my_workflow.unverified-bake").write_text(f"{baked}\n")
    argv = [
        "verify-bake",
        "--workflow",
        "my_workflow",
        "--snapshot",
        str(tmp_path / "runs" / "new" / "live_scene.json"),
    ]
    with pytest.raises(SystemExit, match="export-scene writes it"):  # the recorded bake is gone too
        module.main(argv)
    (baked / "live_scene.json").write_text("{}")
    with pytest.raises(SystemExit, match=rf"Do not export again.*--snapshot {baked}/live_scene\.json --check"):
        module.main(argv)


def test_verify_bake_takes_the_newest_bake(tmp_path, monkeypatch) -> None:
    """WF-AI-078 at ca375081: after the second bake the reopened scene was compared with the first snapshot only."""
    module = _load_script()
    monkeypatch.setattr(module, "WORKFLOWS_ROOT", tmp_path)
    state = tmp_path / ".run" / "local-agent-bridge"
    state.mkdir(parents=True)
    first, second = (tmp_path / "runs" / name / "live_scene.json" for name in ("first", "second"))
    for exported, snapshot in enumerate((first, second), start=1):
        snapshot.parent.mkdir(parents=True)
        snapshot.write_text(json.dumps({**_snapshot(_item("BlueCube")), "exported_ns": exported}))
    (state / "my_workflow.unverified-bake").write_text(f"{second.parent}\n")
    monkeypatch.setattr(module, "_reopened_since", lambda *_: 10)
    with pytest.raises(SystemExit, match=rf"earlier bake; my_workflow was baked again.*--snapshot {second} --check"):
        module._require_reopened_session("my_workflow", first)
    module._require_reopened_session("my_workflow", second)
    copy = tmp_path / "copy.json"
    copy.write_text(second.read_text())
    module._require_reopened_session("my_workflow", copy)  # the same bake under another name


# NVBug 7184853: live_scene.json could never list the G1's head camera, which add-known-asset creates
# unmarked below the robot, and verify-bake compared only transforms and optics, not what the cameras show.
ROOT = "/World/envs/env_0"
LIVE_HEAD = f"{ROOT}/Robot/Asset/head_link/RobotHeadCam"
BAKED_HEAD = f"{ROOT}/Robot/head_link/RobotHeadCam"
HEAD_OPTICS = {
    "focal_length": 15.0,
    "focus_distance": 400.0,
    "horizontal_aperture": 20.955,
    "vertical_aperture": 15.71625,
    "clipping_range_m": [0.1, 5.0],
}


def _g1(head: str | None, **optics: object) -> dict:
    camera = {
        "alias": "head",
        "prim_path": head,
        **(
            {**HEAD_OPTICS, **optics, "world_position_m": [0.0, 0.0, 0.0], "world_rotation_xyzw": [0.0, 0.0, 0.0, 1.0]}
            if head
            else {"expected": LIVE_HEAD}
        ),
    }
    return _item(
        "Robot",
        kind="known_asset",
        preset="g1",
        prim_path=f"{ROOT}/Robot",
        attached_cameras=[camera],
        joint_positions={"joint": 0.0},
        configured_joint_positions={"joint": 0.0},
    )


def test_export_scene_looks_up_each_attached_camera_live_and_baked() -> None:
    module = _load_script()
    args = module.build_parser().parse_args(_export_argv(Path("/tmp/run")))

    code = args.code_builder(args)

    compile(code, "export_scene_remote.py", "exec")
    assert (
        "'g1': [{'alias': 'head', 'live': 'Asset/head_link/RobotHeadCam', 'runtime': 'head_link/RobotHeadCam'}]" in code
    )
    assert 'item["attached_cameras"] = attached' in code


def test_export_scene_refuses_a_g1_without_its_head_camera(tmp_path, monkeypatch) -> None:
    module = _load_script()
    _fake_checkout(tmp_path, module, monkeypatch, snapshot=_snapshot(_item("Table"), _g1(None)))

    with pytest.raises(SystemExit, match=f"Robot \\(g1\\): no head camera at {LIVE_HEAD}"):
        module.main(_export_argv(tmp_path))
    assert not (tmp_path / "live_scene.json").exists()


def test_export_scene_refuses_a_head_camera_kit_recreated_with_default_optics(tmp_path, monkeypatch) -> None:
    """On the x86 GPU check, `remove` of the head camera left a camera at the same path: Kit recreated it for the
    viewport (live preview) or the camera sensor (embodiment) with USD's defaults, and the export took it."""
    module = _load_script()
    default = {
        "focal_length": 50.0,
        "focus_distance": 0.0,
        "vertical_aperture": 15.2908,
        "clipping_range_m": [1.0, 1e6],
    }
    for case, head in enumerate((LIVE_HEAD, BAKED_HEAD)):
        checkout = tmp_path / str(case)
        checkout.mkdir()
        _fake_checkout(checkout, module, monkeypatch, snapshot=_snapshot(_g1(head, **default)))

        with pytest.raises(SystemExit, match="does not have its preset's optics") as refused:
            module.main(_export_argv(checkout))
        assert f"Robot (g1): head camera at {head} has focal_length 50.0 (preset 15.0)" in str(refused.value)
        assert "clipping_range_m [1.0, 1000000.0] (preset [0.1, 5.0])" in str(refused.value)
        assert not (checkout / "live_scene.json").exists()
        # Each path gets its own remedy: a live preview is re-added; the embodiment path may be one a removed
        # preview left behind (session 2 of the GPU check), or a reopened embodiment's.
        if head == LIVE_HEAD:
            assert "This is the live preview's camera" in str(refused.value)
            assert "reopen the scene" not in str(refused.value)
        else:
            assert "This is the registered embodiment's camera path" in str(refused.value)
            assert f"the live preview's own camera ({LIVE_HEAD}) was not found" in str(refused.value)
            assert "reopen the scene" in str(refused.value)
    # Float32 USD values of the preset's optics are the preset's.
    float32 = {"horizontal_aperture": 20.954999923706055, "vertical_aperture": 15.7162504196167}
    checkout = tmp_path / "float32"
    checkout.mkdir()
    _fake_checkout(checkout, module, monkeypatch, snapshot=_snapshot(_g1(LIVE_HEAD, **float32)))
    assert module.main(_export_argv(checkout)) == 0


def test_export_scene_lists_the_g1_head_camera(tmp_path, monkeypatch, capsys) -> None:
    module = _load_script()
    _fake_checkout(tmp_path, module, monkeypatch, snapshot=_snapshot(_g1(LIVE_HEAD)))

    assert module.main(_export_argv(tmp_path)) == 0

    assert f"attached_camera Robot:head={LIVE_HEAD}" in capsys.readouterr().out
    exported = json.loads((tmp_path / "live_scene.json").read_text())
    assert exported["items"][0]["attached_cameras"][0]["prim_path"] == LIVE_HEAD


def test_compare_snapshots_checks_the_baked_embodiment_camera() -> None:
    module = _load_script()
    live = _snapshot(_g1(LIVE_HEAD))

    assert module.compare_snapshots(live, _snapshot(_g1(BAKED_HEAD))) == []
    assert module.compare_snapshots(live, _snapshot(_g1(BAKED_HEAD, focal_length=24.0))) == [
        "Robot: head camera focal_length 24.0, live 15.0"
    ]
    # A G1 baked as a plain USD, or a scene manifest without the head camera, spawns no RobotHeadCam.
    for reopened in (_g1(None), _item("Robot")):
        mismatches = module.compare_snapshots(live, _snapshot(reopened))
        assert any(
            item.startswith("Robot: attached head camera missing from the reopened scene") for item in mismatches
        )


class _Prim:
    """Just enough of a USD prim for the export code: a path, a type and an authoring marker."""

    def __init__(self, path: str, type_name: str = "Xform", marker: dict | None = None) -> None:
        self.path, self.type_name, self.marker = path, type_name, marker

    def IsValid(self) -> bool:  # noqa: N802 - pxr API
        return True

    def GetPath(self) -> str:  # noqa: N802
        return self.path

    def GetTypeName(self) -> str:  # noqa: N802
        return self.type_name

    def GetCustomDataByKey(self, key: str) -> str | None:  # noqa: N802
        return json.dumps(self.marker) if self.marker else None


def _run_export_code(code: str, prims: list[_Prim], monkeypatch: pytest.MonkeyPatch) -> None:
    """Execute a remote export against a stand-in stage: identity transforms, fixed camera optics."""
    by_path = {prim.path: prim for prim in prims}
    stage = SimpleNamespace(GetPrimAtPath=lambda path: by_path.get(path))
    value = lambda result: SimpleNamespace(Get=lambda: result)  # noqa: E731
    transform = SimpleNamespace(
        GetRotation=lambda: SimpleNamespace(
            GetQuat=lambda: SimpleNamespace(GetImaginary=lambda: (0.0, 0.0, 0.0), GetReal=lambda: 1.0)
        ),
        GetTranslation=lambda: (0.0, 0.0, 0.0),
        GetScale=lambda: (1.0, 1.0, 1.0),
    )
    camera = SimpleNamespace(
        GetFocalLengthAttr=lambda: value(HEAD_OPTICS["focal_length"]),
        GetFocusDistanceAttr=lambda: value(HEAD_OPTICS["focus_distance"]),
        GetHorizontalApertureAttr=lambda: value(HEAD_OPTICS["horizontal_aperture"]),
        GetVerticalApertureAttr=lambda: value(HEAD_OPTICS["vertical_aperture"]),
        GetClippingRangeAttr=lambda: value(HEAD_OPTICS["clipping_range_m"]),
    )
    pxr = SimpleNamespace(
        Gf=SimpleNamespace(Transform=lambda matrix: transform),
        Usd=SimpleNamespace(PrimRange=lambda root: [prim for prim in prims if prim.path.startswith(root.path)]),
        UsdGeom=SimpleNamespace(
            Xformable=lambda prim: SimpleNamespace(GetLocalTransformation=lambda: None), Camera=lambda prim: camera
        ),
    )
    omni = SimpleNamespace(usd=SimpleNamespace(get_context=lambda: SimpleNamespace(get_stage=lambda: stage)))
    monkeypatch.setitem(sys.modules, "pxr", pxr)
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.usd", omni.usd)
    joints = ModuleType("i4h_arena.authoring_joints")
    joints.reads = []
    joints.robot_joint_positions = lambda prim, name, *, initial=False: joints.reads.append(initial) or {"joint": 0.0}
    joints.world_pose = lambda prim: {"world_position_m": [0.0, 0.0, 0.0], "world_rotation_xyzw": [0.0, 0.0, 0.0, 1.0]}
    joints.authoring_execution_state = lambda **kwargs: {"timeline_paused": True, "control_step": 0}
    joints.unsaved_parts = lambda stage: []
    monkeypatch.setitem(sys.modules, joints.__name__, joints)
    exec(compile(code, "export_remote.py", "exec"), {})  # noqa: S102 - the generated Kit script


def _g1_stage(camera_path: str) -> list[_Prim]:
    return [
        _Prim(ROOT),
        _Prim(f"{ROOT}/Robot", marker={"kind": "known_asset", "preset": "g1", "name": "robot"}),
        _Prim(camera_path, type_name="Camera"),
    ]


@pytest.mark.parametrize("camera_path", [LIVE_HEAD, BAKED_HEAD])
def test_export_scene_finds_the_head_camera_of_a_live_preview_or_an_embodiment(
    tmp_path, monkeypatch, camera_path
) -> None:
    module = _load_script()
    args = module.build_parser().parse_args(_export_argv(tmp_path))

    _run_export_code(args.code_builder(args), _g1_stage(camera_path), monkeypatch)

    (robot,) = json.loads((tmp_path / "live_scene.json").read_text())["items"]
    assert robot["attached_cameras"][0]["prim_path"] == camera_path
    assert robot["attached_cameras"][0]["focal_length"] == HEAD_OPTICS["focal_length"]


def test_verify_bake_accepts_the_head_camera_only_under_the_embodiment(tmp_path, monkeypatch) -> None:
    module = _load_script()
    snapshot = tmp_path / "live_scene.json"
    live = _snapshot({**_g1(LIVE_HEAD), "position_m": [0.0, 0.0, 0.0]})
    snapshot.write_text(json.dumps(live))
    args = module.build_parser().parse_args(["verify-bake", "--workflow", "my_workflow", "--snapshot", str(snapshot)])
    reopened = tmp_path / "reopened_scene.json"

    # A G1 baked as a plain USD below Robot/Asset keeps its camera at the live preview's path.
    _run_export_code(args.code_builder(args), _g1_stage(LIVE_HEAD), monkeypatch)
    (robot,) = json.loads(reopened.read_text())["items"]
    assert robot["attached_cameras"] == [{"alias": "head", "prim_path": None, "expected": BAKED_HEAD}]
    (mismatch,) = module.compare_snapshots(live, json.loads(reopened.read_text()))
    assert mismatch.startswith("Robot: attached head camera missing from the reopened scene")

    _run_export_code(args.code_builder(args), _g1_stage(BAKED_HEAD), monkeypatch)
    assert module.compare_snapshots(live, json.loads(reopened.read_text())) == []


def test_capture_check_records_which_camera_it_captured(tmp_path, monkeypatch) -> None:
    module = _load_script()
    _fake_checkout(tmp_path, module, monkeypatch)
    image = tmp_path / "run" / "head.png"
    image.parent.mkdir()
    image.write_bytes(b"png")

    argv = ["capture-camera", "--prim-path", LIVE_HEAD, "--output-path", str(image), "--check", "Is the table ahead?"]
    assert module.main(argv) == 0

    assert json.loads((tmp_path / "run" / "head.png.vlcheck.json").read_text())["camera"] == LIVE_HEAD


def _bake_run(tmp_path: Path, module: ModuleType, monkeypatch: pytest.MonkeyPatch, rubric: str) -> tuple[Path, list]:
    """A bake run directory with live checks of the room and head cameras, and a reopened scene to compare."""
    _fake_checkout(tmp_path, module, monkeypatch)
    run_dir = tmp_path / "runs" / "my_workflow" / "20261207_120000"
    live = _snapshot(
        _item("BlueCube"),
        _item("RoomCamera", **CAMERA),
        _item("WristCamera", **CAMERA),  # never captured live
        _g1(LIVE_HEAD),
    )
    for camera, name in ((f"{ROOT}/RoomCamera", "room"), (LIVE_HEAD, "head")):
        image = run_dir / "captures" / f"{name}.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"png")
        argv = ["capture-camera", "--prim-path", camera, "--output-path", str(image), "--check", rubric]
        assert module.main(argv) == 0
    (run_dir / "live_scene.json").write_text(json.dumps(live))
    reopened = _snapshot(
        _item("BlueCube"), _item("RoomCamera", **CAMERA), _item("WristCamera", **CAMERA), _g1(BAKED_HEAD)
    )
    sent: list[str] = []

    def fake_kit(code: str, timeout: float) -> None:
        sent.append(code)
        if "live_export_complete" in code:
            (run_dir / "reopened_scene.json").write_text(json.dumps(reopened))
            return
        for path in _written_paths(code):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"png")

    monkeypatch.setattr(module, "_send", fake_kit)
    return run_dir, sent


def test_verify_bake_check_judges_each_reopened_camera_beside_its_live_capture(tmp_path, monkeypatch, capsys) -> None:
    module = _load_script()
    run_dir, sent = _bake_run(tmp_path, module, monkeypatch, "Is the blue cube on the table?")
    argv = ["verify-bake", "--workflow", "my_workflow", "--snapshot", str(run_dir / "live_scene.json")]

    assert module.main([*argv, "--check", "Is the blue cube on the table?"]) == 1

    # One export of the reopened stage, then one capture per camera that has a live capture to compare with.
    assert len(sent) == 3
    assert f"path = '{ROOT}/RoomCamera'" in sent[1] and f"path = {BAKED_HEAD!r}" in sent[2]
    report = json.loads((run_dir / "verify_bake.json").read_text())
    assert report["passed"] is False
    assert report["bounds_passed"] is True
    checks = {check["camera"]: check for check in report["visual_checks"]}
    assert set(checks) == {"RoomCamera", "WristCamera", "Robot:head"}
    head = checks["Robot:head"]
    assert head["status"] == "verdict"
    assert head["reopened_prim"] == BAKED_HEAD
    live_image, reopened_image = run_dir / "captures" / "head.png", run_dir / "verify_bake" / "Robot_head.png"
    assert head["verdict"] == f"MATCH: blue cube on the table in {live_image} + {reopened_image}"
    assert checks["RoomCamera"]["status"] == "verdict"
    assert checks["WristCamera"]["status"] == "no live capture"
    out = capsys.readouterr().out
    assert "bake_visual WristCamera no live capture" in out and "report it as unverified" in out
    assert (
        "bake_checks 2 of 3 cameras compared with a current live picture; "
        "unverified (missing, deferred or stale): WristCamera (no live capture)\n" in out
    )


def test_the_summary_of_the_picture_checks_names_what_was_not_compared() -> None:
    module = _load_script()
    seen = {"status": "verdict", "verdict": "MATCH"}
    assert module._checks_summary([{"camera": "Room", **seen}]) == (
        "1 of 1 cameras compared with a current live picture; unverified (missing, deferred or stale): none"
    )
    stale = {"camera": "Head", **seen, "live_capture_stale": True}
    late = {"camera": "Wrist", "status": "deferred"}
    assert module._checks_summary([{"camera": "Room", **seen}, stale, late]).endswith(
        ": Head (stale), Wrist (deferred)"
    )


def test_verify_bake_check_records_a_deferred_comparison(tmp_path, monkeypatch, capsys) -> None:
    module = _load_script()
    run_dir, _ = _bake_run(tmp_path, module, monkeypatch, "unavailable")
    argv = ["verify-bake", "--workflow", "my_workflow", "--snapshot", str(run_dir / "live_scene.json")]

    assert module.main([*argv, "--check", "unavailable"]) == 1

    checks = json.loads((run_dir / "verify_bake.json").read_text())["visual_checks"]
    assert {check["status"] for check in checks} == {"deferred", "no live capture"}
    assert "bake_visual Robot:head deferred: VLCHECK ERROR" in capsys.readouterr().out


def test_verify_bake_keeps_its_report_when_a_capture_fails(tmp_path, monkeypatch, capsys) -> None:
    module = _load_script()
    run_dir, sent = _bake_run(tmp_path, module, monkeypatch, "Is the blue cube on the table?")
    kit = module._send

    def head_capture_fails(code: str, timeout: float) -> None:
        if BAKED_HEAD in code and "live_export_complete" not in code:
            # The transform and optics result is already on disk, its visual part still pending.
            assert json.loads((run_dir / "verify_bake.json").read_text())["visual_checks"] == "pending"
            sent.append(code)
            raise subprocess.CalledProcessError(1, ["isaacsim_send.py"])
        kit(code, timeout)

    monkeypatch.setattr(module, "_send", head_capture_fails)
    argv = ["verify-bake", "--workflow", "my_workflow", "--snapshot", str(run_dir / "live_scene.json")]

    assert module.main([*argv, "--check", "Is the blue cube on the table?"]) == 1

    report = json.loads((run_dir / "verify_bake.json").read_text())
    assert report["passed"] is False
    assert report["bounds_passed"] is True
    checks = {check["camera"]: check for check in report["visual_checks"]}
    assert checks["Robot:head"]["status"] == "capture failed"
    assert checks["Robot:head"]["error"] == "Kit capture exited 1"
    assert checks["RoomCamera"]["status"] == "verdict"
    assert "bake_visual Robot:head capture failed" in capsys.readouterr().out


def test_verify_bake_flags_a_live_capture_older_than_the_last_edit(tmp_path, monkeypatch, capsys) -> None:
    module = _load_script()
    run_dir, _ = _bake_run(tmp_path, module, monkeypatch, "Is the blue cube on the table?")
    # The robot was moved after its head camera was checked; the room camera was checked again afterwards.
    # A move stamps both the live edit and the change of what the cameras show.
    stamp = tmp_path / ".run" / "local-agent-bridge" / "live_edit.stamp"
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.touch()
    edit = stamp.stat().st_mtime_ns
    content = stamp.with_name("live_content_edit.stamp")
    content.touch()
    os.utime(content, ns=(edit, edit))
    os.utime(run_dir / "captures" / "head.png.vlcheck.json", ns=(edit - 1_000_000,) * 2)
    os.utime(run_dir / "captures" / "room.png.vlcheck.json", ns=(edit - 1_000_000,) * 2)
    newer = run_dir / "captures" / "room-after-move.png"
    newer.write_bytes(b"png")
    record = {
        "image": str(newer),
        "camera": f"{ROOT}/RoomCamera",
        "status": "verdict",
        "rubric": "Is the blue cube on the table?",
        "verdict": "MATCH",
    }
    module._write_vlcheck_record(newer, record)  # a later check, made by the helper
    for path in (newer, run_dir / "captures" / "room-after-move.png.vlcheck.json"):
        os.utime(path, ns=(edit + 1_000_000,) * 2)
    snapshot = run_dir / "live_scene.json"
    snapshot.write_text(json.dumps({**json.loads(snapshot.read_text()), "exported_ns": edit + 2_000_000}))
    argv = ["verify-bake", "--workflow", "my_workflow", "--snapshot", str(snapshot)]

    assert module.main([*argv, "--check", "Is the blue cube on the table?"]) == 1

    checks = {
        check["camera"]: check for check in json.loads((run_dir / "verify_bake.json").read_text())["visual_checks"]
    }
    assert checks["RoomCamera"]["live_image"] == str(newer)
    assert "live_capture_stale" not in checks["RoomCamera"]
    assert checks["Robot:head"]["live_capture_stale"] is True
    assert "bake_visual Robot:head (stale live capture: the live capture predates" in capsys.readouterr().out


def test_verify_bake_judges_staleness_by_the_edit_the_snapshot_recorded(tmp_path, monkeypatch, capsys) -> None:
    """The edit stamp is shared by every scene and session: an edit after the bake must not stale its captures."""
    module = _load_script()
    run_dir, _ = _bake_run(tmp_path, module, monkeypatch, "Is the blue cube on the table?")
    stamp = tmp_path / ".run" / "local-agent-bridge" / "live_edit.stamp"
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.touch()
    edit = stamp.stat().st_mtime_ns
    for name in ("head", "room"):
        # A capture is as fresh as the older of its image and its record (cameras as viewports, NVBug 7184853).
        for path in (run_dir / "captures" / f"{name}.png", run_dir / "captures" / f"{name}.png.vlcheck.json"):
            os.utime(path, ns=(edit + 1_000_000,) * 2)
    snapshot = run_dir / "live_scene.json"
    recorded = {"last_live_edit_ns": edit, "exported_ns": edit + 2_000_000}
    snapshot.write_text(json.dumps({**json.loads(snapshot.read_text()), **recorded}))
    # An edit in the reopened session, after the bake.
    os.utime(stamp, ns=(edit + 5_000_000_000,) * 2)
    argv = ["verify-bake", "--workflow", "my_workflow", "--snapshot", str(snapshot)]

    assert module.main([*argv, "--check", "Is the blue cube on the table?"]) == 1

    checks = json.loads((run_dir / "verify_bake.json").read_text())["visual_checks"]
    assert [check["camera"] for check in checks if check["status"] == "verdict"]
    assert not [check for check in checks if check.get("live_capture_stale")]
    assert "stale live capture" not in capsys.readouterr().out


def test_export_scene_records_the_last_live_edit(tmp_path, monkeypatch) -> None:
    module = _load_script()
    monkeypatch.setattr(module, "WORKFLOWS_ROOT", tmp_path)
    args = module.build_parser().parse_args(_export_argv(Path("/tmp/run")))
    assert '"last_live_edit_ns": 0,' in args.code_builder(args)
    stamp = tmp_path / ".run" / "local-agent-bridge" / "live_edit.stamp"
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.touch()
    assert f'"last_live_edit_ns": {stamp.stat().st_mtime_ns},' in args.code_builder(args)


def test_local_agent_export_needs_a_check_of_each_attached_camera(tmp_path, monkeypatch) -> None:
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch, snapshot=_snapshot(_g1(LIVE_HEAD)))
    run_dir = tmp_path / "runs" / "my_workflow" / "20261207_120000"
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    # A room-camera check satisfies the visual gate, but nobody looked through the G1's eyes.
    _check_capture(module, run_dir / "room.png")

    with pytest.raises(SystemExit, match=f"(?s)no visual check of a camera .*Robot:head \\({LIVE_HEAD}\\)"):
        module.main(_export_argv(run_dir))
    assert not (run_dir / "live_scene.json").exists()

    image = run_dir / "head.png"
    image.write_bytes(b"png")
    capture = ["capture-camera", "--prim-path", LIVE_HEAD, "--output-path", str(image), "--check", "Table ahead?"]
    assert module.main(capture) == 0
    sent.clear()
    assert module.main(_export_argv(run_dir)) == 0
    assert (run_dir / "live_scene.json").is_file()


def test_a_room_camera_added_after_the_head_check_does_not_void_it(tmp_path, monkeypatch) -> None:
    # NVBug 7184853, DGX Station: the agent checked the G1 head camera, set the view and added a room camera from
    # it, checked the room camera, and export-scene then refused the head camera as unchecked since the last edit.
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch, snapshot=_snapshot(_g1(LIVE_HEAD)))
    run_dir = tmp_path / "runs" / "my_workflow" / "20261207_120000"
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    state = tmp_path / ".run" / "local-agent-bridge"
    head = run_dir / "head.png"
    head.parent.mkdir(parents=True)
    head.write_bytes(b"png")
    capture = ["capture-camera", "--prim-path", LIVE_HEAD, "--output-path", str(head), "--check", "Table ahead?"]
    assert module.main(capture) == 0
    head_record = run_dir / "head.png.vlcheck.json"

    def after(record: Path, stamp: str) -> None:
        # The edit came after the check: date the check one millisecond before the stamp.
        os.utime(record, ns=((state / stamp).stat().st_mtime_ns - 1_000_000,) * 2)

    assert module.main(["set-view", "--eye", "0,5,5", "--target", "0,0,0"]) == 0
    assert module.main(["camera-from-view", "--prim-path", f"{ROOT}/RoomCamera"]) == 0
    after(head_record, "live_edit.stamp")
    assert not (state / "live_content_edit.stamp").exists()
    # The new camera is a live edit: it still needs a visual check of its own before the bake.
    sent.clear()
    with pytest.raises(SystemExit, match="only checks older than the last live edit"):
        module.main(_export_argv(run_dir))
    _check_capture(module, run_dir / "room.png")
    sent.clear()
    assert module.main(_export_argv(run_dir)) == 0
    assert (run_dir / "live_scene.json").is_file()

    # Negative control: moving the robot changes what its head camera shows, so that check is void again.
    assert module.main(["set-transform", "--prim-path", f"{ROOT}/Robot", "--position=0,2.3,0"]) == 0
    after(head_record, "live_content_edit.stamp")
    _check_capture(module, run_dir / "room-after-move.png")
    with pytest.raises(SystemExit, match=f"(?s)no visual check of a camera .*Robot:head \\({LIVE_HEAD}\\)"):
        module.main(_export_argv(run_dir))


def test_local_agent_export_needs_a_fresh_check_of_the_room_camera_too(tmp_path, monkeypatch) -> None:
    """WF-AI-078 at 9adcaa45: the robot moved after the room camera's check; only the head was checked again."""
    module = _load_script()
    room = _item("RoomCamera", **CAMERA)
    sent = _fake_checkout(tmp_path, module, monkeypatch, snapshot=_snapshot(_g1(LIVE_HEAD), room))
    run_dir = tmp_path / "runs" / "my_workflow" / "20261207_120000"
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")

    def capture(prim: str, name: str) -> Path:
        image = run_dir / name
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(name.encode())
        assert module.main(["capture-camera", "--prim-path", prim, "--output-path", str(image), "--check", "Ok?"]) == 0
        return run_dir / f"{name}.vlcheck.json"

    before = [capture(f"{ROOT}/RoomCamera", "room.png"), capture(LIVE_HEAD, "head.png")]
    sent.clear()
    assert module.main(_export_argv(run_dir)) == 0
    assert module.main(["set-transform", "--prim-path", f"{ROOT}/Robot", "--position=0,2.3,0"]) == 0
    stamp = (tmp_path / ".run/local-agent-bridge/live_content_edit.stamp").stat().st_mtime_ns
    for record in before:
        os.utime(record, ns=(stamp - 1_000_000,) * 2)
    capture(LIVE_HEAD, "head2.png")
    with pytest.raises(SystemExit, match=f"(?s)no visual check of a camera .*RoomCamera \\({ROOT}/RoomCamera\\)"):
        module.main(_export_argv(run_dir))
    capture(f"{ROOT}/RoomCamera", "room2.png")
    sent.clear()
    assert module.main(_export_argv(run_dir)) == 0


def test_a_person_adds_a_camera_without_any_agent_state(tmp_path, monkeypatch) -> None:
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    monkeypatch.delenv("I4H_LOCAL_AGENT", raising=False)
    shutil.rmtree(module._bridge_state(), ignore_errors=True)
    assert module.main(["camera-from-view", "--prim-path", f"{ROOT}/RoomCamera"]) == 0
    assert len(sent) == 1 and not module._bridge_state().exists()


def test_a_camera_aimed_again_needs_a_new_check_and_others_keep_theirs(tmp_path, monkeypatch) -> None:
    module = _load_script()
    cameras = [_item(name, **CAMERA) for name in ("RoomCamera", "SideCamera")]
    sent = _fake_checkout(tmp_path, module, monkeypatch, snapshot=_snapshot(*cameras))
    run_dir = tmp_path / "runs" / "my_workflow" / "20261207_120000"
    run_dir.mkdir(parents=True)
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    session = [111]
    monkeypatch.setattr(module, "_running_session", lambda: (session[0], "my_workflow"))

    def capture(name: str, image: str) -> None:
        (run_dir / image).write_bytes(image.encode())
        prim = f"{ROOT}/{name}"
        argv = ["capture-camera", "--prim-path", prim, "--output-path", str(run_dir / image), "--check", "Ok?"]
        assert module.main(argv) == 0

    capture("RoomCamera", "room.png")
    capture("SideCamera", "side.png")
    assert module.main(["camera-from-view", "--prim-path", f"{ROOT}/RoomCamera"]) == 0
    aimed = module._camera_edits()[f"{ROOT}/RoomCamera"]
    for image in ("room.png", "side.png"):
        for path in (run_dir / image, run_dir / f"{image}.vlcheck.json"):
            os.utime(path, ns=(aimed - 1_000_000,) * 2)
    (run_dir / "view.png").write_bytes(b"view")
    assert module.main(["capture-viewport", "--output-path", str(run_dir / "view.png"), "--check", "Ok?"]) == 0
    with pytest.raises(SystemExit) as refused:
        module.main(_export_argv(run_dir))
    assert "RoomCamera (" in str(refused.value) and "SideCamera (" not in str(refused.value)
    capture("RoomCamera", "room2.png")
    sent.clear()
    assert module.main(_export_argv(run_dir)) == 0

    # verify-bake takes no picture of an earlier session, so the export does not either
    session[0] = 222
    capture("SideCamera", "side2.png")
    with pytest.raises(SystemExit) as refused:
        module.main(_export_argv(run_dir))
    assert "RoomCamera (" in str(refused.value) and "SideCamera (" not in str(refused.value)


def test_the_missing_camera_refusal_names_the_manifest_for_an_embodiment(tmp_path, monkeypatch) -> None:
    module = _load_script()
    _fake_checkout(tmp_path, module, monkeypatch, snapshot=_snapshot(_g1(None)))

    with pytest.raises(SystemExit, match="(?s)add-known-asset.*arena/i4h_arena/scenes/manifest/my_workflow.yaml"):
        module.main(_export_argv(tmp_path))


@pytest.mark.parametrize("command", ["capture-viewport", "verify-bake"])
def test_local_agent_requires_visual_rubric_before_any_kit_operation(tmp_path, monkeypatch, command):
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    args = (
        [command, "--output-path", str(tmp_path / "image.png")]
        if command == "capture-viewport"
        else [command, "--workflow", "my_workflow", "--snapshot", str(tmp_path / "live_scene.json")]
    )
    with pytest.raises(SystemExit, match="requires --check"):
        module.main(args)
    assert not sent


def test_local_agent_rejects_malformed_visual_records_before_export(tmp_path, monkeypatch):
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    (tmp_path / "fake.png.vlcheck.json").write_text('{"status":"deferred"}')
    with pytest.raises(SystemExit, match="Capture the live scene"):
        module.main(_export_argv(tmp_path))
    assert not sent


@pytest.mark.parametrize(
    "verdict,status,expected", [("MATCH", "verdict", 0), ("MISMATCH", "verdict", 1), ("", "deferred", 1)]
)
def test_bake_success_requires_a_fresh_match_for_every_camera(tmp_path, monkeypatch, verdict, status, expected):
    module = _load_script()
    run_dir, _ = _bake_run(tmp_path, module, monkeypatch, "Is the blue cube on the table?")
    monkeypatch.setattr(
        module,
        "_compare_captures",
        lambda *args: [{"camera": "room", "status": status, "verdict": verdict, "error": ""}],
    )
    assert (
        module.main(
            [
                "verify-bake",
                "--workflow",
                "my_workflow",
                "--snapshot",
                str(run_dir / "live_scene.json"),
                "--check",
                "Same objects?",
            ]
        )
        == expected
    )
    assert json.loads((run_dir / "verify_bake.json").read_text())["verified"] is (expected == 0)


@pytest.mark.parametrize("state", ["starting", "gone", "prepared"])
def test_no_edit_reaches_a_scene_whose_start_has_not_finished(tmp_path, monkeypatch, state) -> None:
    """WF-AI-023: edits made after an interrupted start landed on running physics and could not be exported."""
    module = _load_script()
    monkeypatch.setattr(module, "WORKFLOWS_ROOT", tmp_path)
    bridge = tmp_path / ".run" / "local-agent-bridge"
    bridge.mkdir(parents=True)
    gone = subprocess.Popen(["true"])
    gone.wait()
    (bridge / "my_workflow.pid").write_text(f"{gone.pid if state == 'gone' else os.getpid()}\n")
    if state != "prepared":
        (bridge / "my_workflow.preparing").touch()
    sent: list[str] = []
    monkeypatch.setattr(module, "_send", lambda code, timeout: sent.append(code))
    argv = ["set-view", "--eye", "0,0,2", "--target", "0,0,0"]
    if state == "starting":
        with pytest.raises(SystemExit, match="nothing ran.*bridge.sh start my_workflow"):
            module.main(argv)
        assert not sent
    else:
        assert module.main(argv) == 0
        assert sent


def _reopen(root: Path, snapshot: Path, workflow: str = "my_workflow", after_s: int = 1) -> Path:
    """The pid file of a running bridge session launched ``after_s`` seconds after the snapshot was written."""
    pid_file = root / ".run" / "local-agent-bridge" / f"{workflow}.pid"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(f"{os.getpid()}\n")
    started = snapshot.stat().st_mtime_ns + after_s * 10**9
    os.utime(pid_file, ns=(started, started))
    return pid_file


def _camera_free_bake(tmp_path, module, monkeypatch):
    run_dir = tmp_path / "run"
    sent = _fake_checkout(tmp_path, module, monkeypatch, snapshot=_snapshot(_item("BlueCube")))
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    image = run_dir / "captures" / "viewport.png"
    image.parent.mkdir(parents=True)
    framing = {
        "camera": '#usda 1.0\ndef Camera "Camera" {\n float focalLength = 28\n}\n',
        "resolution": [800, 600],
        "image_sha256": hashlib.sha256(b"png").hexdigest(),
    }
    image.with_name(image.name + ".viewport.json").write_text(json.dumps(framing))
    _check_capture(module, run_dir / "captures" / "viewport.png")
    assert module.main(_export_argv(run_dir)) == 0
    _reopen(tmp_path, run_dir / "live_scene.json")
    kit = module._send

    def fake_kit(code, timeout):
        kit(code, timeout)
        if "live_export_complete" not in code:
            for path in _written_paths(code):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"png")

    monkeypatch.setattr(module, "_send", fake_kit)
    sent.clear()
    return run_dir, sent


@pytest.mark.parametrize(
    "verdict,status,exit_code", [("MATCH", "verdict", 0), ("MISMATCH", "verdict", 1), ("", "deferred", 1)]
)
def test_camera_free_bake_compares_viewports(tmp_path, monkeypatch, verdict, status, exit_code):
    module = _load_script()
    run_dir, sent = _camera_free_bake(tmp_path, module, monkeypatch)
    judged = []

    def judge(images, prompt):
        judged.append(images)
        return {"verdict": verdict, "status": status, "error": ""}

    monkeypatch.setattr(module, "_vlcheck", judge)
    assert (
        module.main(
            [
                "verify-bake",
                "--workflow",
                "my_workflow",
                "--snapshot",
                str(run_dir / "live_scene.json"),
                "--check",
                "Same blue cube?",
            ]
        )
        == exit_code
    )
    report = json.loads((run_dir / "verify_bake.json").read_text())
    assert report["bounds_passed"] is True
    assert report["passed"] is (exit_code == 0)
    assert report["visual_checks"][0]["camera"] == "viewport"
    assert judged == [[run_dir / "captures" / "viewport.png", run_dir / "verify_bake" / "viewport.png"]]
    assert len(sent) == 2  # Reopened snapshot and a fresh viewport capture; no camera needs baking.
    assert "captured_viewport=" in sent[1]
    framing = json.loads((run_dir / "captures" / "viewport.png.vlcheck.json").read_text())["viewport"]
    restored = ast.literal_eval(re.search(r"^framing = (.+)$", sent[1], re.M).group(1))
    assert restored == framing


@pytest.mark.parametrize(
    "failure",
    [
        "missing",
        "camera-only",
        "stale-record",
        "stale-image",
        "capture-failed",
        "empty-image",
        "no-framing",
        "changed-image",
        "bad-resolution",
    ],
)
def test_camera_free_bake_requires_fresh_viewport_evidence(tmp_path, monkeypatch, failure):
    module = _load_script()
    run_dir, _ = _camera_free_bake(tmp_path, module, monkeypatch)
    image = run_dir / "captures" / "viewport.png"
    record = image.with_name(image.name + ".vlcheck.json")
    snapshot = run_dir / "live_scene.json"
    live = json.loads(snapshot.read_text())
    live["last_content_edit_ns"] = image.stat().st_mtime_ns - 1_000
    snapshot.write_text(json.dumps(live))
    if failure == "missing":
        image.unlink()
    elif failure == "camera-only":
        # A valid helper check of a camera (not the viewport) cannot stand in for the viewport evidence.
        data = json.loads(record.read_text())
        data["camera"] = "/World/envs/env_0/UnsavedCamera"
        mtime = record.stat().st_mtime_ns
        module._write_vlcheck_record(image, data)
        os.utime(record, ns=(mtime, mtime))
        assert module._trusted_check(record) is not None
    elif failure.startswith("stale-"):
        old = live["last_content_edit_ns"] - 1_000
        os.utime(record if failure == "stale-record" else image, ns=(old, old))
    elif failure == "changed-image":
        image.write_bytes(b"a different unchecked frame")
    elif failure in {"no-framing", "bad-resolution"}:
        # Written through the helper, so the framing itself is what is judged (a hand-edited record is no check).
        data = json.loads(record.read_text())
        if failure == "no-framing":
            data.pop("viewport")
        else:
            data["viewport"]["resolution"] = [0, 600]
        mtime = record.stat().st_mtime_ns
        module._write_vlcheck_record(image, data)
        os.utime(record, ns=(mtime, mtime))
    else:
        kit = module._send

        def capture_fails(code, timeout):
            if "live_export_complete" in code:
                return kit(code, timeout)
            if failure == "capture-failed":
                assert json.loads((run_dir / "verify_bake.json").read_text())["visual_checks"] == "pending"
                raise subprocess.CalledProcessError(1, ["isaacsim_send.py"])
            kit(code, timeout)
            (run_dir / "verify_bake" / "viewport.png").write_bytes(b"")

        monkeypatch.setattr(module, "_send", capture_fails)
    monkeypatch.setattr(module, "_vlcheck", lambda *_: {"status": "verdict", "verdict": "MATCH", "error": ""})

    assert (
        module.main(
            [
                "verify-bake",
                "--workflow",
                "my_workflow",
                "--snapshot",
                str(snapshot),
                "--check",
                "Same blue cube?",
            ]
        )
        == 1
    )
    report = json.loads((run_dir / "verify_bake.json").read_text())
    assert not report["passed"]
    check = report["visual_checks"][0]
    if failure.startswith("stale-"):
        assert check["live_capture_stale"] is True
    elif failure in {"no-framing", "bad-resolution"}:
        assert check["status"] == "no viewport framing"
    else:
        # NVBug 7184853: a check counts only for the image bytes it judged and only as the helper wrote it, so a
        # changed image or a hand-edited record leaves no live capture (changed-image was "no viewport framing").
        assert check["status"] == (
            "no live capture" if failure in {"missing", "camera-only", "changed-image"} else "capture failed"
        )


class _Rotation:
    """Gf.Rotation for the stub stage: an axis-angle rotation, composed and read back as a quaternion."""

    def __init__(self, axis=(1.0, 0.0, 0.0), angle_deg=0.0, quat=None):
        if quat is None:
            half = math.radians(angle_deg) / 2.0
            quat = (math.cos(half), *(math.sin(half) * value for value in axis))
        self.quat = quat

    def __mul__(self, other):  # Gf: a * b applies a first, then b
        w1, x1, y1, z1 = other.quat
        w2, x2, y2, z2 = self.quat
        return _Rotation(
            quat=(
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            )
        )

    def GetQuat(self):  # noqa: N802 - pxr API
        return SimpleNamespace(GetReal=lambda: self.quat[0], GetImaginary=lambda: self.quat[1:])


def _euler_xyz(degrees) -> _Rotation:
    return _Rotation((1, 0, 0), degrees[0]) * _Rotation((0, 1, 0), degrees[1]) * _Rotation((0, 0, 1), degrees[2])


def _run_place_facing(
    code: str, *, table_bounds, robot_at, parent_at=(0.0, 0.0, 0.0), ignore_setter: bool = False
) -> dict[str, object]:
    """Run place-facing's Kit code against a stub stage: an unrotated parent, a table box and a robot."""
    applied: dict[str, object] = {}

    class Matrix:
        def __init__(self, offset):
            self.offset = tuple(offset)

        def ExtractRotationQuat(self):  # noqa: N802 - pxr API
            return SimpleNamespace(GetReal=lambda: 1.0)

        def ExtractTranslation(self):  # noqa: N802
            return self.offset

        def GetInverse(self):  # noqa: N802
            return Matrix(tuple(-value for value in self.offset))

        def Transform(self, point):  # noqa: N802
            return tuple(a + b for a, b in zip(point, self.offset, strict=False))

    class Prim:
        def __init__(self, path, offset=(0.0, 0.0, 0.0), parent=None):
            self.path, self.offset, self.parent = path, offset, parent

        def IsValid(self):  # noqa: N802
            return True

        def GetParent(self):  # noqa: N802
            return self.parent

        def GetPath(self):  # noqa: N802
            return self.path

        def GetChildren(self):  # noqa: N802 - the direction report is tested on a real stage
            return []

    parent = Prim("/World/envs/env_0", parent_at)
    prims = {
        "/World/envs/env_0/Robot": Prim("/World/envs/env_0/Robot", robot_at, parent),
        "/World/envs/env_0/SurgicalTable": Prim("/World/envs/env_0/SurgicalTable"),
    }
    low, high = table_bounds

    class XformCommonAPI:
        RotationOrderXYZ = "XYZ"

        def __init__(self, prim):
            self.prim = prim

        def SetTranslate(self, value):  # noqa: N802
            if not ignore_setter:
                applied["translate"] = tuple(value)
            return True

        def SetRotate(self, value, order):  # noqa: N802
            if not ignore_setter:
                applied["rotate"] = tuple(value)
            return True

    usd_geom = SimpleNamespace(
        Tokens=SimpleNamespace(default_="default", render="render"),
        BBoxCache=lambda *args, **kwargs: SimpleNamespace(
            ComputeWorldBound=lambda prim: SimpleNamespace(
                ComputeAlignedRange=lambda: SimpleNamespace(GetMin=lambda: low, GetMax=lambda: high)
            )
        ),
        Xformable=lambda prim: SimpleNamespace(
            ComputeLocalToWorldTransform=lambda time: Matrix(prim.offset), GetLocalTransformation=lambda time: None
        ),
        XformCommonAPI=XformCommonAPI,
        XformCache=lambda time: SimpleNamespace(GetLocalToWorldTransform=lambda prim: Matrix(prim.offset)),
    )
    stage = SimpleNamespace(GetPrimAtPath=prims.get)
    context = SimpleNamespace(
        get_stage=lambda: stage, get_selection=lambda: SimpleNamespace(set_selected_prim_paths=lambda *a: None)
    )
    stubs = {
        "omni": SimpleNamespace(usd=SimpleNamespace(get_context=lambda: context)),
        "omni.usd": SimpleNamespace(get_context=lambda: context),
        "isaacsim": SimpleNamespace(),
        "isaacsim.core": SimpleNamespace(),
        "isaacsim.core.experimental": SimpleNamespace(),
        "isaacsim.core.experimental.utils": SimpleNamespace(app=SimpleNamespace(update_app=lambda steps: None)),
        "pxr": SimpleNamespace(
            Gf=SimpleNamespace(
                Vec3d=lambda *v: tuple(v),
                Vec3f=lambda *v: tuple(v),
                Rotation=_Rotation,
                Dot=lambda a, b: sum(x * y for x, y in zip(a, b, strict=True)),
                # The measured local transform: what the setters left (the robot's start when they were ignored).
                Transform=lambda matrix: SimpleNamespace(
                    GetTranslation=lambda: applied.get("translate", robot_at),
                    GetScale=lambda: (1.0, 1.0, 1.0),
                    GetRotation=lambda: _euler_xyz(applied.get("rotate", (0.0, 0.0, 0.0))),
                ),
            ),
            Usd=SimpleNamespace(TimeCode=SimpleNamespace(Default=lambda: 0)),
            UsdGeom=usd_geom,
            UsdPhysics=SimpleNamespace(),
        ),
    }
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        exec(compile(code, "place_facing", "exec"), {})  # noqa: S102 - the code Kit would run, on stubs
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    return applied


def test_place_facing_stands_the_robot_at_the_edge_distance_facing_the_table() -> None:
    # NVBug 7184853 (WF-AI-004): the Local Agent left G1 2 m beyond the +x edge facing away from the table.
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "place-facing",
            "--prim-path",
            "/World/envs/env_0/Robot",
            "--target",
            "/World/envs/env_0/SurgicalTable",
            "--edge-distance",
            "2",
        ]
    )
    assert args.before is module._mark_live_edit

    applied = _run_place_facing(
        args.code_builder(args), table_bounds=((-0.64, -0.4, 0.0), (0.64, 0.4, 0.9)), robot_at=(2.719, 0.0, 0.0)
    )

    assert applied["translate"] == pytest.approx((2.64, 0.0, 0.0))
    assert applied["rotate"] == pytest.approx((0.0, 0.0, 180.0))


def test_a_move_the_prim_did_not_take_fails_instead_of_reporting_success() -> None:
    """WF-AI-078 at afcd077e: G1 was asked to (2.0, 0, 1.8), stayed at (1.14, 0, 1.5), and the helper said complete."""
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "place-facing",
            "--prim-path",
            "/World/envs/env_0/Robot",
            "--target",
            "/World/envs/env_0/SurgicalTable",
            "--edge-distance",
            "2",
        ]
    )
    with pytest.raises(RuntimeError, match=r"did not take the edit: measured translation"):
        _run_place_facing(
            args.code_builder(args),
            table_bounds=((-0.64, -0.4, 0.0), (0.64, 0.4, 0.9)),
            robot_at=(1.14, 0.0, 1.5),
            ignore_setter=True,
        )
    code = module.build_parser().parse_args(
        ["set-transform", "--prim-path", "/World/envs/env_0/Robot", "--position", "2,0,1.8"]
    )
    kit = code.code_builder(code)
    assert kit.index("set_local_pose(prim") < kit.index("check_local_pose(prim") < kit.index("live_edit_complete")


def test_place_facing_works_in_the_parent_frame_and_honours_a_chosen_side() -> None:
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "place-facing",
            "--prim-path",
            "/World/envs/env_0/Robot",
            "--target",
            "/World/envs/env_0/SurgicalTable",
            "--edge-distance=1.5",
            "--side=-y",
        ]
    )

    # The environment sits at x = 10 in the world; the robot keeps its base height of 0.8 m.
    applied = _run_place_facing(
        args.code_builder(args),
        table_bounds=((9.36, -0.4, 0.0), (10.64, 0.4, 0.9)),
        robot_at=(13.0, 0.0, 0.8),
        parent_at=(10.0, 0.0, 0.0),
    )

    assert applied["translate"] == pytest.approx((0.0, -1.9, 0.8))
    assert applied["rotate"] == pytest.approx((0.0, 0.0, 90.0))


def test_robot_export_rereads_joint_pose_instead_of_its_saved_marker(tmp_path, monkeypatch):
    module = _load_script()
    prims = _g1_stage(BAKED_HEAD)
    prims[1].marker["joint_positions"] = {"joint": 1.8}
    args = module.build_parser().parse_args(_export_argv(tmp_path))
    _run_export_code(args.code_builder(args), prims, monkeypatch)
    (robot,) = json.loads((tmp_path / "live_scene.json").read_text())["items"]
    assert robot["joint_positions"] == {"joint": 0.0}
    # The live export saves the measured pose the user sees.
    assert sys.modules["i4h_arena.authoring_joints"].reads == [False]


def test_verify_bake_reads_both_measured_and_configured_joints(tmp_path, monkeypatch):
    # A correct saved configuration cannot conceal a different measured pose.
    module = _load_script()
    snapshot = tmp_path / "live_scene.json"
    snapshot.write_text(json.dumps(_snapshot(_g1(BAKED_HEAD))))
    args = module.build_parser().parse_args(["verify-bake", "--workflow", "my_workflow", "--snapshot", str(snapshot)])
    _run_export_code(args.code_builder(args), _g1_stage(BAKED_HEAD), monkeypatch)
    assert sys.modules["i4h_arena.authoring_joints"].reads == [False, True]


@pytest.mark.parametrize("tolerance", ["nan", "inf", "0", "-0.1"])
def test_joint_position_tolerance_must_be_finite_and_positive(tolerance, capsys):
    module = _load_script()
    argv = ["verify-bake", "--workflow", "w", "--snapshot", "s.json", "--joint-position-tolerance", tolerance]
    with pytest.raises(SystemExit):
        module.build_parser().parse_args(argv)
    assert "finite positive number" in capsys.readouterr().err


@pytest.mark.parametrize(
    "joints, message",
    [
        ({"joint": 0.4}, "joint joint position"),
        ({"wrong_joint": 0.0}, "joint joint missing"),
        ({}, "reopened robot lacks joint_positions"),
        ({"joint": float("nan")}, "joint joint position"),
    ],
)
def test_robot_pose_difference_fails_even_with_identical_root_transforms(joints, message):
    module = _load_script()
    live, reopened = _g1(BAKED_HEAD), _g1(BAKED_HEAD)
    reopened["joint_positions"] = joints
    assert any(message in item for item in module.compare_snapshots(_snapshot(live), _snapshot(reopened)))


def test_a_reopened_robot_without_configured_joints_is_named_as_such():
    module = _load_script()
    live, reopened = _g1(BAKED_HEAD), _g1(BAKED_HEAD)
    reopened["joint_positions"] = dict(live["joint_positions"])
    reopened["configured_joint_positions"] = {}
    found = module.compare_snapshots(_snapshot(live), _snapshot(reopened), configured_joints=True)
    assert any("has no configured_joint_positions" in item for item in found)
    assert not any("lacks joint_positions" in item for item in found)


@pytest.mark.parametrize(
    "joints, says",
    [
        ({"joint": 0.0005}, "joints measured live and after reopening match (largest difference 0.000500 at joint"),
        ({"joint": 0.4}, "joints measured live and after reopening DO NOT match (largest difference 0.400000 at joint"),
        ({"joint": float("nan")}, "DO NOT match (largest difference inf at joint"),
        ({"other": 0.0}, "does not have the same measured joints"),
        ({}, "does not have the same measured joints"),
    ],
)
def test_verify_bake_says_whether_the_saved_joints_match(tmp_path, capsys, joints, says):
    module = _load_script()
    live, reopened = _g1(BAKED_HEAD), _g1(BAKED_HEAD)
    reopened["joint_positions"] = joints
    snapshot = tmp_path / "live_scene.json"
    snapshot.write_text(json.dumps(_snapshot(live)))
    (tmp_path / "reopened_scene.json").write_text(json.dumps(_snapshot(reopened)))
    args = module.build_parser().parse_args(["verify-bake", "--workflow", "my_workflow", "--snapshot", str(snapshot)])
    args.after(args)
    line, *values = (line for line in capsys.readouterr().out.splitlines() if line.startswith("bake_joints "))
    assert says in line
    if joints.keys() == {"joint"}:  # and each joint by name: saved, measured again, configured
        named = f"joint 0.0000 / {joints['joint']:.4f} / 0.0000"
        assert values == [f"bake_joints Robot, saved / measured after reopening / configured default: {named}"]


def test_robot_joint_tolerance_is_absolute_near_zero():
    module = _load_script()
    live, reopened = _g1(BAKED_HEAD), _g1(BAKED_HEAD)
    reopened["joint_positions"] = {"joint": 0.0005}
    assert module.compare_snapshots(_snapshot(live), _snapshot(reopened)) == []
    assert module.compare_snapshots(_snapshot(live), _snapshot(reopened), joint_position=0.0001)


def test_old_robot_snapshot_requires_a_fresh_joint_capture():
    module = _load_script()
    live = _g1(BAKED_HEAD)
    del live["joint_positions"]
    assert any(
        "export a fresh snapshot" in item
        for item in module.compare_snapshots(_snapshot(live), _snapshot(_g1(BAKED_HEAD)))
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("joint_positions", {"joint": 0.4}),
        ("camera_position", [1.0, 0.0, 0.0]),
        ("camera_rotation", [0.0, 0.0, 1.0, 0.0]),
        ("world_position_m", [1.0, 0.0, 0.0]),
    ],
)
def test_measured_pose_difference_fails_even_with_matching_configuration_and_vision(
    tmp_path, monkeypatch, field, value
):
    module = _load_script()
    live = _snapshot(_g1(LIVE_HEAD))
    actual = _snapshot(_g1(BAKED_HEAD))
    robot = actual["items"][0]
    robot["configured_joint_positions"] = {"joint": 0.0}
    if field.startswith("camera_"):
        key = "world_position_m" if field == "camera_position" else "world_rotation_xyzw"
        robot["attached_cameras"][0][key] = value
    else:
        robot[field] = value
    snapshot = tmp_path / "live_scene.json"
    snapshot.write_text(json.dumps(live))
    (tmp_path / "reopened_scene.json").write_text(json.dumps(actual))
    monkeypatch.setattr(
        module, "_compare_captures", lambda *a: [{"camera": "head", "status": "verdict", "verdict": "MATCH"}]
    )
    args = module.build_parser().parse_args(
        ["verify-bake", "--workflow", "my_workflow", "--snapshot", str(snapshot), "--check", "Same pose?"]
    )
    assert module._verify_bake(args) == 1
    report = json.loads((tmp_path / "verify_bake.json").read_text())
    assert report["measured_pose_mismatches"]
    assert not report["passed"]
    if field == "joint_positions":
        assert not report["configured_pose_mismatches"]


@pytest.mark.parametrize("field", ["world_position_m", "world_rotation_xyzw"])
def test_missing_or_nonfinite_camera_world_pose_cannot_pass(field):
    module = _load_script()
    live, reopened = _g1(LIVE_HEAD), _g1(BAKED_HEAD)
    camera = reopened["attached_cameras"][0]
    del camera[field]
    assert module.compare_snapshots(_snapshot(live), _snapshot(reopened))
    camera[field] = [float("nan")] * (3 if field == "world_position_m" else 4)
    assert module.compare_snapshots(_snapshot(live), _snapshot(reopened))


def test_comparison_capture_guards_execution_state_before_and_after_image(tmp_path, monkeypatch):
    module = _load_script()
    run_dir, sent = _bake_run(tmp_path, module, monkeypatch, "Same pose?")
    module.main(
        [
            "verify-bake",
            "--workflow",
            "my_workflow",
            "--snapshot",
            str(run_dir / "live_scene.json"),
            "--check",
            "Same pose?",
        ]
    )
    captures = [code for code in sent if "live_export_complete" not in code]
    assert captures
    for code in captures:
        guards = [
            node
            for node in ast.parse(code).body
            if isinstance(node, ast.If) and "authoring_execution_state" in ast.unparse(node.test)
        ]
        assert len(guards) == 2
        for guard in guards:
            compiled = compile(ast.Module(body=[guard], type_ignores=[]), "capture_guard.py", "exec", optimize=2)
            with pytest.raises(RuntimeError, match="scene advanced"):
                exec(compiled, {"authoring_execution_state": lambda **kw: {"timeline_paused": False}})


@pytest.mark.parametrize("state", [None, {"timeline_paused": False}])
def test_verification_requires_recorded_paused_state(tmp_path, state):
    module = _load_script()
    live, reopened = _snapshot(_item("Cube")), _snapshot(_item("Cube"))
    reopened["execution_state"] = state
    snapshot = tmp_path / "live_scene.json"
    snapshot.write_text(json.dumps(live))
    (tmp_path / "reopened_scene.json").write_text(json.dumps(reopened))
    args = module.build_parser().parse_args(["verify-bake", "--workflow", "my_workflow", "--snapshot", str(snapshot)])
    assert module._verify_bake(args) == 1
    assert "missing paused execution state" in (tmp_path / "verify_bake.json").read_text()


def test_set_joints_poses_a_robot_by_name_and_reads_the_measured_joints_back() -> None:
    """WF-AI-078: no helper set or read joints, so the agent improvised Kit code; set-joints and joint-state do it."""
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "set-joints",
            "--prim-path",
            "/World/envs/env_0/Robot",
            "--joint",
            "left_shoulder_pitch_joint=-1.2",
            "--joint",
            "left_elbow_joint=0.9",
        ]
    )
    assert args.joint == [("left_shoulder_pitch_joint", -1.2), ("left_elbow_joint", 0.9)]
    assert args.before is module._mark_live_edit  # a new pose voids earlier camera checks
    code = args.code_builder(args)
    compile(code, "set_joints", "exec")
    # a USD preview: Arena's forward kinematics, limits checked first and the links put back on a failed pose
    assert "pose_usd_preview_checked(prim, target)" in code
    assert "write_joint_position_to_sim_index" in code  # a robot the scene manages: Isaac Lab's joint state
    # ... then a forward pass, so its links and attached cameras follow before anything measures them (WF-AI-078
    # second save: the head camera was exported 0.5 rad off, where the previous waist yaw had left it)
    written = code.index("write_joint_position_to_sim_index")
    assert written < code.index("env.sim.forward()") < code.index("env.scene.update(0.0)")
    assert code.index("env.scene.update(0.0)") < code.index("pose_usd_preview_checked(prim, target)")
    assert code.index("env.scene.update(0.0)") < code.index("after = robot_joint_positions")
    assert "soft_joint_pos_limits" in code and "pose_usd_preview_checked" in code  # limits on both paths
    assert code.index("after = robot_joint_positions") < code.index("live_edit_complete")
    assert "did not take the joint pose" in code
    state = module.build_parser().parse_args(["joint-state", "--prim-path", "/World/envs/env_0/Robot"])
    state_code = state.code_builder(state)
    compile(state_code, "joint_state", "exec")
    assert "configured_joint_positions" in state_code and getattr(state, "before", None) is None
    for bad in ("left_elbow_joint", "=0.3", "left_elbow_joint=nan"):
        with pytest.raises(SystemExit):
            module.build_parser().parse_args(["set-joints", "--prim-path", "/World/envs/env_0/Robot", "--joint", bad])


def test_set_transform_with_one_option_writes_python_none_not_json_null() -> None:
    """WF-AI-078 (Dec-19): --position alone sent `rotate_xyz=null`, a NameError in Kit, so every move failed."""
    module = _load_script()
    args = module.build_parser().parse_args(
        ["set-transform", "--prim-path", "/World/envs/env_0/G1", "--position=0.5,-1,0"]
    )
    code = args.code_builder(args)
    compile(code, "set_transform", "exec")
    assert "null" not in code
    call = next(
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Call) and any(keyword.arg == "rotate_xyz" for keyword in node.keywords)
    )
    values = {
        keyword.arg: ast.literal_eval(keyword.value)
        for keyword in call.keywords
        if keyword.arg in ("translate", "rotate_xyz", "scale")
    }
    assert values == {"translate": [0.5, -1.0, 0.0], "rotate_xyz": None, "scale": None}


@pytest.mark.parametrize(
    "stored", ['{"kind":"asset","name":"g1","preset":"g1"}', {"kind": "asset", "preset": "g1"}, None]
)
def test_joint_commands_read_the_authoring_marker_stored_as_json(stored) -> None:
    """WF-AI-078 (Dec-19): the marker is a JSON string, and dict() on it raised ValueError in set-joints/joint-state."""
    module = _load_script()
    args = module.build_parser().parse_args(["joint-state", "--prim-path", "/World/envs/env_0/Robot"])
    code = args.code_builder(args)
    start = code.index("marker_raw = ")
    end = code.index("\n", code.index("marker = ", start))
    namespace = {"json": json, "prim": SimpleNamespace(GetCustomDataByKey=lambda key: stored)}
    exec(compile(code[start:end], "marker", "exec"), namespace)  # noqa: S102 - the generated Kit lines
    expected = json.loads(stored) if isinstance(stored, str) else dict(stored or {})
    assert namespace["marker"] == expected


def test_asset_loads_wait_longer_for_kit_and_a_timeout_says_the_outcome_is_unknown(monkeypatch, capsys) -> None:
    """WF-AI-023 (Dec-19): add-known-asset gave up after 30 s, exited 1, and Kit still added the table."""
    module = _load_script()
    waits = []
    monkeypatch.setattr(module, "_send", lambda code, timeout: waits.append(timeout))
    monkeypatch.setattr(module, "_mark_prim_added", lambda args: None)
    asset = ["add-known-asset", "--asset", "surgical_table", "--prim-path", "/World/envs/env_0/Table"]
    assert module.main(asset) == 0
    assert module.main(["--timeout", "45", *asset]) == 0
    assert waits == [module.ASSET_LOAD_TIMEOUT_S, 45.0]
    clock = iter([0.0, 200.0])
    monkeypatch.setattr(module.time, "monotonic", lambda: next(clock))

    def timed_out(code, timeout):
        raise subprocess.CalledProcessError(1, ["isaacsim_send.py"])

    monkeypatch.setattr(module, "_send", timed_out)
    with pytest.raises(subprocess.CalledProcessError):
        module.main(asset)
    err = capsys.readouterr().err
    assert "outcome is unknown" in err and "inspect --prim-path /World/envs/env_0/Table" in err


class _Viewport:
    camera_path = "/OmniverseKit_Persp"


def _run_on_usd(monkeypatch, stage, viewport, *argv: str) -> None:
    """Run the code Kit would run for one command on a real USD stage; only Kit's app and viewport are stand-ins."""
    module = _load_script()
    context = SimpleNamespace(
        get_stage=lambda: stage, get_selection=lambda: SimpleNamespace(set_selected_prim_paths=lambda *a: None)
    )
    utils = SimpleNamespace(app=SimpleNamespace(update_app=lambda steps: None))
    stubs = {
        "omni": SimpleNamespace(usd=SimpleNamespace(get_context=lambda: context)),
        "omni.usd": SimpleNamespace(get_context=lambda: context),
        "omni.kit": SimpleNamespace(),
        "omni.kit.viewport": SimpleNamespace(),
        "omni.kit.viewport.utility": SimpleNamespace(get_active_viewport=lambda: viewport),
        "isaacsim": SimpleNamespace(),
        "isaacsim.core": SimpleNamespace(),
        "isaacsim.core.experimental": SimpleNamespace(),
        "isaacsim.core.experimental.utils": utils,
    }
    for name, stub in stubs.items():
        monkeypatch.setitem(sys.modules, name, stub)
    args = module.build_parser().parse_args(list(argv))
    exec(compile(args.code_builder(args), argv[0], "exec"), {})  # noqa: S102 - the generated Kit script


CAMERA_PATH = "/World/envs/env_0/RoomCamera"


@pytest.fixture
def usd_stage():
    usd = pytest.importorskip("pxr.Usd", reason="needs USD (usd-core or Isaac Sim)")
    stage = usd.Stage.CreateInMemory()
    stage.DefinePrim("/OmniverseKit_Persp", "Camera")
    stage.DefinePrim("/World/envs/env_0", "Xform")
    return stage


def test_removing_the_camera_the_viewport_looks_through_leaves_a_working_viewport(usd_stage, monkeypatch) -> None:
    """WF-AI-023 at 1e28dcf2: capture-camera, then remove, then every capture said "active viewport has no camera"."""
    viewport = _Viewport()
    usd_stage.DefinePrim(CAMERA_PATH, "Camera")
    viewport.camera_path = CAMERA_PATH
    _run_on_usd(monkeypatch, usd_stage, viewport, "remove", "--prim-path", CAMERA_PATH)
    assert viewport.camera_path == "/OmniverseKit_Persp"
    assert not usd_stage.GetPrimAtPath(CAMERA_PATH)

    # A sibling whose name only starts the same is not the viewport's camera.
    usd_stage.DefinePrim(CAMERA_PATH + "2", "Camera")
    usd_stage.DefinePrim(CAMERA_PATH, "Camera")
    viewport.camera_path = CAMERA_PATH + "2"
    _run_on_usd(monkeypatch, usd_stage, viewport, "remove", "--prim-path", CAMERA_PATH)
    assert viewport.camera_path == CAMERA_PATH + "2"


def test_add_usd_refuses_a_file_that_does_not_load_and_keeps_the_scene(usd_stage, monkeypatch, tmp_path) -> None:
    """WF-AI-023 at 1e28dcf2: add-usd of a missing file said live_edit_complete with bounds of 3.4e38."""
    usd = pytest.importorskip("pxr.Usd")
    path = "/World/envs/env_0/Tray"
    usd_stage.DefinePrim(path, "Cube")
    add = ("add-usd", "--prim-path", path, "--usd-path")
    with pytest.raises(RuntimeError, match=r"cannot reference .*missing\.usda.*Nothing was changed"):
        _run_on_usd(monkeypatch, usd_stage, _Viewport(), *add, str(tmp_path / "missing.usda"))
    assert usd_stage.GetPrimAtPath(path).GetTypeName() == "Cube"

    # A file with no geometry is legitimate: only the reference has to compose.
    light = usd.Stage.CreateNew(str(tmp_path / "light.usda"))
    light.SetDefaultPrim(light.DefinePrim("/Light", "SphereLight"))
    light.GetRootLayer().Save()
    _run_on_usd(monkeypatch, usd_stage, _Viewport(), *add, str(tmp_path / "light.usda"))
    assert usd_stage.GetPrimAtPath(path).GetTypeName() == "Xform"
    assert usd_stage.GetPrimAtPath(path + "/Asset")


def test_a_camera_from_the_view_can_be_moved_and_turned(usd_stage, monkeypatch) -> None:
    """WF-AI-023 at 1e28dcf2: set-transform on a camera from camera-from-view failed with "no translate op"."""
    gf, usd_geom = pytest.importorskip("pxr.Gf"), pytest.importorskip("pxr.UsdGeom")
    viewport = _Viewport()
    _run_on_usd(monkeypatch, usd_stage, viewport, "camera-from-view", "--prim-path", CAMERA_PATH)
    move = ("set-transform", "--prim-path", CAMERA_PATH, "--position=1,-2,3")
    _run_on_usd(monkeypatch, usd_stage, viewport, *move, "--rotation=90,0,30")
    camera = usd_geom.Xformable(usd_stage.GetPrimAtPath(CAMERA_PATH))
    pose = gf.Transform(camera.GetLocalTransformation())
    assert tuple(pose.GetTranslation()) == pytest.approx((1, -2, 3))
    # X by 90 degrees points the camera's -Z along +Y; Z by 30 then turns it towards -X.
    assert tuple(pose.GetRotation().TransformDir(gf.Vec3d(0, 0, -1))) == pytest.approx((-0.5, 0.8660254, 0))


def test_an_edit_says_how_far_a_robot_is_turned_from_each_asset(usd_stage, monkeypatch, capsys) -> None:
    """WF-AI-004 at a32877b6: a G1 moved across the table kept its yaw, looked away, and was baked as facing it."""
    usd_physics = pytest.importorskip("pxr.UsdPhysics")
    robot, table = "/World/envs/env_0/Robot", "/World/envs/env_0/SurgicalTable"
    usd_stage.DefinePrim(robot, "Xform")
    usd_physics.ArticulationRootAPI.Apply(usd_stage.DefinePrim(f"{robot}/Asset/pelvis", "Xform"))
    usd_stage.DefinePrim(table, "Xform")
    usd_stage.DefinePrim(f"{table}/Asset", "Cube")
    usd_stage.DefinePrim("/World/envs/env_0/RoomCamera", "Camera")

    def said(*argv: str) -> list[str]:
        _run_on_usd(monkeypatch, usd_stage, _Viewport(), *argv)
        return [line for line in capsys.readouterr().out.splitlines() if line.startswith("robot_facing")]

    move = ("set-transform", "--prim-path", robot)
    line = f"robot_facing prim={robot} asset={table} off_deg="
    assert said(*move, "--position=2.64,0,0.5") == [line + "180.0: --rotation 0,0,180.0 faces its centre"]
    assert said(*move, "--rotation=0,0,180") == [line + "0.0: --rotation 0,0,180.0 faces its centre"]
    assert said(*move, "--position=0,-3,0.5", "--rotation=0,0,45") == [
        line + "45.0: --rotation 0,0,90.0 faces its centre"
    ]
    # Moving the asset turns the robot away from it as well; what the edit needs is measured at that time.
    assert said("set-transform", "--prim-path", table, "--position=3,-3,0") == [
        line + "45.0: --rotation 0,0,0.0 faces its centre"
    ]
    # The rotation to use is the one in the parent's frame.
    usd_geom = pytest.importorskip("pxr.UsdGeom")
    usd_geom.XformCommonAPI(usd_stage.GetPrimAtPath("/World/envs/env_0")).SetRotate((0, 0, 90))
    assert said(*move, "--rotation=0,0,0") == [line + "0.0: --rotation 0,0,0.0 faces its centre"]
    # Nothing to say without a robot, and nothing that stops the edit of a prim right under the root.
    usd_stage.RemovePrim(robot)
    assert said("set-transform", "--prim-path", table, "--position=1,0,0") == []
    assert said("set-transform", "--prim-path", "/OmniverseKit_Persp", "--position=1,0,0") == []


def test_a_rotated_robot_reports_whether_it_still_stands(usd_stage, monkeypatch, capsys) -> None:
    """WF-AI-004 at caf51fee: --rotation 0,-90,0 laid the G1 on the floor and the agent reported it upright."""
    usd_physics = pytest.importorskip("pxr.UsdPhysics")
    robot = "/World/envs/env_0/Robot"
    usd_stage.DefinePrim(robot, "Xform")
    usd_physics.ArticulationRootAPI.Apply(usd_stage.DefinePrim(f"{robot}/Asset/pelvis", "Xform"))
    turn = ("set-transform", "--prim-path", robot, "--position=0,2.4,0.8")
    before = usd_stage.GetRootLayer().ExportToString()
    for lying in ("0,-90,0", "0,180,0", "45,0,0"):
        with pytest.raises(RuntimeError, match=r"would not stand.*Nothing was changed.*--tilted"):
            _run_on_usd(monkeypatch, usd_stage, _Viewport(), *turn, f"--rotation={lying}")
    assert usd_stage.GetRootLayer().ExportToString() == before
    _run_on_usd(monkeypatch, usd_stage, _Viewport(), *turn, "--rotation=0,-90,0", "--tilted")
    lying = capsys.readouterr().out
    assert f"robot_tilt prim={robot} tilt_deg=90.0 not upright" in lying
    assert "--rotation is roll,pitch,yaw" in lying
    _run_on_usd(monkeypatch, usd_stage, _Viewport(), *turn, "--rotation=0,0,-90")
    assert f"robot_tilt prim={robot} tilt_deg=0.0 upright\n" in capsys.readouterr().out

    # Only a rotated robot is measured.
    _run_on_usd(monkeypatch, usd_stage, _Viewport(), *turn)
    usd_stage.DefinePrim("/World/envs/env_0/Tray", "Xform")
    _run_on_usd(
        monkeypatch,
        usd_stage,
        _Viewport(),
        "set-transform",
        "--prim-path",
        "/World/envs/env_0/Tray",
        "--rotation=0,90,0",
    )
    assert "robot_tilt" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("given", "degrees"),
    [
        ("0,0,1.5708", "0,0,90"),
        ("0,0,-1.57", "0,0,-90"),
        ("0,0,3.14159", "0,0,180"),
        ("0,0.7854,1.0472", "0,45,60"),
        ("0,0,90", None),
        ("0,0,1.5", None),
        ("0,0,0", None),
        ("0,0,2", None),
        ("0,1.5708,90", None),
        ("0,0,0.001", None),
        ("0,0,12.5664", None),
        ("0,0,1.57deg", None),
    ],
)
def test_a_rotation_in_radians_is_refused_with_its_degrees(capsys, given, degrees) -> None:
    """WF-AI-004 at 01dd853e: --rotation=0,0,1.5708 was taken as 1.6 degrees and the G1 looked away from the table."""
    module = _load_script()
    argv = ["set-transform", "--prim-path", "/World/envs/env_0/Robot", f"--rotation={given}"]
    if degrees is None:
        parsed = module.build_parser().parse_args(argv).rotation
        assert parsed == tuple(float(value) for value in given.removesuffix("deg").split(","))
        return
    with pytest.raises(SystemExit):
        module.build_parser().parse_args(argv)
    assert f"looks like radians, and this option takes degrees: use {degrees}" in capsys.readouterr().err


def test_a_negative_rotation_may_say_degrees(tmp_path, monkeypatch) -> None:
    """As its own argument: argparse takes "-1.57,0,0deg" for an option unless it is joined to --rotation."""
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    module.main(["set-transform", "--prim-path", "/World/envs/env_0/Table", "--rotation", "-1.57,0,0deg"])
    assert len(sent) == 1


@pytest.mark.parametrize("command", ["capture-camera", "capture-viewport"])
@pytest.mark.parametrize("written", ["at once", "late", "jpeg", "cut off", "never"])
def test_a_capture_does_not_show_the_selection_outline(
    usd_stage, monkeypatch, tmp_path, capsys, command, written
) -> None:
    """WF-AI-078 at 9c256478: the outline of the edited robot was in the live image only, so equal scenes mismatched."""
    module = _load_script()
    usd_stage.DefinePrim(CAMERA_PATH, "Camera")
    image, robot, seen = tmp_path / "view.png", "/World/envs/env_0/Robot", []
    selected = [robot]
    image.write_bytes(b"the picture of an earlier capture")
    pending = []
    picture = bytes.fromhex("89504e470d0a1a0a") + b"pixels" * 20 + bytes.fromhex("0000000049454e44ae426082")
    if written == "jpeg":
        picture = bytes.fromhex("ffd8ffe000104a46") + b"pixels" * 20 + bytes.fromhex("ffd9")

    class Selection:
        def get_selected_prim_paths(self):
            return list(selected)

        def set_selected_prim_paths(self, paths, _expand):
            selected[:] = paths

    class Viewport(_Viewport):
        camera_path, resolution, fill_frame = CAMERA_PATH, (64, 48), False

        def schedule_capture(self, capture):
            seen.append(list(selected))
            assert capture != str(image)  # a file that comes too late must not pass for the next capture's
            if written == "at once":
                Path(capture).write_bytes(picture)
            elif written == "cut off":
                Path(capture).write_bytes(picture[:-20])
            elif written != "never":  # WF-AI-023 at 783e15de: after the 20 updates; and in pieces, with a pause
                part = lambda size: lambda: Path(capture).write_bytes(picture[:size])  # noqa: E731
                zeros = lambda: Path(capture).write_bytes(bytes(len(picture)))  # noqa: E731 - room made for it
                pending.extend([lambda: None, zeros, lambda: None, part(30), lambda: None, lambda: None, part(None)])

    context = SimpleNamespace(get_stage=lambda: usd_stage, get_selection=Selection)
    updates = []

    def update_app(steps):
        updates.append(list(selected))
        if steps == 1 and pending:
            pending.pop(0)()

    app = SimpleNamespace(update_app=update_app)
    for name, stub in {
        "omni": SimpleNamespace(usd=SimpleNamespace(get_context=lambda: context)),
        "omni.usd": SimpleNamespace(get_context=lambda: context),
        "omni.kit": SimpleNamespace(),
        "omni.kit.viewport": SimpleNamespace(),
        "omni.kit.viewport.utility": SimpleNamespace(get_active_viewport=Viewport),
        "omni.kit.widget": SimpleNamespace(),
        "omni.kit.widget.viewport": SimpleNamespace(),
        "omni.kit.widget.viewport.capture": SimpleNamespace(FileCapture=lambda path: path),
        "isaacsim": SimpleNamespace(),
        "isaacsim.core": SimpleNamespace(),
        "isaacsim.core.experimental": SimpleNamespace(),
        "isaacsim.core.experimental.utils": SimpleNamespace(app=app),
    }.items():
        monkeypatch.setitem(sys.modules, name, stub)
    argv = ["--timeout", "2", command, "--output-path", str(image)] + (
        ["--prim-path", CAMERA_PATH] if command == "capture-camera" else []
    )
    args = module.build_parser().parse_args(argv)
    code = compile(args.code_builder(args), command, "exec")
    if written not in ("cut off", "never"):
        exec(code, {})  # noqa: S102 - the generated Kit script
        assert image.read_bytes() == picture
        # only a picture of the editor's own view is no picture of a scene camera
        assert "It is not in the scene" not in capsys.readouterr().out
        if command == "capture-viewport":
            usd_stage.DefinePrim("/OmniverseKit_Persp", "Camera")
            Viewport.camera_path = "/OmniverseKit_Persp"
            pending.clear()
            seen.clear()
            exec(code, {})  # noqa: S102 - the generated Kit script
            assert "It is not in the scene and is not saved" in capsys.readouterr().out
            Viewport.camera_path = CAMERA_PATH
    else:
        with pytest.raises(RuntimeError, match="did not create a complete picture within 1.2 s"):
            exec(code, {})  # noqa: S102 - the generated Kit script
        assert image.read_bytes() == b"the picture of an earlier capture"
    assert seen == [[]] and updates and not any(updates)
    assert selected == [robot]
    usd_stage.RemovePrim(CAMERA_PATH)
    with pytest.raises(RuntimeError, match="camera"):
        exec(code, {})  # noqa: S102 - the generated Kit script
    assert selected == [robot]


@pytest.mark.parametrize(
    ("prim", "verdict", "aims"),
    [
        ("/World/envs/env_0/RoomCamera", "NO, only the floor.", True),
        ("/World/envs/env_0/RoomCamera", "YES, a table.", False),
        ("/World/envs/env_0/Robot/head_link/RobotHeadCam", "NO, only the floor.", False),
    ],
)
def test_a_check_says_how_to_aim_a_camera(tmp_path, monkeypatch, capsys, prim, verdict, aims) -> None:
    """WF-AI-078 at 783e15de: four captures missed the scene, then the agent removed the camera it was asked for."""
    module = _load_script()
    image = tmp_path / "view.png"
    image.write_bytes(b"png")
    monkeypatch.setattr(module, "_vlcheck", lambda *a: {"status": "verdict", "verdict": verdict, "error": ""})
    argv = ["capture-camera", "--output-path", str(image), "--check", "A table?", "--prim-path", prim]
    assert module._visual_check(module.build_parser().parse_args(argv)) == 0
    said = capsys.readouterr().out
    assert (f"To aim {prim}: set-view --eye <x,y,z> --target <x,y,z>" in said) is aims
    assert ("Repeat the --alias, size and lens options" in said) is aims
    # A robot's own camera cannot show itself: after two such NOs the agent undid the pose it was asked for.
    assert ("cannot show its own head or camera" in said) is ("/Robot/" in prim and verdict.startswith("NO"))


def test_a_refused_edit_leaves_the_scene_without_unsaved_edits(tmp_path, monkeypatch) -> None:
    """The refusal of a tilted robot had already marked the scene as edited, so a clean stop was refused."""
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    add = ["add-known-asset", "--asset", "g1", "--prim-path", "/World/envs/env_0/Robot"]
    with pytest.raises(ValueError, match="would not stand"):
        module.main([*add, "--rotation=0,180,0"])
    assert not sent and not module._live_edit_stamp().exists() and not module._content_edit_stamp().exists()
    module.main(add)
    assert sent and module._live_edit_stamp().exists()


def test_a_start_marker_of_a_launcher_whose_pid_was_reused_blocks_nothing(tmp_path, monkeypatch) -> None:
    module = _load_script()
    sent = _fake_checkout(tmp_path, module, monkeypatch)
    state = module._bridge_state()
    state.mkdir(parents=True, exist_ok=True)
    (state / "w.preparing").touch()
    (state / "w.pid").write_text(f"{os.getpid()}\n")
    inspect = ["inspect", "--prim-path", "/World"]
    own = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]
    for start, ready in ((own, False), ("1", True)):
        (state / "w.pid-start").write_text(f"{start}\n")
        # verify-bake and the captures ask which session runs: not a process that got the launcher's PID later
        assert (module._session_started(state / "w.pid") is None) is ready
        if ready:
            module.main(inspect)
        else:
            with pytest.raises(SystemExit, match="is not ready"):
                module.main(inspect)
    assert len(sent) == 1


def test_a_robot_is_not_added_upside_down_unless_asked() -> None:
    """WF-AI-004 at 33df4e24: a G1 stood on its head was reported and baked."""
    module = _load_script()
    add = ["add-known-asset", "--asset", "g1", "--prim-path", "/World/envs/env_0/Robot"]
    for rotation, stands in (("0,180,0", False), ("0,0,180", True), ("10,0,90", True)):
        for extra in ([], ["--tilted"]):
            args = module.build_parser().parse_args([*add, f"--rotation={rotation}", *extra])
            if stands or extra:
                assert args.code_builder(args)
            else:
                with pytest.raises(ValueError, match="would not stand.*Nothing was added"):
                    args.code_builder(args)


def test_a_camera_command_on_no_camera_says_how_to_make_one(usd_stage, monkeypatch) -> None:
    usd_stage.DefinePrim("/World/envs/env_0/Mesh", "Xform")
    for path, found in ((CAMERA_PATH, "missing camera prim"), ("/World/envs/env_0/Mesh", "it is a Xform")):
        with pytest.raises(RuntimeError, match=rf"{found}.*set-view.*camera-from-view --prim-path {path}"):
            _run_on_usd(monkeypatch, usd_stage, _Viewport(), "activate-camera", "--prim-path", path)

    # WF-AI-078 at 3d23a15b: a reopened scene has the head camera under another path than the live add gave it.
    head = "/World/envs/env_0/Robot/head_link/RobotHeadCam"
    usd_stage.DefinePrim(head, "Camera")
    with pytest.raises(RuntimeError, match=rf"This scene's cameras: {head}\. To create"):
        _run_on_usd(
            monkeypatch,
            usd_stage,
            _Viewport(),
            "activate-camera",
            "--prim-path",
            "/World/envs/env_0/Robot/Asset/head_link/RobotHeadCam",
        )

    # Replacing the camera the viewport looks through would read the camera after removing it.
    viewport = _Viewport()
    usd_stage.DefinePrim(CAMERA_PATH, "Camera")
    viewport.camera_path = CAMERA_PATH
    with pytest.raises(RuntimeError, match=r"looking through .*set-view.*Nothing was changed"):
        _run_on_usd(monkeypatch, usd_stage, viewport, "camera-from-view", "--prim-path", CAMERA_PATH)
    assert usd_stage.GetPrimAtPath(CAMERA_PATH)


@pytest.mark.parametrize(("verdict", "explained"), [("NO, there is no room.", True), ("YES, a table.", False)])
def test_a_no_verdict_is_explained_as_a_finding(tmp_path, monkeypatch, capsys, verdict, explained) -> None:
    """WF-AI-023 at 1e28dcf2: after a NO the agent re-framed the camera until the run ended, and never baked."""
    module = _load_script()
    _fake_checkout(tmp_path, module, monkeypatch)
    image = tmp_path / "run" / "room.png"
    image.parent.mkdir()
    image.write_bytes(b"png")
    monkeypatch.setattr(module, "_vlcheck", lambda *a: {"status": "verdict", "verdict": verdict, "error": ""})
    assert module.main(["capture-viewport", "--output-path", str(image), "--check", "Is a room visible?"]) == 0
    assert ("needs a recorded check, not a YES" in capsys.readouterr().out) is explained


@pytest.mark.parametrize(
    "reply, verdict",
    [
        ("MATCH", "MATCH"),
        ("MISMATCH", "MISMATCH"),
        ("Both show a table.\nVERDICT: MATCH", "MATCH"),
        ("Both show a table.\n\n**Verdict: MISMATCH**", "MISMATCH"),
        ("MATCH. Both images show the same table.", "MATCH"),
        ("MISMATCH: the cube is missing in image 2.", "MISMATCH"),
        ("The cube moved. MISMATCH.", "MISMATCH"),
        ("The images do not MATCH.", None),
        ("I cannot determine a MATCH.", None),
        ("MATCH cannot be determined.", None),
        ("It is either MATCH or MISMATCH.", None),
        ("VERDICT: MATCH\nVERDICT: MISMATCH", None),
        ("MATCH.\nVERDICT: MISMATCH \u2014 the cube is gone.", None),
        ("MATCH.\nVERDICT: Mismatch \u2014 the cube is gone.", None),
        ("MATCH.\nOn closer inspection, the cube is missing.\nVERDICT: NO MATCH", None),
        ("MATCH.\nVERDICT: the cube is missing", None),
        ("MATCH: Both images show a table.\nThe cube is missing in image 2, so the images don't match.", None),
        ("Nothing is missing and there is no difference.\nVERDICT: MATCH", "MATCH"),
        ("Both images show the same objects. Only the second image is brighter.\nVERDICT: MATCH", "MATCH"),
        ("The cube is visible only in image 1.\nVERDICT: MATCH", None),
        ("There are no missing objects.\nVERDICT: MATCH", "MATCH"),
        ("MATCH: Both images show a table.\nOnly image 1 shows the cube.", None),
        ("There is no visible mismatch.\nVERDICT: MATCH", "MATCH"),
        ("The images look alike.", None),
    ],
)
def test_a_pair_is_judged_only_by_a_verdict_of_its_own(reply, verdict) -> None:
    """NVBug 7184853: "The images do not MATCH." passed verify-bake because it holds the word."""
    module = _load_script()
    assert module.compared_verdict(reply) == verdict
    status = module._answer_status({"status": "verdict", "verdict": reply, "error": ""}, paired=True)["status"]
    assert status == ("verdict" if verdict else "unverified")


def test_a_reopened_session_is_recognized_whatever_its_name_or_the_snapshot_copy(tmp_path, monkeypatch) -> None:
    module = _load_script()
    monkeypatch.setattr(module, "WORKFLOWS_ROOT", tmp_path)
    snapshot = tmp_path / "live_scene.json"
    snapshot.write_text(json.dumps(_snapshot(_item("BlueCube"))))
    # started as locomanip_push_cart, exported and verified as its scene id
    pid_file = _reopen(tmp_path, snapshot, "locomanip_push_cart", after_s=-1)
    with pytest.raises(SystemExit, match="has not been reopened"):
        module._require_reopened_session("g1_cart", snapshot)
    started = pid_file.stat().st_mtime_ns
    # a copy made after the reopen is newer than the session; the export it holds is not
    snapshot.write_text(json.dumps({**_snapshot(_item("BlueCube")), "exported_ns": started - 1}))
    os.utime(snapshot, ns=(started + 10**9, started + 10**9))
    module._require_reopened_session("g1_cart", snapshot)
    recorded = json.loads(snapshot.read_text())
    snapshot.write_text(json.dumps({**recorded, "session_scene": "locomanip_push_cart"}))
    module._require_reopened_session("g1_cart", snapshot)
    # another scene's session could hold the same objects
    snapshot.write_text(json.dumps({**recorded, "session_scene": "clinic_walk"}))
    with pytest.raises(SystemExit, match="the running session is locomanip_push_cart, not g1_cart"):
        module._require_reopened_session("g1_cart", snapshot)
    pid_file.unlink()
    module._require_reopened_session("g1_cart", snapshot)  # a person's own session
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    with pytest.raises(SystemExit, match="no reopened scene to verify"):
        module._require_reopened_session("g1_cart", snapshot)


def test_a_capture_of_the_reopened_scene_is_not_the_live_side(tmp_path, monkeypatch) -> None:
    module = _load_script()
    images = [(100, None, Path("live.png")), (300, None, Path("reopened.png"))]
    monkeypatch.setattr(module, "_capture_checks", lambda run_dir: images)
    assert module._live_capture(tmp_path, None, 50) == (Path("reopened.png"), False)
    assert module._live_capture(tmp_path, None, 50, exported=200) == (Path("live.png"), False)
    assert module._live_capture(tmp_path, None, 50, exported=90) == (None, False)
    # a check made after the export counts only in the session that exported, not in a first reopened one
    sessions = {"live.png": 7, "reopened.png": 250}
    # and one made before the export in an earlier session shows a scene that was not exported
    monkeypatch.setattr(module, "_capture_session", lambda image: sessions[image.name])
    assert module._live_capture(tmp_path, None, 50, exported=90, session=7) == (Path("live.png"), False)
    assert module._live_capture(tmp_path, None, 50, exported=400, session=390) == (None, False)


def test_a_local_agent_export_leaves_a_receipt_of_what_it_wrote(tmp_path, monkeypatch) -> None:
    module = _load_script()
    run_dir, _ = _camera_free_bake(tmp_path, module, monkeypatch)
    receipt = json.loads((tmp_path / ".run/local-agent-bridge/my_workflow.export").read_text())
    snapshot = run_dir / "live_scene.json"
    assert receipt == {"snapshot": str(snapshot), "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest()}


class _Robot:
    """A scene-managed articulation whose root pose the test reads back."""

    def __init__(self, torch, obeys: bool = True) -> None:
        self.cfg = SimpleNamespace(prim_path="/World/envs/env_.*/Robot")
        self.data = SimpleNamespace(root_link_pose_w=torch.tensor([[0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0]]))
        self.obeys = obeys

    def write_root_link_pose_to_sim_index(self, *, root_pose, env_ids) -> None:
        if self.obeys:
            self.data.root_link_pose_w[env_ids] = root_pose


@pytest.fixture
def managed_robot(monkeypatch):
    torch = pytest.importorskip("torch")
    usd, usd_geom = pytest.importorskip("pxr.Usd"), pytest.importorskip("pxr.UsdGeom")
    from i4h_arena import authoring_joints

    stage = usd.Stage.CreateInMemory()
    for path in (
        "/World",
        "/World/envs",
        "/World/envs/env_0",
        "/World/envs/env_0/Robot",
        "/World/envs/env_0/Robot/head",
    ):
        usd_geom.Xform.Define(stage, path)
    robot, calls = _Robot(torch), []
    scene = SimpleNamespace(
        articulations={"robot": robot}, env_prim_paths=["/World/envs/env_0"], update=lambda dt: calls.append("update")
    )
    env = SimpleNamespace(scene=scene, sim=SimpleNamespace(forward=lambda: calls.append("forward")))
    monkeypatch.setattr(authoring_joints, "draw_managed_robots", lambda _env: calls.append("draw"))
    kit_app = ModuleType("omni.kit.app")
    kit_app.get_app = lambda: SimpleNamespace(update=lambda: calls.append("app update"))
    kit = ModuleType("omni.kit")
    kit.app = kit_app
    omni = sys.modules.get("omni") or ModuleType("omni")
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setattr(omni, "kit", kit, raising=False)
    monkeypatch.setitem(sys.modules, "omni.kit", kit)
    monkeypatch.setitem(sys.modules, "omni.kit.app", kit_app)
    live = ModuleType("i4h_arena.ui.live")
    live.current_env = lambda: env
    monkeypatch.setitem(sys.modules, "i4h_arena.ui.live", live)
    tensors = ModuleType("i4h_arena.tensor_utils")
    tensors.to_torch = lambda value: value
    monkeypatch.setitem(sys.modules, "i4h_arena.tensor_utils", tensors)
    return authoring_joints, stage, robot, calls


def test_moving_a_managed_robot_moves_it_in_the_simulator_too(managed_robot) -> None:
    """NVBug 7184853: set-transform moved the USD root only; the links and the head camera kept the old pose."""
    joints, stage, robot, calls = managed_robot
    from pxr import Gf, UsdGeom

    prim = stage.GetPrimAtPath("/World/envs/env_0/Robot")
    UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(1.0, 2.0, 0.8))
    UsdGeom.XformCommonAPI(prim).SetRotate(Gf.Vec3f(0, 0, 90))
    assert joints.sync_managed_root(prim) is True
    measured = robot.data.root_link_pose_w[0].tolist()
    assert measured == pytest.approx([1.0, 2.0, 0.8, 0.0, 0.0, 0.7071068, 0.7071068], abs=1e-5)
    # The renderer takes the moved root first: links drawn before that were carried along and stood twice as far away.
    assert calls == ["app update", "forward", "update", "draw"]
    assert joints.sync_managed_root(stage.GetPrimAtPath("/World/envs/env_0")) is False
    robot.obeys = False
    UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(3.0, 2.0, 0.8))
    with pytest.raises(RuntimeError, match="did not take the pose"):
        joints.sync_managed_root(prim)


def test_a_robot_the_scene_simulates_is_not_added_again(managed_robot, monkeypatch) -> None:
    """WF-AI-078 at 3d23a15b: after it, each set-joints failed with "Failed to set DOF positions in backend"."""
    _, stage, _, _ = managed_robot
    robot = "/World/envs/env_0/Robot"
    add = ("add-known-asset", "--asset", "g1", "--prim-path", robot)
    with pytest.raises(RuntimeError, match=r"simulates a robot at.*Nothing was changed.*set-joints"):
        _run_on_usd(monkeypatch, stage, _Viewport(), *add)
    assert stage.GetPrimAtPath(robot + "/head")
    cube = ("add-cube", "--prim-path", robot, "--size", "0.1")
    with pytest.raises(RuntimeError, match="simulates a robot at"):
        _run_on_usd(monkeypatch, stage, _Viewport(), *cube)
    with pytest.raises(RuntimeError, match="simulates a robot at"):
        _run_on_usd(monkeypatch, stage, _Viewport(), "camera-from-view", "--prim-path", robot)
    assert stage.GetPrimAtPath(robot + "/head")
    # The session simulates it also once its prim is gone.
    stage.RemovePrim(robot)
    with pytest.raises(RuntimeError, match=r"simulates a robot at.*stop and reopen"):
        _run_on_usd(monkeypatch, stage, _Viewport(), *add)
    _run_on_usd(monkeypatch, stage, _Viewport(), *cube[:2], "/World/envs/env_0/Box", *cube[3:])
    assert stage.GetPrimAtPath("/World/envs/env_0/Box")


def test_a_moved_part_of_an_asset_is_named_before_a_bake_drops_it(managed_robot) -> None:
    """NVBug 7184853: a moved head camera was exported, then dropped by the apply."""
    joints, stage, _, _ = managed_robot
    head = stage.GetPrimAtPath("/World/envs/env_0/Robot/head")
    assert joints.mark_unsaved_part(stage.GetPrimAtPath("/World/envs/env_0/Robot")) is None
    assert joints.unsaved_parts(stage) == []
    assert joints.mark_unsaved_part(head) == "/World/envs/env_0/Robot"
    assert joints.unsaved_parts(stage) == ["/World/envs/env_0/Robot/head"]
