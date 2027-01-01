# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""run.sh and stop.sh: workflow declarations, the commands they compose, and stopping."""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("i4h_run_workflow", ROOT / "scripts" / "run_workflow.py")
run_workflow = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = run_workflow
SPEC.loader.exec_module(run_workflow)

WORKFLOWS = run_workflow.load_workflows()


@pytest.fixture(autouse=True)
def isolated_numerical_identity(monkeypatch):
    # Command/provenance unit tests run in CPU CI without an Arena installation.
    # Tests of lookup failures and revision mismatches override this collaborator.
    lookup = run_workflow.installed_numerical_revision
    monkeypatch.setattr(run_workflow, "installed_numerical_revision", lambda: "unit-test-numerical-revision")
    monkeypatch.setattr(run_workflow, "installed_workflows_source", lambda: "a" * 64)
    return lookup


def _plan(*argv: str):
    return run_workflow.plan(list(argv))


def _schema2_recording(path, sensor_settings=None):
    """Minimal complete launch metadata for tests of supported replay options."""
    import hashlib

    import h5py
    import numpy as np

    from i4h_common.catheter_backend import CONTINUATION_SCHEMA

    with h5py.File(path, "a") as file:
        group = file["data"]
        group.require_group("demo_0").require_dataset("actions", shape=(1, 1), dtype="f4")
        data = json.loads(group.attrs.get("env_args", "{}"))
        data.update(catheter_backend="numerical", continuation_schema_version=CONTINUATION_SCHEMA)
        data.setdefault("numerical_sim_revision", run_workflow.installed_numerical_revision())
        data.setdefault("workflows_source_sha256", run_workflow.installed_workflows_source())
        group.attrs["env_args"] = json.dumps(data)
        patient = data.get("patient_twin")
        config = dict(
            num_envs=1,
            env_anatomies=None,
            patient_twin_manifest=patient,
            patient_twin_sha256=(
                data.get("patient_twin_sha256") or hashlib.sha256(Path(patient).read_bytes()).hexdigest()
            )
            if patient
            else None,
        )
        if sensor_settings is not None:
            config["fluoroscopy_settings"] = sensor_settings
        key = "demo_0/initial_state/navigation/host/episode_configuration"
        if key in group:
            del group[key]
        group.create_dataset(key, data=np.frombuffer(json.dumps(config).encode(), np.uint8)[None])


def _replay_data(handle):
    """A minimal Isaac Lab recording; tests may replace its provenance metadata."""
    data = handle.create_group("data")
    data.attrs["env_args"] = json.dumps({"env_name": ""})
    data.create_group("demo_0").create_dataset("actions", data=[[0.0]])
    return data


def _recording(path):
    import h5py

    with h5py.File(path, "w") as handle:
        _replay_data(handle)


def _served_tasks(stack: str) -> set[str]:
    tree = ast.parse((ROOT / "tasks" / stack / "i4h_tasks" / stack / "serve.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "TASKS" for t in node.targets):
            return set(ast.literal_eval(node.value))
    raise AssertionError(f"{stack}/serve.py declares no TASKS")


def test_every_specialty_has_workflows() -> None:
    specialties = {workflow.specialty for workflow in WORKFLOWS.values()}
    assert specialties == {
        "laparoscopic-robotics",
        "ultrasound-robotics",
        "endoluminal-robotics",
        "hospital-automation-robotics",
    }


@pytest.mark.parametrize("name", sorted(WORKFLOWS))
def test_a_declaration_names_what_exists(name: str) -> None:
    workflow = WORKFLOWS[name]
    assert (run_workflow.SCENE_MANIFESTS / f"{workflow.scene}.yaml").is_file()
    # run.sh passes the declared presets, so launcher arguments carrying them would pass two.
    assert "--presets" not in workflow.launcher_args, f"{name}: declare presets: [...] instead"
    scene_sources = "".join(path.read_text() for path in (ROOT / "arena" / "i4h_arena" / "scenes").glob("*.py"))
    for mode, spec in workflow.modes.items():
        run_workflow._check_mode(workflow, mode, spec)
        policy = spec.get("policy", "")
        if policy.startswith("i4h_arena."):
            module, _, cls = policy.rpartition(".")
            source = ROOT / "arena" / Path(*module.split(".")).with_suffix(".py")
            assert f"class {cls}(" in source.read_text(), f"{name} {mode}: no {policy}"
        if "server" in spec:
            stack, task = spec["server"]["stack"], spec["server"]["task"]
            assert task in _served_tasks(stack), (
                f"{name} {mode}: add {task!r} to TASKS in tasks/{stack}/i4h_tasks/{stack}/serve.py and its manifest "
                "beside the others there, or remove the mode"
            )
            serve = ROOT / "tasks" / spec["server"]["stack"] / "i4h_tasks" / spec["server"]["stack"] / "serve.py"
            assert '"--host"' in serve.read_text(), f"{name} {mode}: run.sh binds the server with --host"
        for device in spec.get("devices", []):
            assert f'"{device}"' in scene_sources, f"{name}: no scene declares teleop device {device!r}"


def _declare(root: Path, specialty: str, name: str, text: str) -> Path:
    path = root / specialty / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@pytest.mark.parametrize(
    "text,message",
    [
        ("scene: [\n", r"broken\.yaml: invalid YAML at line \d+$"),
        ("description: x\n", r"broken\.yaml: declares no scene$"),
        ("- a\n", r"broken\.yaml: declares no scene$"),
        # WF-AI-004 at 32efe7cd (NVBug 7184853): the agent listed the mode names, then left the policy out
        (
            "scene: x\nmodes:\n  - rule-based\n",
            r"broken\.yaml: modes: maps each mode .* no list.*\nmodes:\n  rule-based:\n    policy: ",
        ),
        ("scene: x\nmodes:\n  policy: a.B\n", r"broken\.yaml: the settings of mode 'policy' are a mapping"),
    ],
)
def test_a_malformed_declaration_is_named_not_a_traceback(tmp_path, text: str, message: str) -> None:
    declared = _declare(tmp_path, "laparoscopic-robotics", "broken", text)
    with pytest.raises(run_workflow.UsageError, match=message) as raised:
        run_workflow.load_workflows(tmp_path)
    assert str(raised.value).startswith(str(declared))


@pytest.mark.parametrize(
    "mode,spec,message",
    [
        ("rule-based", {}, "names no policy.*policy: i4h_arena.policies.<module>.<Class>"),
        ("rule-based", {"policy": {"a": 1}}, "names no policy"),
        ("rule-based", {"policy": run_workflow.HOLD_POLICY}, r"HoldPolicy, which only holds .* that performs the task"),
        ("rule-based", {"args": None}, r"args is a list, such as args: \[a, b\]"),
        (
            "policy",
            {"policy": "a.B", "server": {"stack": "gr00t_n16"}},
            "needs server: {stack: <gr00t_n15,.*task: <name>}",
        ),
        ("policy", {"policy": "a.B", "server": {"stack": ["gr00t_n16"], "task": "t"}}, "needs server: {stack: <"),
        ("policy", {"policy": "a.B", "server": {"stack": "gr00t", "task": "t"}}, "needs server: {stack: <"),
        ("live", {"server": {"stack": "gr00t_n16"}}, "needs server: {stack: <"),
        ("teleop", {}, r"names no device. Add devices: \[keyboard\], or xr: true"),
    ],
)
def test_an_incomplete_mode_says_what_to_add(monkeypatch, mode, spec, message: str) -> None:
    draft = run_workflow.Workflow(
        "draft", "soarm_scissors", specialty="hospital-automation-robotics", modes={mode: spec}
    )
    monkeypatch.setattr(run_workflow, "load_workflows", lambda: {"draft": draft})
    option = {"rule-based": "--rule-based", "policy": "--policy", "live": "--live", "teleop": "--teleop"}[mode]
    with pytest.raises(run_workflow.UsageError, match=message) as raised:
        run_workflow.plan(["draft", option], check_hardware=False)
    assert f"workflows/hospital-automation-robotics/draft.yaml: mode '{mode}'" in str(raised.value)


@pytest.mark.parametrize("second", ["scene: soarm_scissors\n", "scene: [\n"])
def test_a_workflow_id_declared_twice_names_both_files(tmp_path, second: str) -> None:
    """run.sh finds a workflow by its id alone, so a second declaration must not silently replace the first."""
    first = _declare(tmp_path, "laparoscopic-robotics", "same", "scene: soarm_scissors\n")
    other = _declare(tmp_path, "ultrasound-robotics", "same", second)
    with pytest.raises(run_workflow.UsageError) as raised:
        run_workflow.load_workflows(tmp_path)
    assert str(raised.value) == f"workflow id 'same' is declared twice: {first}, {other}"


def test_every_shipped_workflow_id_is_unique() -> None:
    ids = [path.stem for path in run_workflow.WORKFLOWS.glob("*/*.yaml")]
    assert sorted(ids) == sorted(set(ids))


@pytest.mark.parametrize("name", sorted(WORKFLOWS))
def test_every_mode_composes_a_command(name: str, tmp_path) -> None:
    workflow = WORKFLOWS[name]
    for mode in workflow.mode_names():
        argv = [name]
        if mode == "replay":
            import h5py

            with h5py.File(tmp_path / "demos.hdf5", "w") as handle:
                handle.create_group("data")
            _schema2_recording(tmp_path / "demos.hdf5")
            if name in ("endoluminal_navigation", "endoluminal_navigation_arm"):
                argv += ["--catheter-backend", "numerical"]
            argv += ["--replay", str(tmp_path / "demos.hdf5")]
        elif mode == "teleop":
            argv += ["--teleop"]
        else:
            argv += ["--mode", mode]
        spec = workflow.modes.get(mode, {})
        if spec.get("policy") == "rsl_rl":
            argv += ["--checkpoint", str(_rsl_rl_training_run(tmp_path / mode))]
        elif spec.get("checkpoint") == "required":
            argv += ["--checkpoint", "/tmp/checkpoint"]
        built = _plan(*argv)
        if built.server:
            # A server run.sh starts for its own run serves only this host's loopback.
            assert built.server[built.server.index("--host") + 1] == "127.0.0.1", f"{name} {mode}"
        assert f"i4h_arena.environments:{workflow.environment_class}" in built.command
        assert built.mode == mode


def test_a_served_policy_starts_its_stack_and_points_the_client_at_it() -> None:
    built = _plan("scissor_pick_and_place", "--policy", "--port", "6123", "--checkpoint", "/ckpt")
    assert built.server[1:] == [
        "-m",
        "i4h_tasks.gr00t_n15.serve",
        "scissor_pick_and_place",
        "--host",
        "127.0.0.1",
        "--port",
        "6123",
        "--model-path",
        "/ckpt",
    ]
    command = built.command
    assert command[command.index("--remote_port") + 1] == "6123"
    # Policy and launcher options before the environment, the environment's own after it.
    assert command.index("--enable_cameras") < command.index("soarm_scissors")


def test_an_external_endpoint_starts_no_server() -> None:
    built = _plan("ultrasound_liver_scan", "--policy", "--policy-endpoint", "thor:8000")
    assert built.server is None
    command = built.command
    assert command[command.index("--remote_host") + 1] == "thor"
    assert command[command.index("--remote_port") + 1] == "8000"


def test_the_pi0_server_is_held_to_one_gpu(monkeypatch, capsys) -> None:
    """PI0 is JAX, which claims every visible GPU: its server gets GPU 0 unless the caller picks one."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    built = _plan("ultrasound_liver_scan", "--policy")
    assert built.server_env == {"CUDA_VISIBLE_DEVICES": "0"}
    assert "CUDA_VISIBLE_DEVICES" not in built.env
    run_workflow.show(built)
    assert f"CUDA_VISIBLE_DEVICES=0 {run_workflow._quote(built.server)}" in capsys.readouterr().out.splitlines()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    assert _plan("ultrasound_liver_scan", "--policy").server_env == {"CUDA_VISIBLE_DEVICES": "2"}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert _plan("ultrasound_liver_scan", "--policy").server_env == {"CUDA_VISIBLE_DEVICES": "0"}
    # GR00T servers, and a server run.sh does not start, keep the caller's environment.
    assert _plan("scissor_pick_and_place", "--policy").server_env == {}
    assert _plan("ultrasound_liver_scan", "--policy", "--policy-endpoint", "thor:8000").server_env == {}


@pytest.mark.parametrize("mode", ["--policy", "--rule-based"])
def test_show_prints_how_the_vlm_grades_the_scenes_recordings(capsys, tmp_path, mode) -> None:
    # NVBug 7066075: the touchdown count #362 added reached only scripts/e2e/run.sh; show now prints the
    # manifest's annotate settings and the i4h-annotator --scene command that applies them.
    import yaml

    annotate = yaml.safe_load((run_workflow.SCENE_MANIFESTS / "panda_phantom.yaml").read_text())["annotate"]
    record = tmp_path / "scans.hdf5"
    run_workflow.show(_plan("ultrasound_liver_scan", mode, "--record", str(record)))
    out = capsys.readouterr().out.splitlines()
    (grading,) = (line for line in out if line.startswith("# VLM grading of panda_phantom recordings"))
    state = " ".join(annotate["state"].split())
    for field in ("judge=trajectory", "cameras=room,wrist", f'state="{state}"', "min_fraction=0.6"):
        assert field in grading, field
    assert f"#   uv run --project tools/annotator i4h-annotator --scene panda_phantom offline {record}" in out


def test_show_prints_no_grading_for_a_scene_without_an_annotate_block(capsys) -> None:
    built = _plan("scissor_pick_and_place", "--rule-based")
    assert "annotate" not in (run_workflow._scene_manifest(built.workflow.scene) or {})
    run_workflow.show(built)
    assert "VLM grading" not in capsys.readouterr().out


def test_recording_paths_follow_the_caller(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("I4H_CALLER_CWD", str(tmp_path))
    built = _plan("scissor_pick_and_place", "--rule-based", "--record", "out/verify.hdf5", "--headless")
    command = built.command
    assert command[command.index("--recorder_dataset_export_dir_path") + 1] == str(tmp_path / "out")
    assert command[command.index("--recorder_dataset_filename") + 1] == "verify"
    assert "--viz" not in command
    default = _plan("scissor_pick_and_place", "--rule-based", "--record", "--run-dir", "r")
    assert default.record == tmp_path / "r" / "demos.hdf5"


@pytest.mark.parametrize("device", [None, "three_psm_minimou", "three_psm_minimou_dual"])
def test_three_psm_teleop_device_and_recording(device):
    args = ["surgical_three_psm_chole", "--teleop"]
    if device:
        args.append(device)
    for record in (False, True):
        command = _plan(*args, *(["--record"] if record else [])).command
        assert command[command.index("--teleop_device") + 1] == (device or "three_psm_keyboard")
        assert "--no-reset_sim_buffer_each_episode" in command
        assert ("--dataset_file" in command) == record
        assert ("--no-record" in command) != record


def test_teleop_records_with_isaac_labs_tool() -> None:
    built = _plan(
        "scissor_pick_and_place", "--teleop", "so101_leader", "--episodes", "2", "--", "--leader_port", "/dev/x"
    )
    command = built.command
    assert command[1].endswith("scripts/tools/record_demos.py")
    assert command[command.index("--teleop_device") + 1] == "so101_leader"
    assert command[command.index("--num_demos") + 1] == "2"
    assert command[-2:] == ["--leader_port", "/dev/x"]


@pytest.mark.parametrize("workflow", ["endoluminal_navigation", "endoluminal_navigation_arm"])
@pytest.mark.parametrize("backend", ["numerical"])
def test_navigation_teleop_preserves_registered_physics_buffers(workflow, backend) -> None:
    """A hard recorder reset rebuilds the rod while its sensor still reads the old range."""
    command = _plan(
        workflow, "--teleop", "--catheter-backend", backend, "--patient-twin", "/tmp/patient_twin.yaml"
    ).command

    assert "--no-reset_sim_buffer_each_episode" in command
    assert "--reset_sim_buffer_each_episode" not in command


def test_the_tablecloth_is_teleoperated_through_xr_on_newton() -> None:
    built = _plan("spread_tablecloth_h2", "--teleop")
    assert "--teleop_device" not in built.command
    assert "--no-auto_launch_cloudxr" in built.command
    assert built.command[built.command.index("--presets") + 1] == "newton"


def test_no_workflow_declares_a_usd_thread_limit_that_isaac_sim_replaces() -> None:
    """docs/workflows/tablecloth.md: Isaac Sim 6.2 sets PXR_WORK_THREAD_LIMIT itself when Kit starts (NVBug 7187297)."""
    declared = [w.name for w in run_workflow.load_workflows().values() if "PXR_WORK_THREAD_LIMIT" in w.env]
    assert declared == []
    for name in ("spread_tablecloth_g1", "spread_tablecloth_h2", "g1_tablecloth", "h2_tablecloth"):
        assert "PXR_WORK_THREAD_LIMIT" not in _plan(name, "--headless").env


def test_launcher_options_go_before_the_environment_and_its_own_after() -> None:
    command = _plan("endoluminal_navigation", "--mode", "demo", "--headless").command
    assert command.index("--presets") < command.index("endoluminal_navigation") < command.index("--episode_steps")
    assert command[command.index("--episode_steps") + 1] == "192"


def test_without_a_mode_the_scene_opens_and_holds() -> None:
    built = _plan("scissor_pick_and_place")
    assert built.mode == "idle"
    assert built.command[built.command.index("--policy_type") + 1] == run_workflow.HOLD_POLICY


def test_a_bare_scene_can_be_viewed_but_not_controlled() -> None:
    built = _plan("soarm_scissors", "--live")
    assert built.command[built.command.index("--policy_type") + 1] == run_workflow.HOLD_POLICY
    assert any(arg.startswith("--kit_args=") for arg in built.command)
    with pytest.raises(run_workflow.UsageError, match="no mode 'rule-based'"):
        _plan("soarm_scissors", "--rule-based")


def test_a_bare_scene_runs_with_the_presets_and_environment_of_its_workflow() -> None:
    built = _plan("g1_tablecloth", "--headless")
    assert built.command[built.command.index("--presets") + 1] == "newton"
    with pytest.raises(run_workflow.UsageError, match="runs only with --presets newton, not physx"):
        _plan("h2_tablecloth", "--presets", "physx")
    assert "--presets" not in _plan("soarm_scissors").command


def test_a_bare_scene_takes_only_what_all_its_workflows_agree_on(monkeypatch) -> None:
    declared = {
        "a": run_workflow.Workflow(name="a", scene="soarm_scissors", presets=["newton"], env={"X": "1", "Y": "1"}),
        "b": run_workflow.Workflow(name="b", scene="soarm_scissors", presets=["physx"], env={"X": "1", "Y": "2"}),
    }
    monkeypatch.setattr(run_workflow, "load_workflows", lambda: declared)

    bare = run_workflow.resolve("soarm_scissors")

    assert bare.presets == []
    assert bare.env == {"X": "1"}


@pytest.mark.parametrize("option", ["--attempts", "--record-failures", "--prompt", "--python-server"])
def test_retired_options_say_what_replaces_them(option: str) -> None:
    with pytest.raises(run_workflow.UsageError, match="no longer supported"):
        _plan("scissor_pick_and_place", option, "x")


def test_a_negative_episode_step_cap_is_refused_but_zero_and_the_budget_are_kept(capsys) -> None:
    with pytest.raises(run_workflow.UsageError, match="--episode-steps must be 0 .* not -1"):
        _plan("scissor_pick_and_place", "--rule-based", "--episode-steps", "-1")
    assert run_workflow.main(["scissor_pick_and_place", "--rule-based", "--dry-run", "--episode-steps", "-1"]) == 2
    assert capsys.readouterr().err.startswith("run.sh: --episode-steps")
    for steps in ("0", "600"):
        command = _plan("scissor_pick_and_place", "--rule-based", "--episode-steps", steps).command
        assert command[command.index("--episode_steps") + 1] == steps


@pytest.mark.parametrize(
    "options",
    [
        ["--episode-steps", "601"],
        ["--timesteps", "100000"],
        ["--", "--episode_steps", "601"],
        ["--", "--episode_steps=601"],
    ],
)
def test_above_budget_cap_is_refused_before_any_run_directory_exists(tmp_path, capsys, options):
    output = tmp_path / "must-not-exist"
    result = run_workflow.main(
        ["scissor_pick_and_place", "--rule-based", "--dry-run", "--run-dir", str(output), *options]
    )
    assert result == 2
    assert "600-step budget" in capsys.readouterr().err
    assert not output.exists()


def test_replay_can_match_a_recording_longer_than_the_scene_budget(tmp_path):
    recording = tmp_path / "long.hdf5"
    _recording(recording)
    built = _plan("scissor_pick_and_place", "--replay", str(recording), "--episode-steps", "1000")
    assert built.command[built.command.index("--episode_steps") + 1] == "1000"


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "cuda:9"])
def test_show_prints_explicit_cuda_device_without_arena(monkeypatch, tmp_path, capsys, device):
    from i4h_common import gpu

    def unexpected_probe(*args):
        pytest.fail("show must not probe hardware")

    monkeypatch.setattr(gpu, "validate_cuda_device", unexpected_probe)
    monkeypatch.setattr(run_workflow, "ARENA_PYTHON", tmp_path / "missing-arena-python")
    output = tmp_path / "must-not-exist"
    assert (
        run_workflow.main(
            ["show", "scissor_pick_and_place", "--rule-based", "--device", device, "--run-dir", str(output)]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert f"--device {device}" in captured.out
    assert not captured.err
    assert not output.exists()


def test_explicit_cuda_device_is_validated_before_the_launcher_can_start(monkeypatch, tmp_path, capsys):
    from i4h_common import gpu

    def reject(device, python):
        assert device == "cuda:9"
        assert python == run_workflow.ARENA_PYTHON
        raise ValueError("device 'cuda:9' is unavailable: the selected runtime sees 2 CUDA device(s)")

    monkeypatch.setattr(gpu, "validate_cuda_device", reject)
    output = tmp_path / "must-not-exist"
    assert (
        run_workflow.main(["scissor_pick_and_place", "--rule-based", "--device", "cuda:9", "--run-dir", str(output)])
        == 2
    )
    assert "cuda:9" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    "argv,message",
    [
        (["--rule-based", "--run-dir", ""], "--run-dir needs a path"),
        (["--rule-based", "--run-dir="], "--run-dir needs a path"),
        (["--policy", "--checkpoint", ""], "--checkpoint needs a path"),
        (["--policy", "--policy-endpoint", ""], "HOST:PORT"),
        (["--policy", "--policy-endpoint", "192.168.1.50"], "HOST:PORT"),
        (["--policy", "--policy-endpoint", "thor:abc"], "HOST:PORT"),
        (["--policy", "--policy-endpoint", "thor:0"], "HOST:PORT"),
        (["--policy", "--policy-endpoint", "thor:65536"], "HOST:PORT"),
    ],
)
def test_empty_paths_and_endpoints_without_a_port_are_refused(argv: list[str], message: str) -> None:
    with pytest.raises(run_workflow.UsageError, match=message):
        _plan("scissor_pick_and_place", *argv)


def test_a_policy_endpoint_with_a_port_still_connects() -> None:
    for endpoint, host in ((":5555", "localhost"), ("thor:5555", "thor")):
        command = _plan("scissor_pick_and_place", "--policy", "--policy-endpoint", endpoint).command
        assert command[command.index("--remote_host") + 1] == host
        assert command[command.index("--remote_port") + 1] == "5555"


@pytest.mark.parametrize("value", ["newtn", "bullet"])
def test_an_unknown_physics_preset_is_refused_before_launch(value: str, capsys) -> None:
    with pytest.raises(SystemExit) as raised:
        _plan("scissor_pick_and_place", "--rule-based", "--presets", value)
    assert raised.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["slangg", ""])
def test_an_unknown_fluoroscopy_backend_is_refused_before_launch(value: str) -> None:
    with pytest.raises(run_workflow.UsageError, match="--fluoro-backend takes synthetic or slang"):
        _plan("endoluminal_navigation", "--mode", "demo", "--fluoro-backend", value)
    command = _plan("endoluminal_navigation", "--mode", "demo", "--fluoro-backend", "slang").command
    assert command[command.index("--fluoro_backend") + 1] == "slang"


def test_the_fluoroscopy_resolution_reaches_the_navigation_scene() -> None:
    command = _plan("endoluminal_navigation_arm", "--mode", "demo", "--fluoro-resolution", "512").command
    index = command.index("--fluoro_resolution")
    assert command[index + 1] == "512"
    assert "--fluoro_resolution" not in _plan("endoluminal_navigation", "--mode", "demo").command


@pytest.mark.parametrize("edge", ["0", "-512"])
def test_a_non_positive_fluoroscopy_resolution_is_refused_before_launch(edge: str) -> None:
    with pytest.raises(run_workflow.UsageError, match="positive pixel count"):
        _plan("endoluminal_navigation", "--mode", "demo", f"--fluoro-resolution={edge}")


def test_the_fluoroscopy_resolution_applies_only_to_navigation() -> None:
    with pytest.raises(run_workflow.UsageError, match="only to navigation workflows"):
        _plan("scissor_pick_and_place", "--rule-based", "--fluoro-resolution", "512")


def test_usage_lists_every_option_the_parser_accepts() -> None:
    for action in run_workflow._parser()._actions:
        if action.option_strings:
            assert f" {action.option_strings[0]} " in run_workflow.USAGE, action.option_strings[0]


@pytest.mark.parametrize("name", ["spread_tablecloth_g1", "spread_tablecloth_h2", "g1_tablecloth"])
def test_a_one_environment_scene_refuses_more_environments_before_launch(name: str) -> None:
    """docs/workflows/tablecloth.md: one environment per session; the scene manifest says max_envs: 1."""
    with pytest.raises(run_workflow.UsageError, match="supports 1 environment per session .* not --envs 2"):
        _plan(name, "--idle", "--envs", "2")
    assert _plan(name, "--idle", "--envs", "1").command.count("--num_envs") == 1
    assert "--num_envs" not in _plan(name, "--idle").command
    assert _plan("soarm_scissors", "--envs", "4").command.count("--num_envs") == 1  # No limit declared.


@pytest.mark.parametrize("argv", [["lint"], ["lint", "--all"], ["lint", "scissor_pick_and_place"]])
def test_retired_subcommands_say_what_replaces_them(argv: list[str], capsys) -> None:
    assert run_workflow.main(argv) == 2
    error = capsys.readouterr().err
    assert error.startswith("run.sh: lint is no longer supported")
    assert "./run.sh show" in error
    assert "tests/test_run_workflow.py" in error


def test_a_scene_bound_to_one_physics_backend_rejects_another_before_launch() -> None:
    with pytest.raises(run_workflow.UsageError, match="runs only with --presets newton, not physx"):
        _plan("spread_tablecloth_g1", "--presets", "physx")
    assert _plan("spread_tablecloth_g1", "--presets", "newton").command.count("--presets") == 1


@pytest.mark.parametrize("name", sorted(WORKFLOWS))
def test_presets_are_passed_once(name: str) -> None:
    preset = (WORKFLOWS[name].presets or ["newton"])[0]
    command = _plan(name, "--presets", preset).command
    assert command.count("--presets") == 1
    assert command[command.index("--presets") + 1] == preset


def _rsl_rl_training_run(run: Path) -> Path:
    """The layout ./train.sh rl leaves: Isaac Lab's log directory, run.json, model_final.pt, exported/."""
    log = run / "2026-10-22_21-14-13"
    (log / "params").mkdir(parents=True)
    (log / "params" / "agent.yaml").write_text("seed: 42\n")
    checkpoints = [log / f"model_{iteration}.pt" for iteration in (0, 25, 399)]
    for checkpoint in checkpoints:
        checkpoint.write_bytes(b"")
    (run / "model_final.pt").write_bytes(b"")
    (run / "run.json").write_text(json.dumps({"checkpoints": [str(path) for path in checkpoints]}))
    (run / "exported").mkdir()
    (run / "exported" / "policy.pt").write_bytes(b"")
    (run / "exported" / "policy.json").write_text(json.dumps({"source_checkpoint": str(run / "model_final.pt")}))
    return checkpoints[-1]


@pytest.mark.parametrize(
    "given", ["", "model_final.pt", "exported", "exported/policy.pt", "2026-10-22_21-14-13/model_399.pt"]
)
def test_an_rsl_rl_checkpoint_runs_as_its_training_checkpoint(tmp_path, given: str) -> None:
    run = tmp_path / "run"
    last = _rsl_rl_training_run(run)
    built = _plan("ultrasound_probe_reach", "--policy", "--checkpoint", str(run / given))
    command = built.command
    assert command[command.index("--checkpoint_path") + 1] == str(last)
    assert bool(built.notes) == (run / given != last)


def test_an_rsl_rl_checkpoint_without_its_agent_config_is_rejected_before_launch(tmp_path) -> None:
    lone = tmp_path / "policy.pt"
    lone.write_bytes(b"")
    with pytest.raises(run_workflow.UsageError, match="params/agent.yaml beside it"):
        _plan("ultrasound_probe_reach", "--policy", "--checkpoint", str(lone))
    with pytest.raises(run_workflow.UsageError, match="does not exist"):
        _plan("ultrasound_probe_reach", "--policy", "--checkpoint", str(tmp_path / "missing.pt"))


def _episode_results(built, *successes) -> None:
    outputs = built.output_dir / "2026-10-23_00-00-00"
    outputs.mkdir(parents=True)
    lines = "".join(json.dumps({"success": success}) + "\n" for success in successes)
    (outputs / "episode_results_rank0.jsonl").write_text(lines)


def test_the_summary_counts_the_episodes_the_success_term_judged(tmp_path) -> None:
    built = _plan("scissor_pick_and_place", "--rule-based", "--episodes", "2", "--run-dir", str(tmp_path))
    _episode_results(built, True, False)
    assert run_workflow._summary(built) == "1/2 episodes succeeded"


def test_a_mode_the_success_term_does_not_judge_reports_the_episodes_it_ran(tmp_path) -> None:
    argv = ["--mode", "validate_fluoroscopy", "--episodes", "2", "--run-dir", str(tmp_path)]
    built = _plan("endoluminal_navigation", *argv)
    _episode_results(built, False, False)
    assert run_workflow._summary(built) == (
        "2 episode(s) ran; validate_fluoroscopy episodes are not scored by the scene's success term"
    )


def test_the_summary_says_when_a_run_ended_before_its_episodes(tmp_path) -> None:
    built = _plan("scissor_pick_and_place", "--rule-based", "--episodes", "3", "--run-dir", str(tmp_path))
    _episode_results(built, True)
    assert run_workflow._summary(built) == "1/1 episodes succeeded (1 of 3 requested)"


def test_every_third_party_patch_is_applied_by_setup() -> None:
    setup = (ROOT / "third_party" / "setup.sh").read_text() + (ROOT / "scripts" / "setup_rl_cpu.sh").read_text()
    for patch in sorted((ROOT / "third_party").glob("*.patch")):
        assert patch.name in setup, f"{patch.name} is not applied by third_party/setup.sh"


def test_a_task_without_a_published_checkpoint_needs_one() -> None:
    with pytest.raises(run_workflow.UsageError, match="needs --checkpoint"):
        _plan("endoluminal_navigation", "--mode", "policy_n17")


def test_interactive_modes_need_a_window() -> None:
    with pytest.raises(run_workflow.UsageError, match="visible Kit session"):
        _plan("scissor_pick_and_place", "--teleop", "--headless")


def _visible(pid_dir: Path) -> list[Path]:
    """The pid files stop.sh reads; ``.tmp/`` holds the ones being written."""
    return [path for path in pid_dir.iterdir() if not path.name.startswith(".")]


def _record(pid_dir: Path, name: str, launcher: int | None, *groups: int) -> Path:
    """A pid file as run.sh writes it, with the real start times."""
    path = pid_dir / f"{name}.{launcher if launcher is not None else groups[0]}"
    run_workflow._write_pid_file(
        path,
        (launcher, run_workflow._start_time(launcher)) if launcher is not None else None,
        [(pid, run_workflow._start_time(pid)) for pid in groups],
    )
    return path


def test_stop_ends_only_the_runs_this_checkout_recorded(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(run_workflow, "PID_DIR", tmp_path)
    ours = subprocess.Popen(["sleep", "60"], start_new_session=True)
    theirs = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        # A launcher that is gone, as after a SIGKILL, with the group it started still running.
        run_workflow._write_pid_file(
            tmp_path / f"scissor_pick_and_place.{os.getpid() + 10_000_000}",
            (os.getpid() + 10_000_000, "1"),
            [(ours.pid, run_workflow._start_time(ours.pid))],
        )
        assert run_workflow.stop("all") == 0
        deadline = time.monotonic() + 10
        while ours.poll() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        assert ours.poll() is not None
        assert theirs.poll() is None
        assert not _visible(tmp_path)
    finally:
        theirs.kill()
        ours.kill()


def test_a_stopped_child_is_reaped_rather_than_waited_out() -> None:
    """An exited but unreaped leader keeps its group alive until the last grace period ends."""
    child = subprocess.Popen(["sleep", "60"], start_new_session=True)
    started = time.monotonic()
    run_workflow._stop_group(child.pid, grace_s=5.0, process=child)
    assert time.monotonic() - started < 3.0
    assert child.returncode is not None


def _orphan(*argv: str) -> int:
    """A process in its own session whose parent has exited, as run.sh's processes are to stop.sh."""
    spawn = (
        "import subprocess, sys; "
        "print(subprocess.Popen(sys.argv[1:], start_new_session=True,"
        " stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid)"
    )
    command = argv or ("sleep", "60")
    output = subprocess.run([sys.executable, "-c", spawn, *command], capture_output=True, text=True, check=True)
    return int(output.stdout)


def _kill_group(pgid: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)


def test_stop_asks_the_launcher_first(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(run_workflow, "PID_DIR", tmp_path)
    launcher, group = _orphan(), _orphan()
    try:
        _record(tmp_path, "scissor_pick_and_place", launcher, group)
        started = time.monotonic()
        assert run_workflow.stop("scissor_pick_and_place") == 0
        assert time.monotonic() - started < 10.0
        assert not run_workflow._running(launcher)
        assert not run_workflow._running(group)
    finally:
        for pid in (launcher, group):
            _kill_group(pid)


@pytest.mark.parametrize("kind", ["legacy-file", "group-start-time", "launcher-start-time"])
def test_stop_skips_a_pid_that_is_no_longer_ours(tmp_path, monkeypatch, capsys, kind) -> None:
    """NVBug 7035709: a pid file left by a killed run named a PID the kernel had given to
    another process, and stop.sh killed it."""
    monkeypatch.setattr(run_workflow, "PID_DIR", tmp_path)
    unrelated = _orphan()
    try:
        if kind == "legacy-file":  # the report's step 3, as run.sh wrote pid files before
            pid_file = tmp_path / "run.qa.stale"
            pid_file.write_text(f"{unrelated}\n")
        elif kind == "group-start-time":
            pid_file = tmp_path / f"run.qa.{os.getpid() + 10_000_000}"
            pid_file.write_text(f"group {unrelated} 1\n")
        else:
            pid_file = tmp_path / f"run.qa.{unrelated}"
            pid_file.write_text(f"launcher {unrelated} 1\n")
        assert run_workflow.stop("all") == 0
        out = capsys.readouterr().out
        time.sleep(0.5)
        assert run_workflow._running(unrelated)
        assert not pid_file.exists()
        assert str(unrelated) in out
        assert "skipped 1 stale entry" in out
    finally:
        _kill_group(unrelated)


@pytest.mark.skipif(os.geteuid() == 0, reason="root may signal pid 1")
@pytest.mark.parametrize("record", ["1\n", "launcher 1 1\n", "group 1 1\n"], ids=["legacy", "launcher", "group"])
def test_stop_skips_a_reused_pid_owned_by_another_user(tmp_path, monkeypatch, capsys, record) -> None:
    """A stale entry whose PID now belongs to another user (here init, pid 1) is skipped, not a crash."""
    monkeypatch.setattr(run_workflow, "PID_DIR", tmp_path)
    pid_file = tmp_path / "run.qa.1"
    pid_file.write_text(record)
    later = tmp_path / "run.zz.2"  # sorted after it: must still be read
    later.write_text("launcher 999999999 1\n")
    assert run_workflow.stop("all") == 0
    assert "stale entr" in capsys.readouterr().out
    assert not pid_file.exists() and not later.exists()


def test_stop_ignores_temporary_and_hidden_files(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(run_workflow, "PID_DIR", tmp_path)
    (tmp_path / ".tmp").mkdir()
    writing = tmp_path / ".tmp" / "scissor_pick_and_place.123"
    writing.write_text("group 1")
    hidden = tmp_path / ".hidden.123"
    hidden.write_text("not a pid file")
    assert run_workflow.stop("all") == 0
    assert writing.read_text() == "group 1"
    assert hidden.read_text() == "not a pid file"


def test_a_pid_file_removed_while_it_is_written_is_written_again(tmp_path) -> None:
    path = tmp_path / f"scissor_pick_and_place.{os.getpid()}"
    run_workflow._write_pid_file(path, (os.getpid(), "7"), [(1, "1")])
    path.unlink()
    run_workflow._write_pid_file(path, (os.getpid(), "7"), [(1, "1"), (2, "2")])
    assert run_workflow._read_pid_file(path) == ((os.getpid(), "7"), [(1, "1"), (2, "2")], False)


def _group_members(pgid: int) -> list[int]:
    return [
        int(entry.name)
        for entry in Path("/proc").iterdir()
        if entry.name.isdigit()
        and (stat := run_workflow._stat(entry.name)) is not None
        and stat[2] == str(pgid)
        and stat[0] != "Z"
    ]


@pytest.mark.parametrize("when", ["before-the-stop", "while-the-launcher-stops"])
def test_stop_skips_a_group_whose_leader_exited(tmp_path, monkeypatch, capsys, when) -> None:
    """Without its leader nothing says the group is still the one recorded, so it is left alone."""
    monkeypatch.setattr(run_workflow, "PID_DIR", tmp_path)
    leader = _orphan("bash", "-c", "sleep 60 & wait")
    launcher = None
    try:
        deadline = time.monotonic() + 10
        while len(_group_members(leader)) < 2 and time.monotonic() < deadline:
            time.sleep(0.1)
        (child,) = (pid for pid in _group_members(leader) if pid != leader)
        if when == "before-the-stop":
            _record(tmp_path, "scissor_pick_and_place", None, leader)
            os.kill(leader, signal.SIGKILL)
            while run_workflow._stat(leader) is not None and time.monotonic() < deadline:
                time.sleep(0.1)
        else:
            # A launcher that, asked to stop, kills the leader and exits once it is reaped.
            script = (
                "import os, signal, sys, time; from pathlib import Path\n"
                "def stop(*_):\n"
                f"    os.kill({leader}, signal.SIGKILL)\n"
                f"    while Path('/proc/{leader}').exists(): time.sleep(0.05)\n"
                "    sys.exit(0)\n"
                "signal.signal(signal.SIGTERM, stop)\n"
                "print('ready', flush=True)\n"
                "time.sleep(60)\n"
            )
            launcher = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
            assert launcher.stdout.readline().strip() == "ready"
            _record(tmp_path, "scissor_pick_and_place", launcher.pid, leader)
        assert run_workflow.stop("all") == 0
        out = capsys.readouterr().out
        assert run_workflow._running(child)
        assert f"skipping process group {leader}" in out
        if when == "while-the-launcher-stops":
            assert "its leader exited or was replaced" in out
        assert not _visible(tmp_path)
    finally:
        _kill_group(leader)
        if launcher is not None:
            launcher.kill()
            launcher.wait()


# -- train.sh -------------------------------------------------------------------

#: Stands in for uv -> i4h-train-rl -> Isaac Lab: a shell with a child, each recorded in $FAKE_PIDS.
FAKE_UV = """#!/bin/bash
for arg in "$@"; do [ "$arg" = --dry-run ] && exit 0; done
[ -z "${FAKE_IGNORE:-}" ] || trap '' INT TERM
echo $$ >> "$FAKE_PIDS"
# A background command of a script starts with SIGINT ignored; a trainer does not.
python3 -c 'import os, signal, time
handler = signal.SIG_IGN if os.environ.get("FAKE_IGNORE") else signal.SIG_DFL
signal.signal(signal.SIGINT, handler)
signal.signal(signal.SIGTERM, handler)
time.sleep(60)' &
echo $! >> "$FAKE_PIDS"
wait
"""


@pytest.fixture
def train_checkout(tmp_path):
    """A checkout with train.sh, stop.sh and the launcher, a fake uv on PATH, and its own pids.d."""
    import shutil

    checkout = tmp_path / "checkout"
    (checkout / "scripts").mkdir(parents=True)
    for name in ("train.sh", "stop.sh", "scripts/run_workflow.py"):
        shutil.copy2(ROOT / name, checkout / name)
    binaries = tmp_path / "bin"
    binaries.mkdir()
    (binaries / "uv").write_text(FAKE_UV)
    (binaries / "uv").chmod(0o755)
    pids = tmp_path / "pids"
    env = {
        **os.environ,
        "PATH": f"{binaries}:{os.environ['PATH']}",
        "I4H_PID_DIR": str(pids),
        "FAKE_PIDS": str(tmp_path / "fake.pids"),
    }
    env.pop("FAKE_IGNORE", None)
    return checkout, pids, env, tmp_path / "fake.pids"


def _train(checkout: Path, env: dict[str, str], *args: str, **popen) -> subprocess.Popen:
    return subprocess.Popen(
        [str(checkout / "train.sh"), "rl", *args],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        **popen,
    )


def _trainer_started(train: subprocess.Popen, pid_file: Path, fake_pids: Path) -> list[int]:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and train.poll() is None:
        started = [int(pid) for pid in fake_pids.read_text().split()] if fake_pids.is_file() else []
        if pid_file.is_file() and len(started) == 2:
            return started
        time.sleep(0.1)
    raise AssertionError(f"train.sh recorded no {pid_file.name}: {train.poll()=}")


def _gone(pids: list[int], timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and any(run_workflow._running(pid) for pid in pids):
        time.sleep(0.1)
    return not any(run_workflow._running(pid) for pid in pids)


def _stop_sh(checkout: Path, env: dict[str, str], target: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(checkout / "stop.sh"), target], env=env, capture_output=True, text=True, timeout=120, check=True
    )


def _cleanup_trainer(train: subprocess.Popen, fake_pids: Path) -> None:
    if train.poll() is None:
        train.kill()
        train.wait()
    if fake_pids.is_file():
        for pid in fake_pids.read_text().split():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid), signal.SIGKILL)


@pytest.mark.parametrize("how", ["stop-all", "ctrl-c", "stop-by-name"])
def test_train_sh_is_tracked_and_stopped(train_checkout, how) -> None:
    """NVBug 7035709: ./stop.sh all left a running ./train.sh rl trainer alone."""
    checkout, pids, env, fake_pids = train_checkout
    train = _train(checkout, env, "ultrasound_probe_reach", "--num-envs", "16")
    pid_file = pids / f"rl-ultrasound_probe_reach.{train.pid}"
    try:
        trainer = _trainer_started(train, pid_file, fake_pids)
        if how == "stop-all":
            _stop_sh(checkout, env, "all")
        elif how == "ctrl-c":
            train.send_signal(signal.SIGINT)
        else:
            assert "stopped 0 process group(s)" in _stop_sh(checkout, env, "ultrasound_probe_reach").stdout
            assert all(run_workflow._running(pid) for pid in trainer) and pid_file.is_file()
            _stop_sh(checkout, env, "rl-ultrasound_probe_reach")
        _, err = train.communicate(timeout=60)
        assert train.returncode == (130 if how == "ctrl-c" else 143), err
        assert _gone(trainer)
        assert not pid_file.exists()
    finally:
        _cleanup_trainer(train, fake_pids)


@pytest.mark.parametrize(
    "args", [("export", "--checkpoint", "X", "ultrasound_probe_reach"), ("../x",)], ids=["export", "not-a-name"]
)
def test_train_sh_without_a_workflow_name_is_tracked_as_rl(train_checkout, args) -> None:
    checkout, pids, env, fake_pids = train_checkout
    train = _train(checkout, env, *args)
    try:
        trainer = _trainer_started(train, pids / f"rl.{train.pid}", fake_pids)
        _stop_sh(checkout, env, "rl")
        train.communicate(timeout=60)
        assert _gone(trainer)
    finally:
        _cleanup_trainer(train, fake_pids)


def test_a_train_sh_dry_run_is_not_tracked(train_checkout) -> None:
    checkout, pids, env, _ = train_checkout
    result = subprocess.run(
        [str(checkout / "train.sh"), "rl", "ultrasound_probe_reach", "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert not pids.exists() or not _visible(pids)


def test_train_sh_survives_a_callers_sigkill_window(train_checkout) -> None:
    """scripts/liver_rl_minimal.py SIGKILLs a stage's group 30 s after SIGTERM: the tracker must
    have stopped the trainer, which here ignores SIGINT and SIGTERM, before then."""
    checkout, pids, env, fake_pids = train_checkout
    train = _train(checkout, {**env, "FAKE_IGNORE": "1"}, "ultrasound_probe_reach", start_new_session=True)
    pid_file = pids / f"rl-ultrasound_probe_reach.{train.pid}"
    try:
        trainer = _trainer_started(train, pid_file, fake_pids)
        os.killpg(train.pid, signal.SIGTERM)  # liver_rl_minimal._stop_process_group
        try:
            train.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        finally:
            _kill_group(train.pid)
            train.wait()
        assert _gone(trainer, timeout=1.0)
        assert not pid_file.exists()
    finally:
        _cleanup_trainer(train, fake_pids)


@pytest.mark.parametrize("nohup", [False, True], ids=["hangup", "nohup"])
def test_a_hangup_stops_the_trainer_unless_nohup_ignores_it(train_checkout, nohup) -> None:
    checkout, pids, env, fake_pids = train_checkout

    def ignore_hangup() -> None:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)

    train = _train(checkout, env, "ultrasound_probe_reach", preexec_fn=ignore_hangup if nohup else None)
    pid_file = pids / f"rl-ultrasound_probe_reach.{train.pid}"
    try:
        trainer = _trainer_started(train, pid_file, fake_pids)
        train.send_signal(signal.SIGHUP)
        if nohup:
            time.sleep(1.0)
            assert train.poll() is None
            assert all(run_workflow._running(pid) for pid in trainer)
            _stop_sh(checkout, env, "all")
        train.communicate(timeout=60)
        assert train.returncode == (143 if nohup else 129)  # stop.sh's SIGTERM, or the hangup
        assert _gone(trainer)
        assert not pid_file.exists()
    finally:
        _cleanup_trainer(train, fake_pids)


def test_replay_names_a_missing_recording_before_anything_starts(tmp_path) -> None:
    with pytest.raises(run_workflow.UsageError, match="no recording at"):
        _plan("scissor_pick_and_place", "--replay", str(tmp_path / "absent.hdf5"))


@pytest.mark.parametrize(
    "kind,reason",
    [
        ("text", "file signature"),
        ("truncated", "truncated file"),
        ("no_data", "missing /data group"),
        ("data_dataset", "missing /data group"),
        ("empty", "no episodes"),
        ("legacy", "matching runtime"),
        ("bad_json", "cannot read recording"),
        ("json_list", "JSON object"),
        ("demo_dataset", "expected a demo_"),
        ("no_actions", "missing top-level actions"),
        ("nested_actions", "obs/actions is offline-only"),
        ("empty_actions", "non-empty numeric"),
        ("vector_actions", "shape"),
        ("text_actions", "numeric"),
    ],
)
def test_replay_rejects_bad_recordings_before_launch(tmp_path, kind, reason):
    import h5py

    recording = tmp_path / "bad.hdf5"
    _recording(recording)
    with h5py.File(recording, "a") as handle:
        data = handle["data"]
        demo = data["demo_0"]
        if kind in ("no_data", "data_dataset"):
            del handle["data"]
            if kind == "data_dataset":
                handle.create_dataset("data", data=[0])
        elif kind in ("empty", "demo_dataset"):
            del data["demo_0"]
            if kind == "demo_dataset":
                data.create_dataset("demo_0", data=[0])
        elif kind == "legacy":
            del data.attrs["env_args"]
            data.attrs["workflow"] = "surgical_lift_block"
        elif kind in ("bad_json", "json_list"):
            data.attrs["env_args"] = "{" if kind == "bad_json" else "[]"
        elif kind.endswith("actions"):
            del demo["actions"]
            if kind == "nested_actions":
                demo.create_group("obs").create_dataset("actions", data=[[0.0]])
            elif kind == "empty_actions":
                demo.create_dataset("actions", shape=(0, 3), dtype="f4")
            elif kind == "vector_actions":
                demo.create_dataset("actions", data=[0.0])
            elif kind == "text_actions":
                demo.create_dataset("actions", data=[[b"invalid"]])
    if kind == "text":
        recording.write_text("not HDF5")
    elif kind == "truncated":
        recording.write_bytes(recording.read_bytes()[: recording.stat().st_size // 2])
    before = recording.read_bytes()
    run_dir = tmp_path / "run"
    # Exercise the actual CLI entry point: failure must happen before run() can
    # reserve the directory or try to launch the (absent) Kit environment.
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_workflow.py"),
            "scissor_pick_and_place",
            "--replay",
            str(recording),
            "--run-dir",
            str(run_dir),
        ],
        env={**os.environ, "PYTHONPATH": str(ROOT / "common")},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 2, result.stderr
    assert str(recording) in result.stderr
    assert reason in result.stderr
    assert "Traceback" not in result.stderr
    assert not run_dir.exists()
    assert recording.read_bytes() == before


@pytest.mark.parametrize(
    "indices",
    [
        ["--episode", "-1"],
        ["--episode-index", "2"],
        ["--", "--select_episodes", "0", "2"],
        ["--", "--select_episodes=-1"],
        ["--", "--select_episode", "2"],
        ["--", "--select_e=-1"],
    ],
)
def test_replay_rejects_indices_outside_recording(tmp_path, indices):
    import h5py

    recording = tmp_path / "two.hdf5"
    _recording(recording)
    with h5py.File(recording, "a") as handle:
        handle["data"].create_group("demo_1").create_dataset("actions", data=[[0.0]])
    with pytest.raises(run_workflow.UsageError) as raised:
        _plan("scissor_pick_and_place", "--replay", str(recording), *indices)
    assert str(recording) in str(raised.value)
    assert "has 2 episodes; asked for index" in str(raised.value)
    run_dir = tmp_path / "run"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_workflow.py"),
            "scissor_pick_and_place",
            "--replay",
            str(recording),
            "--run-dir",
            str(run_dir),
            *indices,
        ],
        env={**os.environ, "PYTHONPATH": str(ROOT / "common")},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 2
    assert str(raised.value) in result.stderr
    assert "Traceback" not in result.stderr
    assert not run_dir.exists()


@pytest.mark.parametrize("flag", ["--dataset_file", "--dataset_f", "--dataset"])
@pytest.mark.parametrize("equals", [False, True])
def test_replay_rejects_forwarded_recording_override(tmp_path, flag, equals):
    import h5py

    recording = tmp_path / "two.hdf5"
    override = tmp_path / "one.hdf5"
    _recording(recording)
    _recording(override)
    with h5py.File(recording, "a") as handle:
        handle["data"].create_group("demo_1").create_dataset("actions", data=[[0.0]])
    forwarded = [f"{flag}={override}"] if equals else [flag, str(override)]
    argv = ["scissor_pick_and_place", "--replay", str(recording), "--episode", "1", "--", *forwarded]
    with pytest.raises(run_workflow.UsageError, match="--dataset_file cannot override --replay"):
        _plan(*argv)
    run_dir = tmp_path / "run"
    argv[1:1] = ["--run-dir", str(run_dir)]
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_workflow.py"), *argv],
        env={**os.environ, "PYTHONPATH": str(ROOT / "common")},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 2
    assert "--dataset_file cannot override --replay" in result.stderr
    assert str(recording) in result.stderr
    assert "Traceback" not in result.stderr
    assert not run_dir.exists()


@pytest.mark.parametrize("insertion_order", [False, True])
def test_replay_accepts_valid_indices_and_preserves_input(tmp_path, insertion_order):
    import h5py

    recording = tmp_path / "valid.hdf5"
    with h5py.File(recording, "w") as handle:
        data = handle.create_group("data", track_order=insertion_order)
        data.attrs["env_args"] = json.dumps({"env_name": ""})
        for name in ("demo_2", "demo_10", "demo_0"):
            data.create_group(name).create_dataset("actions", data=[[0.0]])
    before = recording.read_bytes()
    for index in range(3):
        built = _plan("scissor_pick_and_place", "--replay", str(recording), "--episode", str(index))
        assert built.command[built.command.index("--select_episodes") + 1] == str(index)
    assert "--select_episodes" not in _plan("scissor_pick_and_place", "--replay", str(recording)).command
    assert recording.read_bytes() == before


def test_declared_tool_path_is_independent_of_checkout_globbing(tmp_path, monkeypatch):
    from i4h_common.paths import package_source

    declared = package_source("isaaclab-dev", ROOT) / "scripts/tools"
    assert str(declared / "record_demos.py") in _plan("scissor_pick_and_place", "--teleop").command
    pinned = tmp_path / "pinned/scripts/tools"
    monkeypatch.setattr("i4h_common.paths.package_source", lambda *args: pinned.parent.parent)
    assert _plan("scissor_pick_and_place", "--teleop").command[1] == str(pinned / "record_demos.py")
    recording = tmp_path / "input.hdf5"
    _recording(recording)
    assert _plan("scissor_pick_and_place", "--replay", str(recording)).command[1] == str(pinned / "replay_demos.py")


def test_execution_reports_missing_setup_before_reserving_directory(tmp_path, monkeypatch):
    built = _plan("scissor_pick_and_place", "--teleop", "--run-dir", str(tmp_path / "run"))
    built.command[0] = sys.executable
    built.command[1] = str(tmp_path / "missing/record_demos.py")
    with pytest.raises(run_workflow.UsageError, match="missing pinned Isaac Lab tool.*setup.sh"):
        run_workflow.run(built)
    assert not built.run_dir.exists()
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def test_same_timestamp_runs_reserve_unique_directories_and_keep_independent_results(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace

    first = _plan("scissor_pick_and_place", "--rule-based", "--record", "--run-dir", str(tmp_path / "20261120_120000"))
    plans = [replace(first, command=first.command.copy(), default_run_dir=True) for _ in range(8)]
    for built in plans:
        built.default_record = True
    # Synchronize reservations, as eight launchers planning within the same second would do.
    from threading import Barrier

    barrier = Barrier(len(plans))

    def reserve(built):
        barrier.wait()
        run_workflow._reserve_run_directory(built)
        child = (
            "import pathlib,sys,json; p=pathlib.Path(sys.argv[1]); p.mkdir(parents=True);"
            " (p/'episode_results_rank0.jsonl').write_text(json.dumps({'success': True}) + chr(10))"
        )
        subprocess.run([sys.executable, "-c", child, str(built.output_dir / "fake")], check=True)
        run_workflow._write_recording_metadata(built)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(reserve, plans))
    assert len({built.run_dir for built in plans}) == 8
    for built in plans:
        assert built.record == built.run_dir / "demos.hdf5"
        assert str(built.run_dir / "outputs") in built.command
        assert str(built.run_dir) in built.command
        assert run_workflow._summary(built) == "1/1 episodes succeeded"
        assert json.loads((built.record.parent / "run.json").read_text())["recording"] == str(built.record)


def test_previews_do_not_reserve_and_explicit_paths_survive_reservation(tmp_path):
    built = _plan(
        "scissor_pick_and_place",
        "--rule-based",
        "--record",
        str(tmp_path / "external/data.hdf5"),
        "--run-dir",
        str(tmp_path / "explicit"),
    )
    run_workflow.show(built)
    assert not built.run_dir.exists() and not built.record.parent.exists()
    run_workflow._reserve_run_directory(built)
    assert built.run_dir == tmp_path / "explicit"
    assert built.record == tmp_path / "external/data.hdf5"
    built.default_run_dir = True
    run_workflow._reserve_run_directory(built)
    assert built.run_dir == tmp_path / "explicit_1"
    assert built.record == tmp_path / "external/data.hdf5"


def test_external_recording_metadata_rejects_conflicting_patient_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(run_workflow, "installed_numerical_revision", lambda: "candidate-revision")
    twin = tmp_path / "patient.yaml"
    twin.write_text("patient_id: first\n")
    built = _plan(
        "endoluminal_navigation",
        "--mode",
        "demo",
        "--patient-twin",
        str(twin),
        "--record",
        str(tmp_path / "external/data.hdf5"),
        "--run-dir",
        str(tmp_path / "run"),
    )
    run_workflow._write_recording_metadata(built)
    sidecar = built.record.parent / "run.json"
    metadata = json.loads(sidecar.read_text())
    assert metadata["patient_twin"] == str(twin.resolve())
    assert metadata["recording"] == str(built.record)
    run_workflow._write_recording_metadata(built)
    twin.write_text("patient_id: changed\n")
    with pytest.raises(run_workflow.UsageError, match="conflicting.*provenance"):
        run_workflow._write_recording_metadata(built)
    assert json.loads(sidecar.read_text()) == metadata


def test_missing_patient_manifest_does_not_publish_provenance(tmp_path):
    built = _plan(
        "endoluminal_navigation",
        "--mode",
        "demo",
        "--patient-twin",
        str(tmp_path / "missing.yaml"),
        "--record",
        str(tmp_path / "out/recording.hdf5"),
    )
    with pytest.raises(run_workflow.UsageError, match="manifest is missing"):
        run_workflow._write_recording_metadata(built)
    assert not (built.record.parent / "run.json").exists()


def test_explicit_recording_under_original_outputs_keeps_its_path_on_collision(tmp_path):
    original = tmp_path / "20261120_120000"
    explicit = original / "outputs/custom.hdf5"
    built = _plan("scissor_pick_and_place", "--rule-based", "--run-dir", str(original), "--record", str(explicit))
    built.default_run_dir = True
    original.mkdir()
    run_workflow._reserve_run_directory(built)
    assert built.run_dir == original.with_name(original.name + "_1")
    assert built.record == explicit
    assert built.command[built.command.index("--output_base_dir") + 1] == str(built.run_dir / "outputs")
    assert built.command[built.command.index("--recorder_dataset_export_dir_path") + 1] == str(explicit.parent)


def test_missing_lab_source_is_reported_only_for_modes_that_need_tools(monkeypatch):
    def missing(*args):
        raise KeyError("isaaclab-dev")

    monkeypatch.setattr("i4h_common.paths.package_source", missing)
    assert _plan("scissor_pick_and_place", "--rule-based").mode == "rule-based"
    with pytest.raises(run_workflow.UsageError, match="declare a valid path source for isaaclab-dev"):
        _plan("scissor_pick_and_place", "--teleop")


@pytest.mark.parametrize("teleop", [True, False])
def test_default_record_tracks_automatic_and_explicit_paths(teleop, tmp_path):
    mode = ["--teleop", "--record"] if teleop else ["--rule-based", "--record"]
    workflow = "scissor_pick_and_place" if teleop else "liver_reach_retract"
    assert _plan(workflow, *mode).default_record
    explicit = ["--teleop", "--record"] if teleop else mode
    assert not _plan(workflow, *explicit, str(tmp_path / "explicit.hdf5")).default_record


@pytest.mark.parametrize("workflow", ["endoluminal_navigation", "endoluminal_navigation_arm"])
def test_backend_is_forwarded_through_every_navigation_mode(workflow, tmp_path):
    import h5py

    source = tmp_path / "legacy.hdf5"
    with h5py.File(source, "w") as handle:
        handle.create_group("data").attrs["env_args"] = json.dumps({"catheter_backend": "legacy"})
    _schema2_recording(source)
    for mode in WORKFLOWS[workflow].mode_names():
        args = [workflow, "--catheter-backend", "numerical"]
        args += ["--replay", str(source)] if mode == "replay" else ["--mode", mode]
        if WORKFLOWS[workflow].modes.get(mode, {}).get("checkpoint"):
            args += ["--checkpoint", "/tmp/checkpoint"]
        built = _plan(*args)
        assert built.catheter_backend == "numerical"
        offset = built.command.index("--catheter_backend")
        assert built.command[offset + 1] == "numerical"


@pytest.mark.parametrize(
    "workflow,expected", [("endoluminal_navigation", "numerical"), ("endoluminal_navigation_arm", "numerical")]
)
def test_each_navigation_workflow_runs_on_its_own_default_solver(workflow, expected):
    for mode in ("demo", "teleop"):
        built = _plan(workflow, "--teleop") if mode == "teleop" else _plan(workflow, "--mode", mode)
        assert built.catheter_backend == expected
        assert built.command[built.command.index("--catheter_backend") + 1] == expected


def test_the_mounted_arm_still_runs_numerical_when_asked():
    built = _plan(
        "endoluminal_navigation_arm",
        "--mode",
        "demo",
        "--catheter-backend",
        "numerical",
        "--patient-twin",
        "/tmp/patient_twin.yaml",
    )
    assert built.catheter_backend == "numerical"


def test_usage_names_each_workflows_default_solver():
    from i4h_common.catheter_backend import DEFAULT_BACKENDS

    line = run_workflow.usage()
    for scene, backend in DEFAULT_BACKENDS.items():
        assert f"{scene}: {backend}" in line


def test_a_patient_per_environment_uses_the_numerical_solver(tmp_path):
    twins = [str(tmp_path / f"twin_{index}.yaml") for index in range(2)]
    built = _plan(
        "endoluminal_navigation",
        "--mode",
        "demo",
        "--num-envs",
        "2",
        "--patient-twin",
        twins[0],
        "--patient-twin",
        twins[1],
    )
    assert built.catheter_backend == "numerical"
    assert tuple(map(str, built.patient_twins)) == tuple(twins)


def test_recording_conflict_is_rejected_before_publishing_sidecar(tmp_path, monkeypatch):
    import h5py

    monkeypatch.setattr(run_workflow, "installed_numerical_revision", lambda: "candidate")
    source = tmp_path / "demos.hdf5"
    with h5py.File(source, "w") as handle:
        _replay_data(handle).attrs["env_args"] = json.dumps({"catheter_backend": "legacy"})
    plan = _plan("endoluminal_navigation", "--mode", "demo", "--catheter-backend", "numerical", "--record", str(source))
    with pytest.raises(run_workflow.UsageError, match="conflicting catheter_backend"):
        run_workflow._write_recording_metadata(plan)
    assert not (tmp_path / "run.json").exists()


@pytest.mark.parametrize("workflow", ["endoluminal_navigation", "endoluminal_navigation_arm"])
def test_navigation_selects_real_kit_viewport_only_for_visible_runs(workflow):
    visible = _plan(workflow, "--mode", "demo")
    assert visible.command[visible.command.index("--viz") + 1] == "kit"
    headless = _plan(workflow, "--mode", "demo", "--headless")
    assert "--viz" not in headless.command
    explicit = _plan(workflow, "--mode", "demo", "--", "--visualizer", "none")
    assert explicit.command[-2:] == ["--visualizer", "none"]


def test_cleanup_runs_without_site_packages(tmp_path):
    """The fallback interpreter must not need common/.venv or any installed package."""
    import shutil

    checkout = tmp_path / "checkout"
    (checkout / "scripts").mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/run_workflow.py", checkout / "scripts/run_workflow.py")
    shutil.copy2(ROOT / "stop.sh", checkout / "stop.sh")
    binaries = tmp_path / "bin"
    binaries.mkdir()
    fallback = binaries / "python3"
    fallback.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I -S "$@"\n')
    fallback.chmod(0o755)
    pids = tmp_path / "pids"
    pids.mkdir()
    child = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        _record(pids, "example", None, child.pid)
        result = subprocess.run(
            [str(checkout / "stop.sh"), "all"],
            env={**os.environ, "PATH": f"{binaries}:/usr/bin:/bin", "I4H_PID_DIR": str(pids)},
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert result.returncode == 0, result.stderr
        child.wait(timeout=5)
        assert not _visible(pids)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_legacy_is_rejected_without_discovering_the_numerical_installation(monkeypatch):
    def unavailable():
        raise AssertionError("retired solver must fail before dependency discovery")

    monkeypatch.setattr(run_workflow, "installed_numerical_revision", unavailable)
    with pytest.raises(run_workflow.UsageError, match="original compatible release"):
        _plan("endoluminal_navigation", "--mode", "demo", "--catheter-backend", "legacy")


@pytest.mark.parametrize("name", [name for name, workflow in WORKFLOWS.items() if "teleop" in workflow.modes])
@pytest.mark.parametrize("capture", [None, "", "explicit.hdf5"])
def test_all_teleop_workflows_capture_only_when_requested(name, capture, tmp_path, monkeypatch):
    monkeypatch.setattr(run_workflow, "installed_numerical_revision", lambda: "candidate")
    argv = [name, "--teleop", "--run-dir", str(tmp_path)]
    if capture is not None:
        argv += ["--record"] + ([str(tmp_path / capture)] if capture else [])
    built = _plan(*argv)
    run_workflow._reserve_run_directory(built)
    run_workflow._write_recording_metadata(built)
    if capture is None:
        assert built.record is None
        assert "--no-record" in built.command
        assert "--dataset_file" not in built.command
        assert list(tmp_path.iterdir()) == []
    else:
        assert "--no-record" not in built.command
        assert built.record == tmp_path / (capture or "demos.hdf5")
        assert built.command[built.command.index("--dataset_file") + 1] == str(built.record)
        assert (tmp_path / "run.json").is_file()


@pytest.mark.parametrize(
    "recorded,override,expected", [(None, None, "vulkan"), ("cuda", None, "cuda"), ("cuda", "vulkan", "vulkan")]
)
def test_fluoroscopy_replay_device(recorded, override, expected, tmp_path):
    import h5py

    path = tmp_path / "demos.hdf5"
    metadata = {"catheter_backend": "legacy"}
    if recorded is not None:
        metadata["fluoro_device"] = recorded
    with h5py.File(path, "w") as handle:
        handle.create_group("data").attrs["env_args"] = json.dumps(metadata)
    _schema2_recording(path)
    built = _plan("endoluminal_navigation", "--replay", str(path), *(["--fluoro-device", override] if override else []))
    assert built.env["I4H_FLUORO_DEVICE_REQUEST"] == expected


def test_fluoroscopy_hardware_sampling_reaches_only_slang_navigation_scenes() -> None:
    """Opt-in hardware texture sampling (NVBug 7202940) is a navigation scene flag, off by default."""
    command = _plan("endoluminal_navigation", "--mode", "demo", "--fluoro-backend", "slang").command
    assert "--fluoro_hardware_sampling" not in command
    for scene in ("endoluminal_navigation", "endoluminal_navigation_arm"):
        command = _plan(scene, "--mode", "demo", "--fluoro-backend", "slang", "--fluoro-hardware-sampling").command
        assert "--fluoro_hardware_sampling" in command
    for argv in (
        ("endoluminal_navigation", "--mode", "demo"),
        ("endoluminal_navigation", "--mode", "demo", "--fluoro-backend", "synthetic"),
    ):
        with pytest.raises(run_workflow.UsageError, match="needs Slang fluoroscopy"):
            _plan(*argv, "--fluoro-hardware-sampling")
    with pytest.raises(run_workflow.UsageError, match="only to navigation workflows"):
        _plan("scissor_pick_and_place", "--rule-based", "--fluoro-hardware-sampling")


@pytest.mark.parametrize("recorded", [None, False, True])
def test_fluoroscopy_replay_uses_the_recorded_sampling(recorded, tmp_path):
    import h5py

    path = tmp_path / "demos.hdf5"
    metadata = {"catheter_backend": "legacy"}
    if recorded is not None:
        metadata["fluoro_hardware_sampling"] = recorded
    with h5py.File(path, "w") as handle:
        handle.create_group("data").attrs["env_args"] = json.dumps(metadata)
    _schema2_recording(path)
    replay = ("endoluminal_navigation", "--replay", str(path), "--fluoro-backend", "slang")
    assert ("--fluoro_hardware_sampling" in _plan(*replay).command) is bool(recorded)
    if recorded:
        assert "--fluoro_hardware_sampling" in _plan(*replay, "--fluoro-hardware-sampling").command
    else:
        with pytest.raises(run_workflow.UsageError, match="recorded fluoroscopy sampling"):
            _plan(*replay, "--fluoro-hardware-sampling")
    with pytest.raises(run_workflow.UsageError, match="recorded fluoroscopy sampling"):
        _plan(*replay, "--", "--fluoro_hardware_sampling")


def test_recordings_refuse_to_append_with_the_other_fluoroscopy_sampling(tmp_path):
    """run.json records the sampling, and a recording from before the key is software-sampled (NVBug 7202940)."""
    import h5py

    def recording(name, *options):
        return _plan(
            "endoluminal_navigation",
            "--mode",
            "demo",
            "--catheter-backend",
            "numerical",
            "--fluoro-backend",
            "slang",
            *options,
            "--record",
            str(tmp_path / name / "demos.hdf5"),
        )

    built = recording("new", "--fluoro-hardware-sampling")
    run_workflow._write_recording_metadata(built)
    assert json.loads((tmp_path / "new/run.json").read_text())["fluoro_hardware_sampling"] is True
    with pytest.raises(run_workflow.UsageError, match="conflicting fluoro_hardware_sampling"):
        run_workflow._write_recording_metadata(recording("new"))

    # Metadata written before this change: run.json and env_args without the key.
    old = tmp_path / "old"
    old.mkdir()
    (old / "run.json").write_text(
        json.dumps({"catheter_backend": "numerical", "patient_twin": None, "workflows_source_sha256": "a" * 64})
    )
    with h5py.File(old / "demos.hdf5", "w") as handle:
        handle.create_group("data").attrs["env_args"] = json.dumps(
            {"catheter_backend": "numerical", "workflows_source_sha256": "a" * 64}
        )
    with pytest.raises(run_workflow.UsageError, match="conflicting fluoro_hardware_sampling"):
        run_workflow._write_recording_metadata(recording("old", "--fluoro-hardware-sampling"))
    (old / "run.json").unlink()
    with pytest.raises(run_workflow.UsageError, match="demos.hdf5: conflicting fluoro_hardware_sampling"):
        run_workflow._write_recording_metadata(recording("old", "--fluoro-hardware-sampling"))
    run_workflow._write_recording_metadata(recording("old"))
    assert json.loads((old / "run.json").read_text())["fluoro_hardware_sampling"] is False

    with pytest.raises(run_workflow.UsageError, match="before the -- separator"):
        _plan(
            "endoluminal_navigation", "--mode", "demo", "--fluoro-backend", "slang", "--", "--fluoro_hardware_sampling"
        )
    assert run_workflow.plan(["scissor_pick_and_place", "--rule-based"]).fluoro_hardware_sampling is None


def test_navigation_replay_checks_the_tip_path_in_its_run_directory(tmp_path):
    """A navigation replay reports its tip deviation; other replays and runs do not (NVBug 7048574)."""
    import h5py

    path = tmp_path / "demos.hdf5"
    with h5py.File(path, "w") as handle:
        handle.create_group("data").attrs["env_args"] = json.dumps({"catheter_backend": "legacy"})
    _schema2_recording(path)
    built = _plan("endoluminal_navigation", "--replay", str(path), "--run-dir", str(tmp_path / "replay"))
    assert built.env["I4H_REPLAY_TIP_CHECK"] == str(tmp_path / "replay" / "replay_tip_world_m.npz")
    assert "I4H_REPLAY_TIP_CHECK" not in _plan("endoluminal_navigation", "--mode", "demo").env
    recording = tmp_path / "psm.hdf5"
    _recording(recording)
    assert "I4H_REPLAY_TIP_CHECK" not in _plan("scissor_pick_and_place", "--replay", str(recording)).env
    with pytest.raises(run_workflow.UsageError, match="replay_tip_world_m.npz"):
        _plan("endoluminal_navigation", "--replay", str(path), "--record")


@pytest.mark.parametrize("recorded", [None, 512])
def test_fluoroscopy_replay_resolution(recorded, tmp_path):
    import h5py

    path = tmp_path / "demos.hdf5"
    metadata = {"catheter_backend": "legacy"}
    if recorded is not None:
        metadata["fluoro_resolution"] = recorded
    with h5py.File(path, "w") as handle:
        handle.create_group("data").attrs["env_args"] = json.dumps(metadata)
    _schema2_recording(path)
    command = _plan("endoluminal_navigation", "--replay", str(path)).command
    if recorded is None:
        assert "--fluoro_resolution" not in command
    else:
        assert command[command.index("--fluoro_resolution") + 1] == "512"
    for override in (
        ["--fluoro-resolution", "512"],
        ["--", "--fluoro_resolution", "256"],
        ["--", "--fluoro_resolution=256"],
    ):
        with pytest.raises(run_workflow.UsageError, match="recorded fluoroscopy resolution"):
            _plan("endoluminal_navigation", "--replay", str(path), *override)


def test_navigation_discovery_and_device_selection_stay_dependency_light():
    script = f"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location('launcher', {str(ROOT / 'scripts/run_workflow.py')!r})
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
built = module.plan(['endoluminal_navigation', '--teleop', '--patient-twin', '/tmp/patient.yaml'])
assert built.env['I4H_FLUORO_DEVICE_REQUEST'] == 'auto'
assert not any(name in sys.modules for name in ('torch', 'warp', 'slangpy', 'isaaclab', 'omni.kit.app'))
"""
    subprocess.run([sys.executable, "-c", script], cwd=ROOT, check=True)


@pytest.mark.parametrize("flag", ["--record_viewport_video", "--record_camera_video"])
def test_video_switches_precede_environment_without_moving_other_passthrough(flag):
    built = _plan("liver_reach_retract", "--rule-based", "--", "--custom", "value", flag)
    command = built.command
    scene = command.index("liver_reach_retract")
    assert command.index(flag) < scene
    assert command[-2:] == ["--custom", "value"]
    assert command.count(flag) == 1


def test_native_navigation_passes_one_patient_per_environment(tmp_path):
    first, second = tmp_path / "first.yaml", tmp_path / "second.yaml"
    first.write_text("first")
    second.write_text("second")
    plan = _plan(
        "endoluminal_navigation",
        "--catheter-backend",
        "numerical",
        "--envs",
        "2",
        "--patient-twin",
        str(first),
        "--patient-twin",
        str(second),
        "--record",
        str(tmp_path / "demos.hdf5"),
    )
    assert plan.patient_twins == (first, second)
    assert [plan.command[i + 1] for i, arg in enumerate(plan.command) if arg == "--patient_twin"] == [
        str(first),
        str(second),
    ]
    assert plan.command[plan.command.index("--num_envs") + 1] == "2"
    run_workflow._write_recording_metadata(plan)
    data = json.loads((tmp_path / "run.json").read_text())
    assert data["patient_twins"] == [str(first), str(second)]
    second.write_text("changed anatomy")
    with pytest.raises(run_workflow.UsageError, match="hashes"):
        run_workflow._write_recording_metadata(plan)


def test_native_navigation_rejects_patient_environment_count_mismatch():
    with pytest.raises(run_workflow.UsageError, match="once per environment"):
        _plan("endoluminal_navigation", "--envs", "3", "--patient-twin", "first.yaml", "--patient-twin", "second.yaml")


def test_nsys_range_runs_arenas_policy_runner_through_the_capture(tmp_path):
    # Compare identical output paths even if planning crosses a wall-clock second.
    argv = ["scissor_pick_and_place", "--rule-based", "--headless", "--run-dir", str(tmp_path / "run")]
    plain = _plan(*argv)
    built = _plan(*argv, "--nsys-range")
    assert plain.command[1:3] == ["-m", "isaaclab_arena.evaluation.policy_runner"]
    assert "I4H_NSYS_WARMUP" not in plain.env
    assert built.command[1:3] == ["-m", "i4h_arena.profiling"]
    assert built.command[3:] == plain.command[3:]
    assert built.env["I4H_NSYS_WARMUP"] == str(run_workflow.NSYS_WARMUP_STEPS)
    assert any(re.search(r"--capture-range-end=stop(?![-\w])", note) for note in built.notes)
    warm = _plan("scissor_pick_and_place", "--rule-based", "--nsys-range", "--nsys-warmup=50")
    assert warm.env["I4H_NSYS_WARMUP"] == "50"


@pytest.mark.parametrize("warmup", [None, 0, 20, 50])
def test_profile_identity_is_saved_without_recording(tmp_path, warmup):
    args = ["scissor_pick_and_place", "--rule-based", "--nsys-range", "--run-dir", str(tmp_path / "capture")]
    if warmup is not None:
        args += [f"--nsys-warmup={warmup}"]
    built = _plan(*args)
    assert built.record is None
    run_workflow._reserve_run_directory(built)
    run_workflow._write_profile_metadata(built)
    assert json.loads((built.run_dir / "profile.json").read_text()) == {
        "workflow": "scissor_pick_and_place",
        "mode": "rule-based",
        "warmup_steps": 20 if warmup is None else warmup,
    }
    assert not (built.run_dir / "run.json").exists()
    with pytest.raises(run_workflow.UsageError, match="choose a new --run-dir"):
        run_workflow._write_profile_metadata(built)


def test_ordinary_runs_do_not_write_profile_metadata(tmp_path):
    built = _plan("scissor_pick_and_place", "--rule-based", "--run-dir", str(tmp_path))
    run_workflow._write_profile_metadata(built)
    assert not (tmp_path / "profile.json").exists()


def test_nsys_warmup_matches_the_capture_default():
    source = (ROOT / "arena" / "i4h_arena" / "profiling.py").read_text()
    assert f"DEFAULT_WARMUP_STEPS = {run_workflow.NSYS_WARMUP_STEPS}\n" in source
    assert f"(default {run_workflow.NSYS_WARMUP_STEPS})" in run_workflow.USAGE


@pytest.mark.parametrize(
    "argv,message",
    [
        (["--rule-based", "--nsys-warmup", "5"], "only with --nsys-range"),
        (["--rule-based", "--nsys-range", "--nsys-warmup=-1"], "cannot be negative"),
    ],
)
def test_nsys_options_are_rejected_where_they_cannot_apply(argv, message):
    with pytest.raises(run_workflow.UsageError, match=message):
        _plan("scissor_pick_and_place", *argv)


def test_nsys_range_cannot_profile_teleoperation():
    with pytest.raises(run_workflow.UsageError, match="record_demos.py"):
        _plan("scissor_pick_and_place", "--teleop", "--nsys-range")


def test_nsys_range_cannot_profile_a_replay(tmp_path):
    recording = tmp_path / "demos.hdf5"
    _recording(recording)
    with pytest.raises(run_workflow.UsageError, match="replay_demos.py"):
        _plan("scissor_pick_and_place", "--replay", str(recording), "--nsys-range")


@pytest.mark.parametrize("record", [[], ["replay.hdf5"]])
def test_record_cannot_capture_a_replay(tmp_path, record):
    recording = tmp_path / "demos.hdf5"
    _recording(recording)
    with pytest.raises(run_workflow.UsageError, match="--record does not apply to --replay"):
        _plan("scissor_pick_and_place", "--replay", str(recording), "--record", *record)


def test_numerical_mounted_arm_keeps_the_procedural_demonstration():
    built = _plan("endoluminal_navigation_arm", "--mode", "demo", "--catheter-backend", "numerical")
    assert built.catheter_backend == "numerical" and built.patient_twin is None


def test_replay_accepts_null_optional_hash_lists_but_rejects_changed_anatomy(tmp_path, monkeypatch):
    import hashlib

    import h5py

    twin = tmp_path / "patient.yaml"
    twin.write_text("patient")
    record = tmp_path / "demos.hdf5"
    with h5py.File(record, "w") as f:
        _replay_data(f).attrs["env_args"] = json.dumps(
            dict(
                catheter_backend="numerical",
                numerical_sim_revision="recorded",
                continuation_schema_version=2,
                patient_twin=str(twin),
                patient_twin_sha256=hashlib.sha256(twin.read_bytes()).hexdigest(),
                patient_twins=None,
                patient_twin_sha256s=None,
            )
        )
    _schema2_recording(record)
    monkeypatch.setattr(run_workflow, "installed_numerical_revision", lambda: "recorded")
    assert _plan("endoluminal_navigation", "--replay", str(record)).catheter_backend == "numerical"
    twin.write_text("changed")
    with pytest.raises(run_workflow.UsageError, match="patient anatomy differs"):
        _plan("endoluminal_navigation", "--replay", str(record))


def test_replay_revision_error_names_both_and_matching_checkout(tmp_path, monkeypatch):
    import h5py

    record = tmp_path / "demos.hdf5"
    with h5py.File(record, "w") as f:
        f.create_group("data").attrs["env_args"] = json.dumps(
            dict(catheter_backend="numerical", numerical_sim_revision="recorded123", continuation_schema_version=2)
        )
    _schema2_recording(record)
    monkeypatch.setattr(run_workflow, "installed_numerical_revision", lambda: "installed456")
    with pytest.raises(
        run_workflow.UsageError, match="recorded123.*installed456.*restore.*matching Workflows"
    ) as error:
        _plan("endoluminal_navigation", "--replay", str(record))
    assert "--catheter-backend legacy" not in str(error.value)


@pytest.mark.parametrize("native", [False, True])
def test_append_solver_conflict_names_both_solvers_and_remedies(tmp_path, monkeypatch, native):
    import h5py

    monkeypatch.setattr(run_workflow, "installed_numerical_revision", lambda: "current")
    path = tmp_path / "demos.hdf5"
    if native:
        with h5py.File(path, "w") as f:
            _replay_data(f).attrs["env_args"] = json.dumps({"catheter_backend": "legacy"})
    else:
        (tmp_path / "run.json").write_text(json.dumps(dict(catheter_backend="legacy", patient_twin=None)))
    plan = _plan(
        "endoluminal_navigation",
        "--mode",
        "demo",
        "--catheter-backend",
        "numerical",
        "--record",
        str(path),
        "--run-dir",
        str(tmp_path),
    )
    with pytest.raises(run_workflow.UsageError) as error:
        run_workflow._write_recording_metadata(plan)
    message = str(error.value)
    for value in ("legacy", "numerical", "compatible older release", "--record", "--run-dir"):
        assert value in message


def test_replay_does_not_ignore_an_explicit_empty_hash_list(tmp_path, monkeypatch):
    import hashlib

    import h5py

    twin = tmp_path / "patient.yaml"
    twin.write_text("patient")
    path = tmp_path / "demos.hdf5"
    with h5py.File(path, "w") as f:
        _replay_data(f).attrs["env_args"] = json.dumps(
            dict(
                catheter_backend="legacy",
                patient_twin=str(twin),
                patient_twin_sha256=hashlib.sha256(twin.read_bytes()).hexdigest(),
                patient_twin_sha256s=[],
            )
        )
    _schema2_recording(path)
    with pytest.raises(run_workflow.UsageError, match="patient anatomy differs"):
        _plan("endoluminal_navigation", "--replay", str(path))


def _kit_args(command: list[str]) -> list[str]:
    return [arg.split("=", 1)[1] for arg in command if arg.startswith("--kit_args=")] + [
        command[i + 1] for i, arg in enumerate(command) if arg == "--kit_args"
    ]


@pytest.mark.parametrize("caps", [["10.3"], ["10.0", "10.0"], ["8.9", "10.3"]])
@pytest.mark.parametrize(
    "argv", [("ultrasound_liver_scan", "--headless"), ("ultrasound_liver_scan", "--teleop", "--episodes", "1")]
)
def test_the_dl_denoiser_is_off_at_launch_on_gpus_that_cannot_create_it(monkeypatch, caps, argv) -> None:
    # NVBug 7176728: on compute 10.x (B200, GB300) DLSS Ray Reconstruction fails and every frame is black.
    monkeypatch.setattr(run_workflow, "_gpu_compute_capabilities", lambda: caps)
    assert _kit_args(_plan(*argv).command) == [run_workflow.DL_DENOISER_OFF]


@pytest.mark.parametrize("caps", [[], ["8.9"], ["9.0"], ["12.0"], ["12.1"]])
def test_other_gpus_launch_kit_as_before(monkeypatch, caps) -> None:
    monkeypatch.setattr(run_workflow, "_gpu_compute_capabilities", lambda: caps)
    assert _kit_args(_plan("ultrasound_liver_scan", "--headless").command) == []


def test_kit_settings_go_in_one_kit_args_with_the_callers_last(monkeypatch) -> None:
    # Isaac Lab's AppLauncher keeps only the last --kit_args: a second one would drop the others.
    monkeypatch.setattr(run_workflow, "_gpu_compute_capabilities", lambda: ["10.3"])
    caller = "--/rtx-transient/dldenoiser/enabled=true"
    for passthrough in (["--kit_args", caller], [f"--kit_args={caller}"]):
        command = _plan("soarm_scissors", "--live", "--", *passthrough).command
        assert _kit_args(command) == [" ".join([run_workflow.DL_DENOISER_OFF, run_workflow.LIVE_KIT_ARGS, caller])]
        assert f"--kit_args={caller}" not in command


@pytest.mark.parametrize("argv", [("ultrasound_liver_scan", "--headless"), ("soarm_scissors", "--live")])
def test_the_kit_settings_reach_an_argparse_launcher_intact(monkeypatch, argv) -> None:
    # Isaac Lab's AppLauncher reads --kit_args with argparse, which takes a separate value
    # starting with "--" for another option and stops: the setting must travel as one argument.
    import argparse

    monkeypatch.setattr(run_workflow, "_gpu_compute_capabilities", lambda: ["10.3"])
    command = _plan(*argv).command
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--kit_args", type=str, default="")
    parsed, _ = parser.parse_known_args(command)
    assert parsed.kit_args.split(" ")[0] == run_workflow.DL_DENOISER_OFF
    assert _kit_args(command) == [parsed.kit_args]


@pytest.fixture
def any_cuda_device(monkeypatch):
    from i4h_common import gpu

    monkeypatch.setattr(gpu, "validate_cuda_device", lambda device, python: None)
    monkeypatch.setattr(run_workflow, "_gpu_compute_capabilities", lambda: [])


@pytest.mark.parametrize(
    "argv",
    [
        ("scissor_pick_and_place", "--policy", "--episodes", "1"),
        ("scissor_pick_and_place", "--rule-based", "--headless"),
        ("scissor_pick_and_place", "--teleop"),
    ],
)
@pytest.mark.parametrize("index", [1, 3])
def test_a_non_zero_cuda_device_keeps_the_renderer_on_that_gpu(any_cuda_device, argv, index) -> None:
    # NVBug 7044031: on a two-GPU host, --device cuda:1 left Kit's renderer spanning both GPUs
    # (busy on GPU 0) while physics and the cameras ran on GPU 1; a windowed policy run stalled.
    command = _plan(*argv, "--device", f"cuda:{index}").command
    assert _kit_args(command) == [f"--/renderer/multiGpu/enabled=false --/renderer/multiGpu/activeCudaGpus={index},"]
    assert command[command.index("--device") + 1] == f"cuda:{index}"


@pytest.mark.parametrize("device", [None, "cuda", "cuda:0", "cpu"])
def test_the_default_gpu_renders_as_before(any_cuda_device, device) -> None:
    # A single-GPU host, and cuda:0 on any host, launch Kit unchanged.
    argv = ["scissor_pick_and_place", "--policy"] + (["--device", device] if device else [])
    assert _kit_args(_plan(*argv).command) == []


def test_the_single_gpu_renderer_sits_between_the_denoiser_and_the_callers_kit_args(any_cuda_device, monkeypatch):
    monkeypatch.setattr(run_workflow, "_gpu_compute_capabilities", lambda: ["10.3"])
    caller = "--/renderer/multiGpu/enabled=true"
    command = _plan("soarm_scissors", "--live", "--device", "cuda:1", "--", "--kit_args", caller).command
    assert _kit_args(command) == [
        " ".join(
            [
                run_workflow.DL_DENOISER_OFF,
                "--/renderer/multiGpu/enabled=false",
                "--/renderer/multiGpu/activeCudaGpus=1,",
                run_workflow.LIVE_KIT_ARGS,
                caller,  # last, so a caller can still turn multi-GPU rendering back on
            ]
        )
    ]


def test_without_nvidia_smi_nothing_is_added(monkeypatch) -> None:
    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(run_workflow.subprocess, "run", missing)
    assert run_workflow._gpu_compute_capabilities() == []
    assert run_workflow._needs_dl_denoiser_off() is False


@pytest.mark.parametrize(
    "argv,expected",
    [
        (["scissor_pick_and_place", "--rule-based", "--presets", "newton", "--record", "{tmp}/d.hdf5"], "newton"),
        (["scissor_pick_and_place", "--rule-based", "--record", "{tmp}/d.hdf5"], None),
        # The workflow's declared default is what run.sh passes to Arena as --presets.
        (["liver_reach_retract", "--rule-based", "--record", "{tmp}/d.hdf5"], "newton"),
        (["scissor_pick_and_place", "--teleop", "--run-dir", "{tmp}", "--record"], None),
        (["spread_tablecloth_g1", "--teleop", "--run-dir", "{tmp}", "--record"], "newton"),
    ],
)
def test_recording_metadata_records_the_physics_preset(argv, expected, tmp_path):
    built = _plan(*[arg.format(tmp=tmp_path) for arg in argv])
    run_workflow._reserve_run_directory(built)
    run_workflow._write_recording_metadata(built)
    metadata = json.loads((built.record.parent / "run.json").read_text())
    assert "physics_preset" in metadata
    assert metadata["physics_preset"] == expected


def test_recording_metadata_drops_a_stale_physics_backend(tmp_path):
    (tmp_path / "run.json").write_text(json.dumps({"physics_backend": "physx", "physics_preset": "physx"}))
    built = _plan("scissor_pick_and_place", "--rule-based", "--presets", "newton", "--record", str(tmp_path / "d.hdf5"))
    run_workflow._write_recording_metadata(built)
    metadata = json.loads((tmp_path / "run.json").read_text())
    # The simulator writes the backend it builds this run with; a previous run's must not stand in for it.
    assert "physics_backend" not in metadata
    assert metadata["physics_preset"] == "newton"


def test_every_recording_child_gets_the_metadata_path(tmp_path):
    recorded = _plan("scissor_pick_and_place", "--rule-based", "--record", str(tmp_path / "d.hdf5"))
    env = run_workflow._child_env(recorded)
    assert env["I4H_RECORDING_METADATA"] == str(recorded.record.parent / "run.json")
    assert env["I4H_RUN_DIR"] == str(recorded.run_dir)

    unrecorded = _plan("scissor_pick_and_place", "--rule-based")
    assert "I4H_RECORDING_METADATA" not in run_workflow._child_env(unrecorded)

    navigation = _plan("endoluminal_navigation", "--mode", "demo", "--record", str(tmp_path / "nav.hdf5"))
    assert run_workflow._child_env(navigation)["I4H_RECORDING_METADATA"] == str(tmp_path / "run.json")


# -- the startup guard (NVBugs 7049218 and 7042290) ------------------------------------------------

FAKE_SIMULATOR = """
import os, pathlib, sys, threading, time
state = pathlib.Path(sys.argv[1])
attempt = len(state.read_text().splitlines()) + 1 if state.exists() else 1
script = sys.argv[2].split(",")
action = script[min(attempt, len(script)) - 1]
with state.open("a") as stream:
    stream.write(f"{attempt} {os.environ.get('I4H_KIT_READY_FILE', '')}\\n")
ready = os.environ.get("I4H_KIT_READY_FILE")
if action.startswith("ready-"):
    if ready:
        pathlib.Path(ready).touch()
    action = action[len("ready-"):]
if action.startswith("busy-"):
    # A started Kit: many threads, which it may end before it exits.
    workers = [threading.Thread(target=time.sleep, args=(0.5,)) for _ in range(12)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    action = action[len("busy-"):]
if action not in ("hang", "quiet"):
    # Only a stuck start stays at one thread, so a slow interpreter start is not taken for one.
    for _ in range(2):
        threading.Thread(target=time.sleep, args=(60,), daemon=True).start()
if action == "record":
    pathlib.Path(sys.argv[3]).write_text("partial")
    action = "crash"
if action == "crash":
    sys.exit(139)
if action == "segv":
    os.kill(os.getpid(), 11)
if action == "hang":
    time.sleep(60)
if action == "quiet":
    # One thread for longer than the watchdog waits, then a clean exit, as a Kit shutting down.
    time.sleep(2.5 * float(os.environ["I4H_KIT_STARTUP_TIMEOUT_S"]))
    action = "0"
sys.exit(int(action))
"""


@pytest.fixture
def fake_simulator(tmp_path, monkeypatch):
    """Run a plan with a stand-in simulator that follows a script, one action per start."""
    script = tmp_path / "fake_simulator.py"
    script.write_text(FAKE_SIMULATOR)
    monkeypatch.setattr(run_workflow, "PID_DIR", tmp_path / "pids.d")
    monkeypatch.setattr(run_workflow, "_decline_telemetry", lambda: None)
    handlers = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)

    def launch(actions: str, *argv: str) -> tuple[int, list[str]]:
        built = _plan(*(argv or ("scissor_pick_and_place", "--rule-based")), "--run-dir", str(tmp_path / "run"))
        state = tmp_path / "starts.txt"
        state.unlink(missing_ok=True)
        built.command = [sys.executable, str(script), str(state), actions, str(tmp_path / "run" / "demos.hdf5")]
        try:
            returncode = run_workflow.run(built)
        finally:
            signal.signal(signal.SIGINT, handlers[0])
            signal.signal(signal.SIGTERM, handlers[1])
        assert not (built.run_dir / ".kit_started").exists()
        assert not [path for path in (tmp_path / "pids.d").iterdir() if path.is_file()]
        return returncode, state.read_text().splitlines()

    return launch


@pytest.mark.parametrize("crash", ["crash", "segv"])
def test_a_crash_in_kit_startup_starts_the_simulator_once_more(fake_simulator, monkeypatch, capsys, crash) -> None:
    # NVBug 7049218: on GB300 and GB10 about one start in 75 segfaults in the driver before any
    # workflow code runs; the same command then runs. Arena imports i4h's environments after Kit.
    monkeypatch.setenv("I4H_KIT_STARTUP_GUARD", "1")
    returncode, starts = fake_simulator(f"{crash},ready-0")
    assert returncode == 0
    assert len(starts) == 2
    assert all(start.endswith(".kit_started") for start in starts)
    assert "NVBug 7049218" in capsys.readouterr().err


def test_a_second_startup_crash_is_reported_not_retried_again(fake_simulator, monkeypatch, capsys) -> None:
    monkeypatch.setenv("I4H_KIT_STARTUP_GUARD", "1")
    returncode, starts = fake_simulator("crash,crash,0")
    assert (returncode, len(starts)) == (139, 2)
    assert "crashed again while Kit started" in capsys.readouterr().err


@pytest.mark.parametrize(
    "actions,argv",
    [
        # The workflow had started: Arena had imported i4h's environments.
        ("ready-crash,0", ()),
        # A recording was written before the crash, so a second start could not repeat the run.
        ("record,0", ("scissor_pick_and_place", "--rule-based", "--record")),
        # Isaac Lab's record_demos.py imports the environments before Kit starts: no marker to trust.
        ("crash,0", ("scissor_pick_and_place", "--teleop")),
        # Other failures are the run's own.
        ("1,0", ()),
    ],
)
def test_other_failures_are_not_restarted(fake_simulator, monkeypatch, actions, argv) -> None:
    monkeypatch.setenv("I4H_KIT_STARTUP_GUARD", "1")
    returncode, starts = fake_simulator(actions, *argv)
    assert len(starts) == 1
    assert returncode != 0


def test_without_the_guard_a_startup_crash_ends_the_run_as_before(fake_simulator, monkeypatch) -> None:
    monkeypatch.setenv("I4H_KIT_STARTUP_GUARD", "0")
    returncode, starts = fake_simulator("crash,0")
    assert (returncode, starts) == (139, ["1 "])  # one start, and the child is told of no marker


@pytest.mark.parametrize(
    "machine,setting,expected",
    [
        ("aarch64", None, True),
        ("x86_64", None, False),
        ("x86_64", "1", True),
        ("aarch64", "0", False),
        ("aarch64", "", True),
    ],
)
def test_the_startup_guard_is_on_by_default_only_on_aarch64(monkeypatch, machine, setting, expected) -> None:
    monkeypatch.setattr(run_workflow.platform, "machine", lambda: machine)
    if setting is None:
        monkeypatch.delenv("I4H_KIT_STARTUP_GUARD", raising=False)
    else:
        monkeypatch.setenv("I4H_KIT_STARTUP_GUARD", setting)
    assert run_workflow._startup_guard() is expected


def test_an_unreadable_startup_guard_setting_is_a_usage_error(monkeypatch) -> None:
    monkeypatch.setenv("I4H_KIT_STARTUP_GUARD", "yes")
    with pytest.raises(run_workflow.UsageError, match="I4H_KIT_STARTUP_GUARD must be 1 or 0"):
        run_workflow._startup_guard()


def test_the_environments_module_marks_that_kit_has_started() -> None:
    source = (ROOT / "arena" / "i4h_arena" / "environments.py").read_text()
    assert f'os.environ.get("{run_workflow.KIT_READY_FILE}")' in source


@pytest.fixture
def quick_watchdog(monkeypatch):
    monkeypatch.setenv("I4H_KIT_STARTUP_GUARD", "1")
    monkeypatch.setenv("I4H_KIT_STARTUP_TIMEOUT_S", "2")
    monkeypatch.setattr(run_workflow, "STARTUP_POLL_S", 0.05)


@pytest.mark.parametrize("argv", [(), ("scissor_pick_and_place", "--teleop")])
def test_a_simulator_stuck_in_kit_plugin_startup_is_stopped_and_started_again(
    fake_simulator, quick_watchdog, capsys, argv
) -> None:
    # NVBug 7042290: about one DGX Spark start in ten deadlocks in carbOnPluginPreStartup with two
    # threads and never ends; the same command then runs. Teleop starts hung the same way.
    returncode, starts = fake_simulator("hang,0", *argv)
    assert (returncode, len(starts)) == (0, 2)
    assert "NVBug 7042290" in capsys.readouterr().err


def test_a_second_stuck_start_is_stopped_and_reported(fake_simulator, quick_watchdog, capsys) -> None:
    returncode, starts = fake_simulator("hang,hang,0")
    assert (returncode, len(starts)) == (124, 2)
    assert "again made no progress" in capsys.readouterr().err


@pytest.mark.parametrize(
    "actions,argv",
    [
        # Arena has imported i4h's environments, so Kit has started.
        ("ready-quiet", ()),
        # Kit has run its threads; teleop has no marker to go by.
        ("busy-quiet", ("scissor_pick_and_place", "--teleop")),
        ("busy-quiet", ()),
    ],
)
def test_a_started_simulator_with_few_threads_is_never_stopped(fake_simulator, quick_watchdog, actions, argv) -> None:
    # Only Kit's startup is watched: a run that ends its threads while it shuts down, or waits
    # with few of them, is not a stuck start and is not run a second time.
    returncode, starts = fake_simulator(actions, *argv)
    assert (returncode, len(starts)) == (0, 1)


def test_a_simulator_that_runs_threads_is_waited_for_without_polling(monkeypatch) -> None:
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1)"])
    counts = iter([run_workflow.STARTED_THREADS + 1])
    monkeypatch.setattr(run_workflow, "_thread_count", lambda pid: next(counts))
    assert run_workflow._wait_for_simulator(process, 0.01) == 0


def test_without_the_guard_a_stuck_start_is_waited_for(monkeypatch) -> None:
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1)"])
    monkeypatch.setattr(run_workflow, "_thread_count", lambda pid: pytest.fail("no watchdog without the guard"))
    assert run_workflow._wait_for_simulator(process, None) == 0


@pytest.mark.parametrize("value", ["0", "-5", "soon"])
def test_an_unreadable_startup_timeout_is_a_usage_error(monkeypatch, value) -> None:
    monkeypatch.setenv("I4H_KIT_STARTUP_TIMEOUT_S", value)
    with pytest.raises(run_workflow.UsageError, match="I4H_KIT_STARTUP_TIMEOUT_S must be a positive number"):
        run_workflow._startup_timeout()


def test_the_startup_timeout_defaults_to_three_minutes(monkeypatch) -> None:
    monkeypatch.delenv("I4H_KIT_STARTUP_TIMEOUT_S", raising=False)
    assert run_workflow._startup_timeout() == 180.0


@pytest.mark.parametrize(
    "machine,exported,expected", [("aarch64", None, "4"), ("aarch64", "16", "16"), ("x86_64", None, None)]
)
def test_the_g1_controller_onnx_threads_are_capped_only_on_aarch64(monkeypatch, machine, exported, expected) -> None:
    # NVBug 7198525: ONNX Runtime's thread per core (72 per session on GB300) slowed every push_cart step.
    monkeypatch.setattr(run_workflow.platform, "machine", lambda: machine)
    if exported is None:
        monkeypatch.delenv("I4H_ORT_INTRA_OP_THREADS", raising=False)
    else:
        monkeypatch.setenv("I4H_ORT_INTRA_OP_THREADS", exported)
    assert run_workflow._arena_env({}).get("I4H_ORT_INTRA_OP_THREADS") == expected


def test_setup_applies_the_onnx_thread_patch() -> None:
    setup = (ROOT / "third_party" / "setup.sh").read_text()
    assert '"${THIRD_PARTY_DIR}/isaaclab_arena_wbc_onnx_threads.patch"' in setup


def test_navigation_replay_arguments_do_not_leak_shared_values_to_hydra(tmp_path):
    import argparse

    import h5py

    path = tmp_path / "demos.hdf5"
    with h5py.File(path, "w") as handle:
        handle.create_group("data").attrs["env_args"] = json.dumps({"catheter_backend": "numerical"})
    _schema2_recording(path)
    command = _plan("endoluminal_navigation", "--replay", str(path), "--episode", "0").command
    # Lab and Arena parse the same argv independently, then intersect unknown
    # tokens by value. Duplicate dataset paths and episode numbers must not
    # survive as spurious Hydra overrides after both parsers consume them.
    relevant = []
    names = {"--dataset_file", "--select_episodes", "--navigation_replay_file", "--navigation_replay_episode"}
    for index, token in enumerate(command):
        if token.split("=", 1)[0] in names:
            relevant.append(token)
            if "=" not in token:
                relevant.append(command[index + 1])
    lab = argparse.ArgumentParser()
    lab.add_argument("--dataset_file")
    lab.add_argument("--select_episodes", nargs="+", type=int)
    arena = argparse.ArgumentParser()
    arena.add_argument("--navigation_replay_file")
    arena.add_argument("--navigation_replay_episode", type=int)
    _, unknown_lab = lab.parse_known_args(relevant)
    _, unknown_arena = arena.parse_known_args(relevant)
    assert [value for value in unknown_lab if value in unknown_arena] == []


@pytest.mark.parametrize("options", [["--fluoro-backend", "slang"], ["--vessel-contrast"], ["--hu-to-mu", "linear"]])
def test_replay_rejects_explicit_sensor_configuration_mismatches(tmp_path, options):
    import h5py

    path = tmp_path / "demos.hdf5"
    with h5py.File(path, "w") as handle:
        handle.create_group("data").attrs["env_args"] = json.dumps({"catheter_backend": "numerical"})
    _schema2_recording(path, {"backend": "synthetic", "vessel_contrast": False, "hu_to_mu_preset": "interventional"})
    with pytest.raises(run_workflow.UsageError, match="recorded fluoroscopy configuration"):
        _plan("endoluminal_navigation", "--replay", str(path), "--episode", "0", *options)


def test_replay_fixture_needs_no_installed_simulator(tmp_path, monkeypatch):
    import h5py

    monkeypatch.setattr(run_workflow, "ARENA_PYTHON", tmp_path / "absent-arena/bin/python")
    path = tmp_path / "demos.hdf5"
    with h5py.File(path, "w") as handle:
        handle.create_group("data").attrs["env_args"] = json.dumps({"catheter_backend": "numerical"})
    _schema2_recording(path)
    plan = _plan("endoluminal_navigation", "--replay", str(path), "--episode", "0")
    assert plan.catheter_backend == "numerical"


@pytest.mark.parametrize("flag", ["--select_episodes", "--select_episode", "--select_e"])
def test_native_navigation_selection_reconstructs_the_selected_configuration(tmp_path, flag):
    import h5py
    import numpy as np

    path = tmp_path / "mixed.hdf5"
    _recording(path)
    _schema2_recording(path)
    with h5py.File(path, "a") as handle:
        group = handle["data"]
        handle.copy(group["demo_0"], group, name="demo_1")
        field = "demo_1/initial_state/navigation/host/episode_configuration"
        values = json.loads(group[field][0].tobytes())
        values["length_m"] = 0.6
        del group[field]
        group.create_dataset(field, data=np.frombuffer(json.dumps(values).encode(), np.uint8)[None])
    built = _plan("endoluminal_navigation", "--replay", str(path), "--", flag, "1")
    assert "--navigation_replay_episode=1" in built.command
    with pytest.raises(run_workflow.UsageError, match="different patients/configurations"):
        _plan("endoluminal_navigation", "--replay", str(path), "--", flag, "0", "1")
    with pytest.raises(run_workflow.UsageError, match="not both"):
        _plan("endoluminal_navigation", "--replay", str(path), "--episode", "0", "--", flag, "1")


def test_conflicting_import_error_is_reported_without_a_subprocess_traceback(monkeypatch, isolated_numerical_identity):
    def failure(*args, **kwargs):
        raise subprocess.CalledProcessError(
            1, args[0], stderr="Traceback (most recent call last):\nValueError: conflicting numerical installation\n"
        )

    monkeypatch.setattr(run_workflow.subprocess, "check_output", failure)
    with pytest.raises(run_workflow.UsageError, match="conflicting numerical installation") as raised:
        isolated_numerical_identity()
    assert "Traceback" not in str(raised.value)


def test_same_physics_recording_with_changed_workflows_is_rejected_before_launch(tmp_path):
    import h5py

    path = tmp_path / "changed.hdf5"
    _recording(path)
    _schema2_recording(path)
    with h5py.File(path, "a") as f:
        values = json.loads(f["data"].attrs["env_args"])
        values["workflows_source_sha256"] = "b" * 64
        f["data"].attrs["env_args"] = json.dumps(values)
    output = tmp_path / "never-started"
    with pytest.raises(run_workflow.UsageError, match="Workflows source.*original compatible"):
        _plan("endoluminal_navigation", "--replay", str(path), "--run-dir", str(output))
    assert not output.exists()


def test_old_numerical_append_is_rejected_without_publishing_new_provenance(tmp_path):
    import h5py

    path = tmp_path / "old.hdf5"
    with h5py.File(path, "w") as f:
        f.create_group("data").attrs["env_args"] = json.dumps({"catheter_backend": "numerical"})
    plan = _plan("endoluminal_navigation", "--mode", "demo", "--record", str(path))
    with pytest.raises(run_workflow.UsageError, match="lacks native Workflows source provenance"):
        run_workflow._write_recording_metadata(plan)
    assert not (tmp_path / "run.json").exists()
