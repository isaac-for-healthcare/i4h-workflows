# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""run.sh and stop.sh: workflow declarations, the commands they compose, and stopping."""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import json
import os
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


def _plan(*argv: str):
    return run_workflow.plan(list(argv))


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
        policy = spec.get("policy", "")
        if policy.startswith("i4h_arena."):
            module, _, cls = policy.rpartition(".")
            source = ROOT / "arena" / Path(*module.split(".")).with_suffix(".py")
            assert f"class {cls}(" in source.read_text(), f"{name} {mode}: no {policy}"
        if "server" in spec:
            assert spec["server"]["task"] in _served_tasks(spec["server"]["stack"]), f"{name} {mode}"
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
    ],
)
def test_a_malformed_declaration_is_named_not_a_traceback(tmp_path, text: str, message: str) -> None:
    declared = _declare(tmp_path, "laparoscopic-robotics", "broken", text)
    with pytest.raises(run_workflow.UsageError, match=message) as raised:
        run_workflow.load_workflows(tmp_path)
    assert str(raised.value).startswith(str(declared))


@pytest.mark.parametrize("second", ["scene: soarm_scissors\n", "scene: [\n"])
def test_a_workflow_id_declared_twice_names_both_files(tmp_path, second: str) -> None:
    """run.sh finds a workflow by its id alone, so a second declaration must not silently replace the first."""
    first = _declare(tmp_path, "laparoscopic-robotics", "same", "scene: psm_reach\n")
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
            if name in ("endoluminal_navigation", "endoluminal_navigation_arm"):
                argv += ["--catheter-backend", "legacy"]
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


def test_recording_paths_follow_the_caller(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("I4H_CALLER_CWD", str(tmp_path))
    built = _plan("surgical_reach_psm", "--rule-based", "--record", "out/verify.hdf5", "--headless")
    command = built.command
    assert command[command.index("--recorder_dataset_export_dir_path") + 1] == str(tmp_path / "out")
    assert command[command.index("--recorder_dataset_filename") + 1] == "verify"
    assert "--viz" not in command
    default = _plan("surgical_reach_psm", "--rule-based", "--record", "--run-dir", "r")
    assert default.record == tmp_path / "r" / "demos.hdf5"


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
@pytest.mark.parametrize("backend", ["legacy", "numerical"])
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
    built = _plan("surgical_reach_psm")
    assert built.mode == "idle"
    assert built.command[built.command.index("--policy_type") + 1] == run_workflow.HOLD_POLICY


def test_a_bare_scene_can_be_viewed_but_not_controlled() -> None:
    built = _plan("psm_reach", "--live")
    assert built.command[built.command.index("--policy_type") + 1] == run_workflow.HOLD_POLICY
    assert any(arg.startswith("--kit_args=") for arg in built.command)
    with pytest.raises(run_workflow.UsageError, match="no mode 'rule-based'"):
        _plan("psm_reach", "--rule-based")


def test_a_bare_scene_runs_with_the_presets_and_environment_of_its_workflow() -> None:
    built = _plan("g1_tablecloth", "--headless")
    assert built.command[built.command.index("--presets") + 1] == "newton"
    with pytest.raises(run_workflow.UsageError, match="runs only with --presets newton, not physx"):
        _plan("h2_tablecloth", "--presets", "physx")
    assert "--presets" not in _plan("psm_reach").command


def test_a_bare_scene_takes_only_what_all_its_workflows_agree_on(monkeypatch) -> None:
    declared = {
        "a": run_workflow.Workflow(name="a", scene="psm_reach", presets=["newton"], env={"X": "1", "Y": "1"}),
        "b": run_workflow.Workflow(name="b", scene="psm_reach", presets=["physx"], env={"X": "1", "Y": "2"}),
    }
    monkeypatch.setattr(run_workflow, "load_workflows", lambda: declared)

    bare = run_workflow.resolve("psm_reach")

    assert bare.presets == []
    assert bare.env == {"X": "1"}


@pytest.mark.parametrize("option", ["--attempts", "--record-failures", "--prompt", "--python-server"])
def test_retired_options_say_what_replaces_them(option: str) -> None:
    with pytest.raises(run_workflow.UsageError, match="no longer supported"):
        _plan("surgical_reach_psm", option, "x")


def test_a_negative_episode_step_cap_is_refused_but_zero_and_the_budget_are_kept(capsys) -> None:
    with pytest.raises(run_workflow.UsageError, match="--episode-steps must be 0 .* not -1"):
        _plan("surgical_reach_psm", "--rule-based", "--episode-steps", "-1")
    assert run_workflow.main(["surgical_reach_psm", "--rule-based", "--dry-run", "--episode-steps", "-1"]) == 2
    assert capsys.readouterr().err.startswith("run.sh: --episode-steps")
    for steps in ("0", "150"):
        command = _plan("surgical_reach_psm", "--rule-based", "--episode-steps", steps).command
        assert command[command.index("--episode_steps") + 1] == steps


@pytest.mark.parametrize(
    "options",
    [
        ["--episode-steps", "151"],
        ["--timesteps", "100000"],
        ["--", "--episode_steps", "151"],
        ["--", "--episode_steps=151"],
    ],
)
def test_above_budget_cap_is_refused_before_any_run_directory_exists(tmp_path, capsys, options):
    output = tmp_path / "must-not-exist"
    result = run_workflow.main(["surgical_reach_psm", "--rule-based", "--dry-run", "--run-dir", str(output), *options])
    assert result == 2
    assert "150-step budget" in capsys.readouterr().err
    assert not output.exists()


def test_replay_can_match_a_recording_longer_than_the_scene_budget(tmp_path):
    recording = tmp_path / "long.hdf5"
    recording.touch()
    built = _plan("surgical_reach_psm", "--replay", str(recording), "--episode-steps", "1000")
    assert built.command[built.command.index("--episode_steps") + 1] == "1000"


def test_explicit_cuda_device_is_validated_before_the_launcher_can_start(monkeypatch, tmp_path, capsys):
    from i4h_common import gpu

    def reject(device, python):
        assert device == "cuda:9"
        assert python == run_workflow.ARENA_PYTHON
        raise ValueError("device 'cuda:9' is unavailable: the selected runtime sees 2 CUDA device(s)")

    monkeypatch.setattr(gpu, "validate_cuda_device", reject)
    output = tmp_path / "must-not-exist"
    assert (
        run_workflow.main(["surgical_reach_psm", "--rule-based", "--device", "cuda:9", "--run-dir", str(output)]) == 2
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
        _plan("surgical_reach_psm", "--rule-based", "--presets", value)
    assert raised.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["slangg", ""])
def test_an_unknown_fluoroscopy_backend_is_refused_before_launch(value: str) -> None:
    with pytest.raises(run_workflow.UsageError, match="--fluoro-backend takes synthetic or slang"):
        _plan("endoluminal_navigation", "--mode", "demo", "--fluoro-backend", value)
    command = _plan("endoluminal_navigation", "--mode", "demo", "--fluoro-backend", "slang").command
    assert command[command.index("--fluoro_backend") + 1] == "slang"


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
    assert _plan("psm_reach", "--envs", "4").command.count("--num_envs") == 1  # No limit declared.


@pytest.mark.parametrize("argv", [["lint"], ["lint", "--all"], ["lint", "surgical_reach_psm"]])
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
    built = _plan("surgical_reach_psm", "--rule-based", "--episodes", "2", "--run-dir", str(tmp_path))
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
    built = _plan("surgical_reach_psm", "--rule-based", "--episodes", "3", "--run-dir", str(tmp_path))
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


def test_stop_ends_only_the_runs_this_checkout_recorded(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(run_workflow, "PID_DIR", tmp_path)
    ours = subprocess.Popen(["sleep", "60"], start_new_session=True)
    theirs = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        (tmp_path / f"surgical_reach_psm.{os.getpid() + 10_000_000}").write_text(f"{ours.pid}\n")
        assert run_workflow.stop("all") == 0
        deadline = time.monotonic() + 10
        while ours.poll() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        assert ours.poll() is not None
        assert theirs.poll() is None
        assert not list(tmp_path.iterdir())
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


def _orphan() -> int:
    """A ``sleep`` in its own session whose parent has exited, as run.sh's processes are to stop.sh."""
    spawn = (
        "import subprocess; "
        "print(subprocess.Popen(['sleep', '60'], start_new_session=True,"
        " stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid)"
    )
    return int(subprocess.run([sys.executable, "-c", spawn], capture_output=True, text=True, check=True).stdout)


def test_stop_asks_the_launcher_first(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(run_workflow, "PID_DIR", tmp_path)
    launcher, group = _orphan(), _orphan()
    try:
        (tmp_path / f"surgical_reach_psm.{launcher}").write_text(f"{group}\n")
        started = time.monotonic()
        assert run_workflow.stop("surgical_reach_psm") == 0
        assert time.monotonic() - started < 10.0
        assert not run_workflow._running(launcher)
        assert not run_workflow._running(group)
    finally:
        for pid in (launcher, group):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pid, signal.SIGKILL)


def test_replay_names_a_missing_recording_before_anything_starts(tmp_path) -> None:
    with pytest.raises(run_workflow.UsageError, match="no recording at"):
        _plan("surgical_reach_psm", "--replay", str(tmp_path / "absent.hdf5"))


def test_declared_tool_path_is_independent_of_checkout_globbing(tmp_path, monkeypatch):
    from i4h_common.paths import package_source

    declared = package_source("isaaclab-dev", ROOT) / "scripts/tools"
    assert str(declared / "record_demos.py") in _plan("scissor_pick_and_place", "--teleop").command
    pinned = tmp_path / "pinned/scripts/tools"
    monkeypatch.setattr("i4h_common.paths.package_source", lambda *args: pinned.parent.parent)
    assert _plan("scissor_pick_and_place", "--teleop").command[1] == str(pinned / "record_demos.py")
    recording = tmp_path / "input.hdf5"
    recording.touch()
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

    first = _plan("surgical_reach_psm", "--rule-based", "--record", "--run-dir", str(tmp_path / "20261120_120000"))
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
        "surgical_reach_psm",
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
    built = _plan("surgical_reach_psm", "--rule-based", "--run-dir", str(original), "--record", str(explicit))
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
    assert _plan("surgical_reach_psm", "--rule-based").mode == "rule-based"
    with pytest.raises(run_workflow.UsageError, match="declare a valid path source for isaaclab-dev"):
        _plan("scissor_pick_and_place", "--teleop")


@pytest.mark.parametrize("teleop", [True, False])
def test_default_record_tracks_automatic_and_explicit_paths(teleop, tmp_path):
    mode = ["--teleop", "--record"] if teleop else ["--rule-based", "--record"]
    workflow = "scissor_pick_and_place" if teleop else "surgical_reach_psm"
    assert _plan(workflow, *mode).default_record
    explicit = ["--teleop", "--record"] if teleop else mode
    assert not _plan(workflow, *explicit, str(tmp_path / "explicit.hdf5")).default_record


@pytest.mark.parametrize("workflow", ["endoluminal_navigation", "endoluminal_navigation_arm"])
def test_backend_is_forwarded_through_every_navigation_mode(workflow, tmp_path):
    import h5py

    source = tmp_path / "legacy.hdf5"
    with h5py.File(source, "w") as handle:
        handle.create_group("data").attrs["env_args"] = json.dumps({"catheter_backend": "legacy"})
    for mode in WORKFLOWS[workflow].mode_names():
        args = [workflow, "--catheter-backend", "legacy"]
        args += ["--replay", str(source)] if mode == "replay" else ["--mode", mode]
        if WORKFLOWS[workflow].modes.get(mode, {}).get("checkpoint"):
            args += ["--checkpoint", "/tmp/checkpoint"]
        built = _plan(*args)
        assert built.catheter_backend == "legacy"
        offset = built.command.index("--catheter_backend")
        assert built.command[offset + 1] == "legacy"


@pytest.mark.parametrize(
    "workflow,expected", [("endoluminal_navigation", "numerical"), ("endoluminal_navigation_arm", "legacy")]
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


def test_a_patient_per_environment_needs_the_legacy_solver(tmp_path):
    twins = [str(tmp_path / f"twin_{index}.yaml") for index in range(2)]
    per_env = ["--num-envs", "2", "--patient-twin", twins[0], "--patient-twin", twins[1]]

    with pytest.raises(run_workflow.UsageError, match="--catheter-backend legacy"):
        _plan("endoluminal_navigation", "--mode", "demo", *per_env)
    built = _plan("endoluminal_navigation", "--mode", "demo", "--catheter-backend", "legacy", *per_env)
    assert built.catheter_backend == "legacy"


def test_recording_conflict_is_rejected_before_publishing_sidecar(tmp_path, monkeypatch):
    import h5py

    monkeypatch.setattr(run_workflow, "installed_numerical_revision", lambda: "candidate")
    source = tmp_path / "demos.hdf5"
    with h5py.File(source, "w") as handle:
        handle.create_group("data").attrs["env_args"] = json.dumps({"catheter_backend": "legacy"})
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
        (pids / f"example.{os.getpid() + 10_000_000}").write_text(f"{child.pid}\n")
        result = subprocess.run(
            [str(checkout / "stop.sh"), "all"],
            env={**os.environ, "PATH": f"{binaries}:/usr/bin:/bin", "I4H_PID_DIR": str(pids)},
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert result.returncode == 0, result.stderr
        child.wait(timeout=5)
        assert not list(pids.iterdir())
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_legacy_recording_metadata_needs_no_numerical_installation(tmp_path, monkeypatch):
    def unavailable():
        raise AssertionError("legacy must not discover Numerical Sim")

    monkeypatch.setattr(run_workflow, "installed_numerical_revision", unavailable)
    built = _plan(
        "endoluminal_navigation",
        "--mode",
        "demo",
        "--catheter-backend",
        "legacy",
        "--record",
        str(tmp_path / "legacy.hdf5"),
    )
    run_workflow._write_recording_metadata(built)
    metadata = json.loads((tmp_path / "run.json").read_text())
    assert metadata["catheter_backend"] == "legacy"
    assert metadata["numerical_sim_revision"] is None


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
    built = _plan("endoluminal_navigation", "--replay", str(path), *(["--fluoro-device", override] if override else []))
    assert built.env["I4H_FLUORO_DEVICE_REQUEST"] == expected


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
        "legacy",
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
    argv = ["surgical_reach_psm", "--rule-based", "--headless", "--run-dir", str(tmp_path / "run")]
    plain = _plan(*argv)
    built = _plan(*argv, "--nsys-range")
    assert plain.command[1:3] == ["-m", "isaaclab_arena.evaluation.policy_runner"]
    assert "I4H_NSYS_WARMUP" not in plain.env
    assert built.command[1:3] == ["-m", "i4h_arena.profiling"]
    assert built.command[3:] == plain.command[3:]
    assert built.env["I4H_NSYS_WARMUP"] == str(run_workflow.NSYS_WARMUP_STEPS)
    warm = _plan("surgical_reach_psm", "--rule-based", "--nsys-range", "--nsys-warmup=50")
    assert warm.env["I4H_NSYS_WARMUP"] == "50"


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
        _plan("surgical_reach_psm", *argv)


def test_nsys_range_cannot_profile_teleoperation():
    with pytest.raises(run_workflow.UsageError, match="record_demos.py"):
        _plan("scissor_pick_and_place", "--teleop", "--nsys-range")


def test_nsys_range_cannot_profile_a_replay(tmp_path):
    recording = tmp_path / "demos.hdf5"
    recording.write_bytes(b"")
    with pytest.raises(run_workflow.UsageError, match="replay_demos.py"):
        _plan("surgical_reach_psm", "--replay", str(recording), "--nsys-range")


@pytest.mark.parametrize("record", [[], ["replay.hdf5"]])
def test_record_cannot_capture_a_replay(tmp_path, record):
    recording = tmp_path / "demos.hdf5"
    recording.write_bytes(b"")
    with pytest.raises(run_workflow.UsageError, match="--record does not apply to --replay"):
        _plan("surgical_reach_psm", "--replay", str(recording), "--record", *record)


def test_numerical_mounted_arm_requires_a_twin_before_launch():
    with pytest.raises(run_workflow.UsageError, match="requires --patient-twin.*legacy"):
        _plan("endoluminal_navigation_arm", "--mode", "demo", "--catheter-backend", "numerical")


def test_replay_accepts_null_optional_hash_lists_but_rejects_changed_anatomy(tmp_path, monkeypatch):
    import hashlib

    import h5py

    twin = tmp_path / "patient.yaml"
    twin.write_text("patient")
    record = tmp_path / "demos.hdf5"
    with h5py.File(record, "w") as f:
        f.create_group("data").attrs["env_args"] = json.dumps(
            dict(
                catheter_backend="numerical",
                numerical_sim_revision="recorded",
                continuation_schema_version=1,
                patient_twin=str(twin),
                patient_twin_sha256=hashlib.sha256(twin.read_bytes()).hexdigest(),
                patient_twins=None,
                patient_twin_sha256s=None,
            )
        )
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
            dict(catheter_backend="numerical", numerical_sim_revision="recorded123", continuation_schema_version=1)
        )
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
            f.create_group("data").attrs["env_args"] = json.dumps({"catheter_backend": "legacy"})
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
    for value in ("legacy", "numerical", "--catheter-backend legacy", "--record", "--run-dir"):
        assert value in message


def test_replay_does_not_ignore_an_explicit_empty_hash_list(tmp_path, monkeypatch):
    import hashlib

    import h5py

    twin = tmp_path / "patient.yaml"
    twin.write_text("patient")
    path = tmp_path / "demos.hdf5"
    with h5py.File(path, "w") as f:
        f.create_group("data").attrs["env_args"] = json.dumps(
            dict(
                catheter_backend="legacy",
                patient_twin=str(twin),
                patient_twin_sha256=hashlib.sha256(twin.read_bytes()).hexdigest(),
                patient_twin_sha256s=[],
            )
        )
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
        command = _plan("psm_reach", "--live", "--", *passthrough).command
        assert _kit_args(command) == [" ".join([run_workflow.DL_DENOISER_OFF, run_workflow.LIVE_KIT_ARGS, caller])]
        assert f"--kit_args={caller}" not in command


@pytest.mark.parametrize("argv", [("ultrasound_liver_scan", "--headless"), ("psm_reach", "--live")])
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


def test_without_nvidia_smi_nothing_is_added(monkeypatch) -> None:
    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(run_workflow.subprocess, "run", missing)
    assert run_workflow._gpu_compute_capabilities() == []
    assert run_workflow._needs_dl_denoiser_off() is False
