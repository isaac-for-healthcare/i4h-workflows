# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The e2e driver runs the workflow through run.sh and grades with its scene's settings (NVBug 6941887)."""

from __future__ import annotations

import importlib.util
import shlex
import subprocess
import sys
from pathlib import Path

import h5py
import pytest

from i4h_common.manifest import load_scene_spec

WORKFLOWS_ROOT = Path(__file__).resolve().parent.parent
E2E = WORKFLOWS_ROOT / "scripts" / "e2e" / "run.sh"
PHANTOM = WORKFLOWS_ROOT / "arena" / "i4h_arena" / "scenes" / "manifest" / "panda_phantom.yaml"
SPEC = importlib.util.spec_from_file_location("i4h_run_workflow", WORKFLOWS_ROOT / "scripts" / "run_workflow.py")
run_workflow = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = run_workflow
SPEC.loader.exec_module(run_workflow)


def _run(tmp_path: Path, env: str, *options: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(E2E), "--env", env, "--dry-run", "--run-dir", str(tmp_path / "run"), *options],
        cwd=WORKFLOWS_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _dry_run(tmp_path: Path, env: str, *options: str) -> list[list[str]]:
    result = _run(tmp_path, env, *options)
    assert result.returncode == 0, result.stdout + result.stderr
    lines = [line[2:] for line in result.stdout.splitlines() if line.startswith("+ ")]
    return [shlex.split(line) for line in lines]


def _command(commands: list[list[str]], marker: str, occurrence: int = 0) -> list[str]:
    return [command for command in commands if marker in command][occurrence]


def _option(command: list[str], name: str) -> str | None:
    return command[command.index(name) + 1] if name in command else None


def test_the_liver_scan_is_graded_by_its_scenes_visible_criterion_over_both_cameras(tmp_path) -> None:
    declared = load_scene_spec(PHANTOM).annotate

    annotate = _command(_dry_run(tmp_path, "ultrasound_liver_scan"), "i4h-annotator")

    assert declared is not None
    assert _option(annotate, "--task") == declared.criterion
    assert _option(annotate, "--task") != "Perform a liver ultrasound."
    assert _option(annotate, "--camera") == "room,wrist"
    assert _option(annotate, "--judge") == "trajectory"


def test_the_liver_scan_counts_the_instants_its_probe_touches_the_phantom(tmp_path) -> None:
    """NVBug 7066075: a probe that touches down only at the end fails on the annotator's count."""
    declared = load_scene_spec(PHANTOM).annotate
    result = _run(tmp_path, "ultrasound_liver_scan")
    annotate = _command(_dry_run(tmp_path, "ultrasound_liver_scan"), "i4h-annotator")

    assert declared is not None and declared.state and 0.5 < declared.min_fraction < 1
    assert _option(annotate, "--state") == declared.state
    assert float(_option(annotate, "--min-fraction")) == declared.min_fraction
    assert f'state="{declared.state}" min_fraction={declared.min_fraction}' in result.stdout


def test_a_scene_without_a_state_is_graded_without_the_count(tmp_path) -> None:
    annotate = _command(_dry_run(tmp_path, "scissor_pick_and_place"), "i4h-annotator")

    assert "--state" not in annotate and "--min-fraction" not in annotate


def test_training_keeps_the_policy_prompt(tmp_path) -> None:
    convert = _command(_dry_run(tmp_path, "ultrasound_liver_scan"), "convert")

    assert _option(convert, "--task") == "Perform a liver ultrasound."
    assert _option(convert, "--robot") == "panda"


def _run_sh(commands: list[list[str]], option: str, occurrence: int = 0) -> list[str]:
    """The ``occurrence``-th ``./run.sh`` stage that passes ``option``, without ``./run.sh``."""
    return [command[1:] for command in commands if command[0] == "./run.sh" and option in command][occurrence]


def test_recording_runs_the_policy_mode_against_its_server(tmp_path) -> None:
    record = _run_sh(_dry_run(tmp_path, "ultrasound_liver_scan"), "--policy")
    built = run_workflow.plan(record)

    assert record[0] == "ultrasound_liver_scan"
    assert _option(record, "--record") == str(tmp_path / "run/data/recording.hdf5")
    assert "i4h_tasks.openpi_pi0.serve" in built.server
    assert _option(built.command, "--policy_type") == "i4h_arena.policies.pi0.LiverScanPi0Policy"
    assert _option(built.command, "--remote_port") == _option(built.server, "--port")
    assert _option(built.command, "--external_environment_class_path") == "i4h_arena.environments:PandaPhantom"
    assert _option(built.command, "--recorder_dataset_export_dir_path") == str(tmp_path / "run/data")
    assert _option(built.command, "--recorder_dataset_filename") == "recording"


def test_validation_serves_the_finetuned_checkpoint_headless(tmp_path) -> None:
    validate = _run_sh(_dry_run(tmp_path, "ultrasound_liver_scan"), "--policy", occurrence=1)
    built = run_workflow.plan(validate)

    assert _option(validate, "--checkpoint") == "<latest-checkpoint>"
    assert built.server[-2] == "--checkpoint" and built.server[-1].endswith("<latest-checkpoint>")
    assert "--viz" not in built.command
    assert _option(built.command, "--output_base_dir") == str(tmp_path / "run/validate/outputs")


def test_replay_uses_isaac_lab_with_the_same_environment(tmp_path) -> None:
    replay = _run_sh(_dry_run(tmp_path, "ultrasound_liver_scan"), "--replay")
    recording = Path(_option(replay, "--replay"))
    recording.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(recording, "w") as handle:
        handle.attrs["format_version"] = 1
        data = handle.create_group("data")
        data.attrs["env_args"] = '{"env_name": "panda_phantom"}'
        data.create_group("demo_0").create_dataset("actions", data=[[0.0]])
    command = run_workflow.plan(replay).command

    assert _option(replay, "--replay") == str(tmp_path / "run/data/filtered.hdf5")
    assert command[1].endswith("scripts/tools/replay_demos.py")
    assert _option(command, "--external_environment_class_path") == "i4h_arena.environments:PandaPhantom"
    assert _option(command, "--task") == "panda_phantom"
    assert _option(command, "--select_episodes") == "0"
    assert "--enable_cameras" not in command


@pytest.mark.parametrize("option", ["--policy", "--replay"])
def test_headless_closes_the_viewport_for_recording_and_replay(tmp_path, option) -> None:
    assert "--headless" not in _run_sh(_dry_run(tmp_path, "ultrasound_liver_scan"), option)
    assert "--headless" in _run_sh(_dry_run(tmp_path, "ultrasound_liver_scan", "--headless"), option)


def test_a_workflow_without_an_e2e_pipeline_is_refused(tmp_path) -> None:
    result = _run(tmp_path, "endoluminal_navigation")

    assert result.returncode == 2
    assert "has no e2e pipeline" in result.stderr


def test_the_scissors_validate_their_finetuned_checkpoint_with_the_n15_server(tmp_path) -> None:
    commands = _dry_run(tmp_path, "scissor_pick_and_place")
    record = run_workflow.plan(_run_sh(commands, "--policy"))
    validate = run_workflow.plan(_run_sh(commands, "--policy", occurrence=1))
    annotate = _command(commands, "i4h-annotator")

    assert "i4h_tasks.gr00t_n15.serve" in validate.server
    assert validate.server[-2] == "--model-path" and validate.server[-1].endswith("<latest-checkpoint>")
    assert _option(record.command, "--embodiment") == "so101_scissors"
    assert _option(record.command, "--external_environment_class_path") == "i4h_arena.environments:SoarmScissors"
    # A scene without annotate settings is graded against the policy prompt.
    assert annotate[annotate.index("i4h-annotator") + 1 : annotate.index("offline")] == [
        "--task",
        "Grip the scissors and put it into the tray",
    ]


def _e2e(*arguments: str, cwd: Path = WORKFLOWS_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(E2E), *arguments], cwd=cwd, capture_output=True, text=True, check=False)


@pytest.mark.parametrize("option", ["--env", "--run-dir"])
def test_an_option_without_its_value_names_the_option(option) -> None:
    """NVBug 7035741: the last option used to fail with a bash ``$2: unbound variable`` error."""
    for arguments in ([option], [option, "--dry-run"], [f"{option}="]):
        result = _e2e(*arguments)

        assert result.returncode == 2, result.stdout + result.stderr
        assert f"{option} needs a value" in result.stderr
        assert "unbound variable" not in result.stderr


@pytest.mark.parametrize(
    "arguments",
    [
        ["scissor_pick_and_place", "ultrasound_liver_scan"],
        ["--env", "scissor_pick_and_place", "ultrasound_liver_scan"],
        ["--env=scissor_pick_and_place", "--env", "ultrasound_liver_scan"],
    ],
)
def test_a_second_workflow_is_refused_not_substituted(arguments) -> None:
    """NVBug 7035741: the last workflow name used to replace the first without a word."""
    result = _e2e(*arguments, "--dry-run")

    assert result.returncode == 2, result.stdout + result.stderr
    assert "two workflows given" in result.stderr


def test_naming_the_same_workflow_twice_is_not_a_conflict(tmp_path) -> None:
    run_dir = str(tmp_path / "r")
    result = _e2e("scissor_pick_and_place", "--env", "scissor_pick_and_place", "--dry-run", "--run-dir", run_dir)

    assert result.returncode == 0, result.stdout + result.stderr


def test_a_relative_run_dir_is_relative_to_where_the_user_typed_it(tmp_path) -> None:
    """NVBug 7035808: run.sh used the caller's directory, the e2e driver and train.sh the repository root."""
    result = _e2e("--env", "scissor_pick_and_place", "--dry-run", "--run-dir", "rel_qa", cwd=tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert f"[e2e] run_dir={tmp_path}/rel_qa" in result.stdout
    assert not (WORKFLOWS_ROOT / "rel_qa").exists()


def test_the_default_run_dir_stays_under_the_repository(tmp_path) -> None:
    result = _e2e("--env", "scissor_pick_and_place", "--dry-run", cwd=tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert f"[e2e] run_dir={WORKFLOWS_ROOT}/runs/scissor_pick_and_place/" in result.stdout


def test_the_visualizer_is_tracked_and_its_stop_command_printed(tmp_path) -> None:
    """NVBug 7035709: the visualizer the run leaves serving was out of ./stop.sh's reach and its
    stop command was not printed."""
    result = _run(tmp_path, "scissor_pick_and_place")
    assert result.returncode == 0, result.stdout + result.stderr
    viz = _command(_dry_run(tmp_path, "scissor_pick_and_place"), "tools/dataset/scripts/viz.sh")
    assert _option(viz, "--track") == "scissor_pick_and_place"
    hints = [line for line in result.stdout.splitlines() if line.startswith("[e2e] the visualizer stays up")]
    assert len(hints) == 1, result.stdout
    assert "tools/dataset/scripts/viz.sh --stop --port <port>" in hints[0]
    assert f"--state-dir {tmp_path / 'run' / 'viz-state'}" in hints[0]
    assert hints[0].endswith("(or ./stop.sh scissor_pick_and_place)")


def test_without_the_visualizer_no_stop_command_is_printed(tmp_path) -> None:
    result = _run(tmp_path, "scissor_pick_and_place", "--skip-viz")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "viz.sh" not in result.stdout


def test_the_checkpoint_is_validated_over_enough_episodes_that_a_sound_run_does_not_exit_1(
    tmp_path, monkeypatch
) -> None:
    # NVBug 7198619: the smoke checkpoint wins about 40% of its episodes; with 3 episodes all fail about 1 run in 5.
    monkeypatch.delenv("VALIDATE_EPISODES", raising=False)  # test the default, not a developer's exported value
    validate = _run_sh(_dry_run(tmp_path, "scissor_pick_and_place"), "--policy", occurrence=1)

    episodes = int(_option(validate, "--episodes"))
    assert 0.6**episodes < 0.01
