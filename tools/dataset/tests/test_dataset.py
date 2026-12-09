# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from i4h_common.config import available_robots, get_robot_config
from i4h_tools.dataset.cli import (
    G1_POLICY_JOINT_ORDER,
    G1_SIM_JOINT_ORDER,
    G1_WBC_ACTION_NAMES,
    _column_names,
    _g1_columns_in_sim_order,
    _g1_policy_order_names,
    _g1_to_policy_joint_order,
    _g1_wbc_policy_actions,
    _require_declarable_modality,
    _to_policy_joint_coordinates,
    _translation,
    _uses_declared_modality,
    _uses_g1_wbc_modality,
    _write_dataset_stats,
    _write_g1_wbc_modality,
    _write_split_modality,
    build_parser,
    convert,
)


def test_viz_script_resolves_promoted_repository_root() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "viz.sh"
    assignment = next(line for line in script.read_text(encoding="utf-8").splitlines() if line.startswith("REPO_ROOT="))
    relative = assignment.split('${BASH_SOURCE[0]}")/', 1)[1].split('" && pwd)', 1)[0]

    assert (script.parent / relative).resolve() == Path(__file__).resolve().parents[3]


#: Stands in for ``uv run python -m lerobot.scripts.visualize_dataset_html ... --port N``: serves
#: the port with the same command line, as the real server's ``uv`` process has.
FAKE_VIZ_UV = """#!/bin/bash
port=""
while [ $# -gt 0 ]; do [ "$1" = --port ] && port="$2"; shift; done
python3 -m http.server --bind 127.0.0.1 "$port"
"""


def _free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _listening(port: int) -> bool:
    import socket

    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _viz_checkout(tmp_path):
    """viz.sh, stop.sh and the launcher in a checkout of their own, a fake uv and a dataset."""
    import os
    import shutil

    root = Path(__file__).resolve().parents[3]
    checkout = tmp_path / "checkout"
    for name in ("tools/dataset/scripts/viz.sh", "scripts/run_workflow.py", "stop.sh"):
        (checkout / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, checkout / name)
    (checkout / "tools/dataset/.venv").mkdir()
    dataset = tmp_path / "data" / "demo"
    (dataset / "meta").mkdir(parents=True)
    binaries = tmp_path / "bin"
    binaries.mkdir()
    (binaries / "uv").write_text(FAKE_VIZ_UV)
    (binaries / "uv").chmod(0o755)
    env = {**os.environ, "PATH": f"{binaries}:{os.environ['PATH']}", "I4H_PID_DIR": str(tmp_path / "pids")}
    return checkout, dataset, env


def _viz(checkout, env, *args):
    import subprocess

    return subprocess.run(
        ["bash", str(checkout / "tools/dataset/scripts/viz.sh"), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )


def _wait_closed(port: int) -> bool:
    import time

    deadline = time.monotonic() + 15
    while _listening(port) and time.monotonic() < deadline:
        time.sleep(0.1)
    return not _listening(port)


def _alive(pid: int) -> bool:
    stat = Path(f"/proc/{pid}/stat")
    return stat.exists() and stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"


def _kill_group(pid: int) -> None:
    import contextlib
    import os
    import signal

    with contextlib.suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGKILL)


@pytest.mark.parametrize("track", [True, False], ids=["tracked", "untracked"])
def test_viz_sh_tracked_server_is_stopped_by_stop_sh(tmp_path, track) -> None:
    """NVBug 7035709: ./stop.sh all left the e2e run's visualizer serving."""
    import subprocess

    checkout, dataset, env = _viz_checkout(tmp_path)
    state, port = tmp_path / "state", _free_port()
    tracking = ["--track", "e2e_wf"] if track else []
    started = _viz(checkout, env, str(dataset), "--state-dir", str(state), "--port", str(port), *tracking)
    assert started.returncode == 0, started.stdout + started.stderr
    pid = int((state / f"lerobot-viz.{port}.pid").read_text())
    try:
        assert _listening(port)
        entries = sorted(path.name for path in (tmp_path / "pids").glob("[!.]*"))
        assert entries == ([f"e2e_wf.{pid}"] if track else [])
        if track:
            assert "stop.sh e2e_wf" in started.stdout
        stopped = subprocess.run(
            [str(checkout / "stop.sh"), "all"], env=env, capture_output=True, text=True, timeout=60, check=True
        )
        if track:
            assert "stopped 1 process group(s)" in stopped.stdout
            assert _wait_closed(port)
            assert not _alive(pid)
            assert not list((tmp_path / "pids").glob("[!.]*"))
        else:
            # Started by hand it is left alone, and viz.sh --stop still stops it.
            assert _listening(port) and _alive(pid)
            assert "stopped pid" in _viz(checkout, env, "--stop", "--port", str(port), "--state-dir", str(state)).stdout
            assert _wait_closed(port)
    finally:
        _kill_group(pid)


def test_viz_stop_refuses_a_reused_pid(tmp_path) -> None:
    """A viz.sh pid file whose PID now belongs to another process must not get it killed."""
    import subprocess
    import sys

    checkout, _, env = _viz_checkout(tmp_path)
    state, port = tmp_path / "state", _free_port()
    state.mkdir()
    spawn = (
        "import subprocess; print(subprocess.Popen(['sleep', '60'], start_new_session=True,"
        " stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid)"
    )
    unrelated = int(subprocess.run([sys.executable, "-c", spawn], capture_output=True, text=True, check=True).stdout)
    try:
        (state / f"lerobot-viz.{port}.pid").write_text(f"{unrelated}\n")
        result = _viz(checkout, env, "--stop", "--port", str(port), "--state-dir", str(state))
        assert "removing stale pid file" in result.stdout
        assert _alive(unrelated)
        assert not (state / f"lerobot-viz.{port}.pid").exists()
    finally:
        _kill_group(unrelated)


def test_column_names_use_exact_descriptor() -> None:
    config = SimpleNamespace(name="arm", action_names=("a", "b"), state_names=("s",))
    assert _column_names(config, "action", 2) == ["a", "b"]


def test_convert_defaults_to_decord_compatible_video() -> None:
    args = build_parser().parse_args(["convert", "input.hdf5", "output", "--robot", "g1"])
    assert args.video_codec == "h264"


def test_convert_takes_several_recordings_into_one_dataset() -> None:
    args = build_parser().parse_args(["convert", "a.hdf5", "b.hdf5", "c.hdf5", "out", "--robot", "catheter"])

    assert args.input == [Path("a.hdf5"), Path("b.hdf5"), Path("c.hdf5")]
    assert args.output == Path("out")


def test_convert_rejects_one_twin_for_several_recordings() -> None:
    # One manifest cannot describe two anatomies, and silently measuring the
    # second recording's goal columns against the first one's route would
    # mislabel it rather than fail.
    with pytest.raises(ValueError, match="cannot describe several recordings"):
        convert([Path("a.hdf5"), Path("b.hdf5")], Path("out"), robot="catheter", patient_twin=Path("twin.yaml"))


def test_convert_takes_one_twin_per_recording() -> None:
    args = build_parser().parse_args(
        ["convert", "a.hdf5", "b.hdf5", "out", "--robot", "catheter", "--patient-twin", "s1.yaml", "s2.yaml"]
    )

    assert args.patient_twin == [Path("s1.yaml"), Path("s2.yaml")]


def test_translation_counts_motion_in_either_direction() -> None:
    demo = {
        "obs/robot_pos": np.array(
            [
                [1.8, 0.0, 0.78],
                [0.8, 0.0, 0.78],
            ],
            dtype=np.float32,
        )
    }
    dx, dy, total = _translation(demo)
    assert dx == pytest.approx(-1.0)
    assert dy == pytest.approx(0.0)
    assert total == pytest.approx(1.0)


def test_column_names_append_g1_wbc_tail() -> None:
    joints = tuple(f"joint_{index}" for index in range(43))
    config = SimpleNamespace(name="g1", action_names=joints, state_names=joints)
    assert _column_names(config, "action", 50) == [*joints, *G1_WBC_ACTION_NAMES]


def test_column_names_fall_back_to_positions() -> None:
    config = SimpleNamespace(name="panda", action_names=(), state_names=())
    assert _column_names(config, "state", 3) == ["state_0", "state_1", "state_2"]


def test_star_descriptor_names_its_ee_pose_action(caplog) -> None:
    """star_reach records the 7-D absolute IK tool-tip pose, not joint positions (NVBug 7035866)."""
    with caplog.at_level(logging.WARNING, logger="i4h_tools.dataset"):
        names = _column_names(get_robot_config("star"), "action", 7)

    assert names == ["ee.x", "ee.y", "ee.z", "ee.qx", "ee.qy", "ee.qz", "ee.qw"]
    assert "positional names" not in caplog.text


def test_psm_seven_column_recordings_do_not_guess_the_controller(caplog) -> None:
    """Reach poses and lift joint-plus-gripper commands both have seven columns."""
    with caplog.at_level(logging.WARNING, logger="i4h_tools.dataset"):
        names = _column_names(get_robot_config("dvrk_psm"), "action", 7)

    assert names == [f"action_{i}" for i in range(7)]
    assert "dvrk_psm" in caplog.text
    assert "positional names" in caplog.text


def test_psm_eight_column_pose_recordings_keep_their_labels(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="i4h_tools.dataset"):
        names = _column_names(get_robot_config("dvrk_psm"), "action", 8)

    pose = ["ee.x", "ee.y", "ee.z", "ee.qx", "ee.qy", "ee.qz", "ee.qw"]
    assert names == [*pose, "gripper"]
    assert "positional names" not in caplog.text


def test_star_joint_recordings_keep_their_joint_labels(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="i4h_tools.dataset"):
        config = get_robot_config("star")
        names = _column_names(config, "action", 8)

    expected = [*(f"star_joint_{i}.pos" for i in range(1, 8)), "endo360_joint_1.pos"]
    assert names == expected
    assert _column_names(config, "state", 8) == expected
    assert "positional names" not in caplog.text


def test_action_width_labels_must_match_the_recorded_width() -> None:
    config = SimpleNamespace(name="arm", extra={"action_names_by_width": {2: ["only_one"]}})
    with pytest.raises(ValueError, match=r"action_names_by_width\[2\] must contain 2 names"):
        _column_names(config, "action", 2)


def test_unknown_star_action_width_keeps_the_positional_fallback(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="i4h_tools.dataset"):
        names = _column_names(get_robot_config("star"), "action", 6)
    assert names == [f"action_{i}" for i in range(6)]
    assert "positional names" in caplog.text


def test_g1_wbc_policy_actions_lift_teleop_contract() -> None:
    actions = np.zeros((2, 23), dtype=np.float32)
    actions[:, 16:23] = np.array([0.3, -0.1, 0.2, 0.75, 0.01, 0.02, 0.03], dtype=np.float32)
    states = np.arange(86, dtype=np.float32).reshape(2, 43)
    mapped = _g1_wbc_policy_actions(actions, states)
    assert mapped.shape == (2, 50)
    assert np.array_equal(mapped[:, :43], states)
    assert np.array_equal(mapped[:, 43:50], actions[:, 16:23])


def test_policy_joint_coordinates_apply_declared_calibration() -> None:
    config = SimpleNamespace(
        name="arm",
        isaaclab_joint_pos_limit_range=((-180.0, 180.0), (-90.0, 90.0)),
        lerobot_joint_pos_limit_range=((-100.0, 100.0), (0.0, 100.0)),
    )
    values = np.array([[0.0, -np.pi / 2], [np.pi, np.pi / 2]], dtype=np.float32)
    converted = _to_policy_joint_coordinates(values, config)
    np.testing.assert_allclose(converted, [[0.0, 0.0], [100.0, 100.0]], atol=1e-5)


def test_policy_joint_coordinates_leave_non_joint_tail_contract_unchanged() -> None:
    config = SimpleNamespace(
        name="mobile_arm",
        isaaclab_joint_pos_limit_range=((-180.0, 180.0),),
        lerobot_joint_pos_limit_range=((-100.0, 100.0),),
    )
    values = np.array([[0.0, 0.5]], dtype=np.float32)
    assert _to_policy_joint_coordinates(values, config) is values


def test_write_g1_wbc_modality(tmp_path) -> None:
    (tmp_path / "meta").mkdir()
    path = _write_g1_wbc_modality(tmp_path, cameras=("head",))
    content = path.read_text()
    assert '"left_arm"' in content
    assert '"navigate_command"' in content
    assert '"observation.images.head"' in content


def test_g1_modality_names_only_the_recorded_cameras(tmp_path) -> None:
    """NVBug 6925769: a ``room`` entry for a head-only recording broke GR00T's first batch."""
    (tmp_path / "meta").mkdir()

    video = json.loads(_write_g1_wbc_modality(tmp_path, cameras=("head",)).read_text())["video"]

    assert video == {"ego_view": {"original_key": "observation.images.head"}}


def test_g1_modality_keeps_a_recorded_room_camera(tmp_path) -> None:
    (tmp_path / "meta").mkdir()

    video = json.loads(_write_g1_wbc_modality(tmp_path, cameras=("head", "room")).read_text())["video"]

    assert video == {
        "ego_view": {"original_key": "observation.images.head"},
        "room": {"original_key": "observation.images.room"},
    }


def test_g1_modality_names_the_arena_head_camera_ego_view(tmp_path) -> None:
    """Arena-native G1 recordings name the head camera robot_head_cam; N1.6 asks for ego_view (NVBug 7176540)."""
    (tmp_path / "meta").mkdir()

    video = json.loads(_write_g1_wbc_modality(tmp_path, cameras=("robot_head_cam",)).read_text())["video"]

    assert video == {"ego_view": {"original_key": "observation.images.robot_head_cam"}}


def test_g1_modality_without_cameras_has_no_video(tmp_path) -> None:
    (tmp_path / "meta").mkdir()

    assert json.loads(_write_g1_wbc_modality(tmp_path, cameras=()).read_text())["video"] == {}


def test_write_declared_so101_modality(tmp_path) -> None:
    (tmp_path / "meta").mkdir()
    config = SimpleNamespace(
        state_split=(("single_arm", 0, 5), ("gripper", 5, 6)),
        action_split=(("single_arm", 0, 5), ("gripper", 5, 6)),
    )

    assert _uses_declared_modality(config=config, state_width=6, action_width=6)
    path = _write_split_modality(tmp_path, config=config, cameras=("room", "wrist"))
    content = path.read_text()
    assert '"single_arm"' in content
    assert '"gripper"' in content
    assert '"observation.images.room"' in content
    assert '"observation.images.wrist"' in content


def test_declared_modality_requires_complete_tensor_coverage() -> None:
    config = SimpleNamespace(
        state_split=(("arm", 0, 5),),
        action_split=(("arm", 0, 5),),
    )
    assert not _uses_declared_modality(config=config, state_width=6, action_width=5)


@pytest.mark.parametrize(
    "robot",
    [
        robot
        for robot in available_robots()
        if get_robot_config(robot).state_split or get_robot_config(robot).action_split
    ],
)
def test_declared_splits_tile_the_named_columns(robot: str) -> None:
    """A descriptor declaring GR00T splits converts a recording of its own named columns.

    The guard wants both splits once either is declared, so the tablecloth G1 Inspire
    and H2 Sharpa, which declared only ``action_split``, converted nothing.
    """
    config = get_robot_config(robot)

    _require_declarable_modality(
        config=config,
        robot=robot,
        state_width=len(config.state_names),
        action_width=len(config.action_names),
    )


@pytest.mark.parametrize(
    ("robot", "state_width", "action_width", "expected"),
    [
        ("g1", 43, 50, True),
        ("g1", 43, 23, False),
        ("g1", 50, 50, False),
        ("so101", 43, 50, False),
    ],
)
def test_uses_g1_wbc_modality(
    robot: str,
    state_width: int,
    action_width: int,
    expected: bool,
) -> None:
    assert (
        _uses_g1_wbc_modality(
            robot=robot,
            state_width=state_width,
            action_width=action_width,
        )
        is expected
    )


def test_write_dataset_stats(tmp_path) -> None:
    stats = {
        "action": {
            "mean": np.array([0.1, 0.2], dtype=np.float32),
            "std": np.array([0.3, 0.4], dtype=np.float32),
        }
    }
    path = _write_dataset_stats(tmp_path, stats)
    content = path.read_text()
    assert '"action"' in content
    assert '"mean"' in content
    assert "0.1" in content


def test_inspect_native_policy_features(tmp_path, capsys):
    import h5py

    from i4h_tools.dataset.cli import inspect

    path = tmp_path / "native.hdf5"
    with h5py.File(path, "w") as handle:
        demo = handle.create_group("data/demo_0")
        demo.attrs["success"] = True
        demo.create_dataset("actions", data=np.zeros((145, 4)))
        demo.create_dataset("obs", data=np.zeros((145, 57)))
    inspect(path)
    output = capsys.readouterr().out
    assert "actions(145, 4)" in output
    assert "policy observations(145, 57)" in output
    assert "cameras: none" in output


def _six_wide_recording(path, env_name=None):
    import json

    import h5py

    steps = np.linspace(0.0, 1.0, 20, dtype=np.float32)
    with h5py.File(path, "w") as handle:
        demo = handle.create_group("data/demo_0")
        if env_name is not None:
            handle["data"].attrs["env_args"] = json.dumps({"env_name": env_name})
        demo.create_dataset("actions", data=np.stack([steps] * 6, axis=1))
        moving = np.zeros((20, 6), dtype=np.float32)
        moving[:, 2] = steps  # only the elbow moves
        demo.create_group("obs").create_dataset("joint_pos", data=moving)
    return path


def test_actions_summarises_an_so101_recording(tmp_path, capsys):
    """6-wide SO-101 actions have a layout, and joint motion is read from obs/joint_pos (NVBug 7067106)."""
    from i4h_tools.dataset.cli import actions

    actions(_six_wide_recording(tmp_path / "so101.hdf5", env_name="soarm_scissors"))
    output = capsys.readouterr().out
    assert "action layout:" in output
    assert "arm_joints" in output and "gripper" in output
    assert "joint ranges above 0.05 (top 1):" in output
    assert "joint 2 " in output


def test_actions_takes_the_so101_layout_from_an_explicit_embodiment(tmp_path, capsys):
    from i4h_tools.dataset.cli import actions

    actions(_six_wide_recording(tmp_path / "unnamed.hdf5"), embodiment="so101")
    assert "gripper" in capsys.readouterr().out


@pytest.mark.parametrize("env_name", ["panda_phantom", "ultrasound_probe_reach", None])
def test_actions_does_not_call_another_six_wide_controller_an_so101(tmp_path, capsys, env_name):
    """Their six values are a relative translation and rotation, with no gripper."""
    from i4h_tools.dataset.cli import actions

    actions(_six_wide_recording(tmp_path / "other.hdf5", env_name=env_name))
    output = capsys.readouterr().out
    assert "gripper" not in output and "arm_joints" not in output
    assert "no known layout for action_dim=6" in output


# NVBug 7067136: ``i4h-dataset convert --repo-id`` was stored nowhere, and viz.sh labelled
# every dataset directory local/<dir name>. The tests below import what they need locally so
# that they merge cleanly with other changes to this file's imports.


def _isolated_lerobot_home(monkeypatch, tmp_path) -> Path:
    cache = tmp_path / "cache"
    monkeypatch.setenv("HF_LEROBOT_HOME", str(cache))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return cache


def _info(dataset: Path) -> dict:
    return json.loads((dataset / "meta" / "info.json").read_text())


def test_convert_records_explicit_repo_id_in_info(tmp_path, monkeypatch, caplog) -> None:
    _isolated_lerobot_home(monkeypatch, tmp_path)
    target = tmp_path / "conv_repo"
    with caplog.at_level(logging.INFO, logger="i4h_tools.dataset"):
        written = convert([_six_wide_recording(tmp_path / "r.hdf5")], target, robot="so101", repo_id="qa/custom")

    info = _info(target)
    assert written == 1
    assert info["repo_id"] == "qa/custom"
    # LeRobot's own keys are intact alongside the recorded id.
    assert info["fps"] == 30 and info["total_episodes"] == 1 and info["splits"] == {"train": "0:1"}
    assert set(info["features"]) >= {"observation.state", "action"}
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("qa/custom" in m and f"openpi names it {tmp_path.name}/conv_repo" in m for m in warnings), warnings


@pytest.mark.parametrize("torchcodec", [True, False], ids=["torchcodec", "no-torchcodec"])
def test_convert_records_default_repo_id(tmp_path, monkeypatch, caplog, torchcodec) -> None:
    # NVBug 7211436: aarch64 has no torchcodec (LeRobot's marker), and LeRobot then warned on
    # every conversion; without it here the run must stay as quiet as on x86.
    if not torchcodec:
        monkeypatch.setitem(sys.modules, "torchcodec", None)
    cache = _isolated_lerobot_home(monkeypatch, tmp_path)
    recording = _six_wide_recording(tmp_path / "r.hdf5")
    outside, inside = tmp_path / "local" / "conv_default", cache / "ns" / "ds"
    with caplog.at_level(logging.INFO, logger="i4h_tools.dataset"):
        convert([recording], outside, robot="so101")
        convert([recording], inside, robot="so101")

    # The id viz.sh already showed for each directory, so default users see no change.
    assert _info(outside)["repo_id"] == "local/conv_default"
    assert _info(inside)["repo_id"] == "ns/ds"
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_normalize_and_default_repo_id(tmp_path, monkeypatch) -> None:
    from i4h_tools.dataset.cli import _default_repo_id, _normalize_repo_id

    _isolated_lerobot_home(monkeypatch, tmp_path)
    assert _normalize_repo_id("foo") == "local/foo"
    assert _normalize_repo_id("local/x_e2e.v1") == "local/x_e2e.v1"
    for bad in ("a/b/c", "/x", "a/", "a b/c", "a#b/c", "a/../b", "-a/b", "a--b/c"):
        with pytest.raises(ValueError, match="--repo-id"):
            _normalize_repo_id(bad)

    (tmp_path / "w").mkdir()
    monkeypatch.chdir(tmp_path / "w")
    assert _default_repo_id(Path("../x")) == "local/x"
    assert _default_repo_id(Path("/x")) == "local/x"
    assert _default_repo_id(tmp_path / "My Sets" / "foo") == "local/foo"
    assert _default_repo_id(tmp_path / "my set") is None


def test_convert_rejects_bad_repo_id_before_io(tmp_path, monkeypatch) -> None:
    _isolated_lerobot_home(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="--repo-id"):
        convert([Path("missing.hdf5")], tmp_path / "out" / "ds", robot="so101", repo_id="a/b/c")
    assert not (tmp_path / "out").exists()

    # From the CLI it is a usage error, before any recording is looked at.
    with pytest.raises(SystemExit) as raised:
        build_parser().parse_args(["convert", "x.hdf5", "out", "--robot", "so101", "--repo-id", "a/b/c"])
    assert raised.value.code == 2


def test_convert_skips_invalid_default_repo_id(tmp_path, monkeypatch) -> None:
    _isolated_lerobot_home(monkeypatch, tmp_path)
    target = tmp_path / "my set"
    assert convert([_six_wide_recording(tmp_path / "r.hdf5")], target, robot="so101") == 1
    assert "repo_id" not in _info(target)


def _viz_dry_run(tmp_path, *args):
    import os
    import subprocess

    script = Path(__file__).resolve().parents[1] / "scripts" / "viz.sh"
    env = {**os.environ, "HF_LEROBOT_HOME": str(tmp_path / "cache"), "LEROBOT_VIZ_STATE_DIR": str(tmp_path / "state")}
    return subprocess.run(
        ["bash", str(script), *args, "--dry-run"],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _dataset_dir(path: Path, info: dict) -> Path:
    (path / "meta").mkdir(parents=True)
    (path / "meta" / "info.json").write_text(json.dumps(info))
    return path


@pytest.mark.parametrize(
    ("info", "label"),
    [
        ({"repo_id": "qa/custom"}, "qa/custom"),
        ({}, "local/conv_repo"),  # converted before the fix: today's label
        ({"repo_id": "a/b/c"}, "local/conv_repo"),  # malformed: today's label
    ],
    ids=["stored", "unstored", "malformed"],
)
def test_viz_dry_run_shows_the_stored_repo_id(tmp_path, info, label) -> None:
    dataset = _dataset_dir(tmp_path / "conv_repo", info)
    result = _viz_dry_run(tmp_path, str(dataset))

    assert result.returncode == 0, result.stdout + result.stderr
    assert f"repo-id:   {label}\n" in result.stdout
    assert f"root:      {dataset}\n" in result.stdout
    assert f"--repo-id {label} --root {dataset}" in result.stdout
    # No <parent>/local/<name> symlink, and nothing started or written.
    assert not (tmp_path / "local").exists()
    assert not (tmp_path / "state").exists()


def test_viz_dry_run_resolves_a_relative_dataset_dir(tmp_path) -> None:
    dataset = _dataset_dir(tmp_path / "conv_repo", {"repo_id": "qa/custom"})
    result = _viz_dry_run(tmp_path, "./conv_repo")

    assert result.returncode == 0, result.stdout + result.stderr
    assert f"root:      {dataset}\n" in result.stdout


def test_viz_dry_run_keeps_a_typed_repo_id(tmp_path) -> None:
    dataset = _dataset_dir(tmp_path / "cache" / "local" / "foo", {"repo_id": "qa/other"})
    result = _viz_dry_run(tmp_path, "local/foo")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "repo-id:   local/foo\n" in result.stdout
    assert f"root:      {dataset}\n" in result.stdout


def test_viz_dry_run_shows_the_stored_id_of_the_newest_cache_dataset(tmp_path) -> None:
    import os

    older = _dataset_dir(tmp_path / "cache" / "local" / "older", {"repo_id": "qa/older"})
    newest = _dataset_dir(tmp_path / "cache" / "local" / "newest", {"repo_id": "qa/custom"})
    # viz.sh orders datasets by the mtime of the dataset directory (the parent of
    # meta/), so date those two directories. Backdating only meta/ left the order to
    # their creation times, which tie on coarse-clock filesystems (NVBug 7211438).
    os.utime(older, (1_000_000, 1_000_000))
    os.utime(newest, (2_000_000, 2_000_000))
    result = _viz_dry_run(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "repo-id:   qa/custom\n" in result.stdout
    assert f"root:      {newest}\n" in result.stdout


@pytest.mark.parametrize("installed,expected", [(True, None), (False, "pyav")])
def test_the_video_backend_is_named_only_without_torchcodec(monkeypatch, installed, expected) -> None:
    from i4h_tools.dataset import cli

    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object() if installed else None)
    assert cli._video_backend() == expected


# -- hevc on DGX Station (NVBug 7067129) -------------------------------------------------------------


def _numa_nodes(root: Path, *cpulists: str) -> Path:
    for index, cpus in enumerate(cpulists):
        (root / f"node{index}").mkdir(parents=True)
        (root / f"node{index}" / "cpulist").write_text(cpus + "\n")
    return root


@pytest.mark.parametrize(
    "machine,cpus,nodes,expected",
    [
        ("aarch64", 72, ("0-71", "", ""), "pools=none:frame-threads=4"),  # DGX Station
        ("aarch64", 72, ("0-71",), "pools=none:frame-threads=4"),  # more CPUs than one x265 pool takes
        ("aarch64", 20, ("0-19", ""), "pools=none:frame-threads=4"),  # a memory-only NUMA node
        ("aarch64", 20, ("0-19",), None),  # DGX Spark
        ("x86_64", 128, ("0-63", "64-127", ""), None),  # x86 keeps LeRobot's encoder
    ],
)
def test_hevc_turns_off_x265_pools_only_where_they_can_hang(tmp_path, monkeypatch, machine, cpus, nodes, expected):
    from i4h_tools.dataset import cli

    root = _numa_nodes(tmp_path / "node", *nodes)
    monkeypatch.delenv("I4H_X265_PARAMS", raising=False)
    monkeypatch.setattr(cli.platform, "machine", lambda: machine)
    monkeypatch.setattr(cli.os, "cpu_count", lambda: cpus)
    monkeypatch.setattr(cli, "_cpuless_numa_node", lambda real=cli._cpuless_numa_node: real(root))
    assert cli._x265_params() == expected


@pytest.mark.parametrize("value,expected", [("pools=8", "pools=8"), ("", None)])
def test_the_x265_settings_can_be_overridden(monkeypatch, value, expected) -> None:
    from i4h_tools.dataset import cli

    monkeypatch.setenv("I4H_X265_PARAMS", value)
    monkeypatch.setattr(cli.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(cli.os, "cpu_count", lambda: 72)
    assert cli._x265_params() == expected


def _frames(directory: Path, count: int = 10) -> Path:
    from PIL import Image

    directory.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for index in range(count):
        Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(directory / f"frame_{index:06d}.png")
    return directory


def _decoded(video: Path) -> tuple[str, int, int, int]:
    import av

    with av.open(str(video)) as container:
        frames = list(container.decode(video=0))
        return container.streams.video[0].codec_context.name, len(frames), frames[0].width, frames[0].height


def test_hevc_without_pools_encodes_every_frame(tmp_path, capfd) -> None:
    from i4h_tools.dataset.cli import X265_NO_POOLS, _encode_video_frames

    video = tmp_path / "videos" / "cam.mp4"
    _encode_video_frames(_frames(tmp_path / "frames"), video, 30, "hevc", {"x265-params": X265_NO_POOLS})
    assert _decoded(video) == ("hevc", 10, 64, 48)
    # x265 reports the settings it ran with on stderr: no thread pool, four frame threads.
    assert re.search(r"frame threads / pool features\s*: 4 / none", capfd.readouterr().err)


def test_convert_passes_the_x265_settings_to_hevc_only(tmp_path, monkeypatch) -> None:
    import h5py

    from i4h_tools.dataset import cli

    _isolated_lerobot_home(monkeypatch, tmp_path)
    calls = []
    real = cli._encode_video_frames
    monkeypatch.setattr(cli, "_x265_params", lambda: "pools=none:frame-threads=4")
    monkeypatch.setattr(cli, "_encode_video_frames", lambda *args: calls.append(args[3:]) or real(*args))
    recording = _six_wide_recording(tmp_path / "r.hdf5")
    with h5py.File(recording, "a") as handle:
        handle["data/demo_0/obs"].create_dataset("room", data=np.zeros((20, 48, 64, 3), dtype=np.uint8))
    for codec in ("h264", "hevc"):
        target = tmp_path / codec
        assert convert([recording], target, robot="so101", video_codec=codec) == 1
        (video,) = target.glob("videos/**/*.mp4")
        assert _decoded(video)[:2] == (codec, 20)
    assert calls == [("hevc", {"x265-params": "pools=none:frame-threads=4"})]


def test_g1_joint_orders_cover_the_same_43_joints() -> None:
    assert len(G1_SIM_JOINT_ORDER) == len(G1_POLICY_JOINT_ORDER) == 43
    assert set(G1_SIM_JOINT_ORDER) == set(G1_POLICY_JOINT_ORDER)


def test_g1_sim_order_columns_land_in_the_modality_slices() -> None:
    """A native recording's columns are permuted so the modality.json slices hold the named groups (NVBug 7186514)."""
    sim = np.array([[G1_SIM_JOINT_ORDER.index(name) for name in G1_SIM_JOINT_ORDER]], dtype=np.float32)  # value = sim index
    tail = np.arange(7, dtype=np.float32)[None] + 100
    mapped = _g1_to_policy_joint_order(np.concatenate([sim, tail], axis=1))
    for column, joint in enumerate(G1_POLICY_JOINT_ORDER):
        assert mapped[0, column] == G1_SIM_JOINT_ORDER.index(joint)
    left_arm = [G1_SIM_JOINT_ORDER[int(i)] for i in mapped[0, 15:22]]
    assert left_arm[0] == "left_shoulder_pitch_joint"
    assert all(name.startswith("left_") and "hand" not in name for name in left_arm)
    assert np.array_equal(mapped[0, 43:], tail[0])


def test_g1_joint_order_leaves_other_widths_alone() -> None:
    values = np.zeros((4, 23), dtype=np.float32)
    assert _g1_to_policy_joint_order(values) is values


def test_g1_policy_order_names_follow_the_columns() -> None:
    config = get_robot_config("g1")
    names = _g1_policy_order_names(config, [f"{joint}.pos" for joint in config.joint_names])
    assert names == [f"{joint}.pos" for joint in G1_POLICY_JOINT_ORDER]


def test_g1_columns_in_sim_order_follows_the_camera_or_the_flag(tmp_path) -> None:
    with h5py.File(tmp_path / "rec.hdf5", "w") as handle:
        native = handle.create_group("native")
        native.create_dataset("obs/robot_head_cam", data=np.zeros((1, 2, 2, 3), dtype=np.uint8))
        legacy = handle.create_group("legacy")
        legacy.create_dataset("obs/head", data=np.zeros((1, 2, 2, 3), dtype=np.uint8))
        assert _g1_columns_in_sim_order(native, "auto")
        assert not _g1_columns_in_sim_order(legacy, "auto")
        assert _g1_columns_in_sim_order(legacy, "sim")
        assert not _g1_columns_in_sim_order(native, "policy")
