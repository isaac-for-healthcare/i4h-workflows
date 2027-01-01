# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct and bridge live launches share a lease, using CPU Kit/client fixtures."""

import importlib.util
import os
import shutil
import signal
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from i4h_common.port_lease import PortLease

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def checkout(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    for directory in (
        "scripts",
        "local-agent",
        "common/i4h_common",
        "rl/i4h_rl",
        "third_party/IsaacSim-fixture/skills/isaac-sim-remote/scripts",
    ):
        (tmp_path / directory).mkdir(parents=True)
    (tmp_path / "scripts/run_workflow.py").write_text(
        (ROOT / "scripts/run_workflow.py").read_text().replace("8226", str(port))
    )
    (tmp_path / "local-agent/bridge.sh").write_text(
        (ROOT / "local-agent/bridge.sh").read_text().replace("PORT=8226", f"PORT={port}")
    )
    shutil.copy2(ROOT / "local-agent/user_request.py", tmp_path / "local-agent/user_request.py")
    shutil.copy2(ROOT / "common/i4h_common/port_lease.py", tmp_path / "common/i4h_common/port_lease.py")
    # run() loads the ARM OpenMP setup from here on aarch64, as for a real launch.
    shutil.copy2(ROOT / "rl/i4h_rl/runtime.py", tmp_path / "rl/i4h_rl/runtime.py")
    (tmp_path / "kit.py").write_text(
        "import socket,sys,time; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); "
        f's.bind(("127.0.0.1",{port})); s.listen(); print("kit ready",flush=True); '
        'import os; print("start paused:",os.environ.get("I4H_LIVE_START_PAUSED"),flush=True); time.sleep(60)'
    )
    (tmp_path / "scripts/launch.py").write_text(
        "import sys; from pathlib import Path; import run_workflow as r; "
        f"root=Path({str(tmp_path)!r}); "
        'p=r.Plan(r.Workflow(name=sys.argv[1],scene="fixture"),"live",Path(sys.argv[4]),'
        '[sys.executable,str(root/"kit.py")],{}); '
        "r._decline_telemetry=lambda:None; r._summary=lambda p:None; sys.exit(r.run(p))"
    )
    (tmp_path / "run.sh").write_text(f'#!/bin/sh\nexec "{sys.executable}" "{tmp_path}/scripts/launch.py" "$@"\n')
    (tmp_path / "run.sh").chmod(0o755)
    (tmp_path / "third_party/IsaacSim-fixture/skills/isaac-sim-remote/scripts/isaacsim_send.py").write_text(
        f'from pathlib import Path; p=Path({str(tmp_path / "queries")!r}); '
        'p.write_text(p.read_text()+"query\\n" if p.exists() else "query\\n"); '
        'import sys; print(\'{"status": "ok", "output": "I4H_AUTHORING_READY"}\' '
        'if "prepare_live_authoring" in sys.argv[-1] '
        'else \'{"output": "True"}\')'
    )
    return tmp_path, port, {**os.environ, "PYTHONPATH": str(tmp_path / "common"), "I4H_AGENT_BRIDGE_TIMEOUT": "15"}


def bridge(checkout, *args):
    root, _, env = checkout
    return subprocess.run(
        ["bash", str(root / "local-agent/bridge.sh"), *args], env=env, capture_output=True, text=True, timeout=30
    )


def test_checkout_has_what_run_loads_on_aarch64(checkout, monkeypatch):
    """NVBug 7173562: on aarch64, run() loads rl/i4h_rl/runtime.py before Kit starts, so the checkout needs it."""
    root, _, _ = checkout
    spec = importlib.util.spec_from_file_location("fixture_run_workflow", root / "scripts/run_workflow.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.platform, "machine", lambda: "aarch64")
    assert "glibc.rtld.optional_static_tls" in module._arena_env({})["GLIBC_TUNABLES"]


def test_bridge_direct_exclusion_and_restart(checkout):
    root, port, env = checkout
    try:
        start = bridge(checkout, "start", "first")
        assert start.returncode == 0, start.stderr
        assert "READY" in start.stdout
        assert bridge(checkout, "status", "first").returncode == 0
        # A direct launch cannot start a second Kit even though bridge start is done.
        direct = subprocess.run(
            [str(root / "run.sh"), "direct", "--live", "--run-dir", str(root / "runs/direct/now")],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert direct.returncode == 1
        assert "reserved" in direct.stderr
        assert bridge(checkout, "start", "second").returncode == 1
    finally:
        assert bridge(checkout, "stop", "first").returncode == 0
    assert bridge(checkout, "status", "first").returncode == 1
    with PortLease(port):
        pass
    try:
        assert bridge(checkout, "start", "restart").returncode == 0
    finally:
        assert bridge(checkout, "stop", "restart").returncode == 0


def test_bridge_queries_the_pinned_client_beside_a_stale_checkout(checkout):
    root, _, _ = checkout
    # A checkout set up at an older pin keeps that IsaacSim-* too; this one sorts first and fails.
    stale = root / "third_party/IsaacSim-045ca8b/skills/isaac-sim-remote/scripts/isaacsim_send.py"
    stale.parent.mkdir(parents=True)
    stale.write_text("raise SystemExit(1)\n")
    (root / "third_party/setup.sh").write_text('ISAACSIM_SKILLS_DIR="IsaacSim-fixture"\n')
    try:
        start = bridge(checkout, "start", "pinned")
        assert start.returncode == 0, start.stderr
        assert "READY" in start.stdout
    finally:
        assert bridge(checkout, "stop", "pinned").returncode == 0


def test_bridge_never_queries_foreign_listener(checkout):
    root, port, _ = checkout
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
        sock.listen()
        assert bridge(checkout, "start", "foreign").returncode == 1
        # A stale PID file must also fail ownership before a status readiness query.
        state = root / ".run/local-agent-bridge"
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            (state / "foreign.pid").write_text(str(unrelated.pid))
            assert bridge(checkout, "status", "foreign").returncode == 1
        finally:
            unrelated.terminate()
            unrelated.wait()
        assert not (root / "queries").exists()


def test_simultaneous_bridge_starts_admit_one(checkout):
    root, _, env = checkout
    processes = [
        subprocess.Popen(
            ["bash", str(root / "local-agent/bridge.sh"), "start", name],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for name in ("one", "two")
    ]
    try:
        results = [p.communicate(timeout=25) for p in processes]
        assert sorted(p.returncode for p in processes) == [0, 1], results
    finally:
        for name in ("one", "two"):
            bridge(checkout, "stop", name)
        for p in processes:
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
                p.wait()


def test_bridge_points_a_baked_session_at_its_verification(checkout):
    """NVBug 7184853: after a bake, the reopen is where the baked scene is compared with the live one."""
    root, _, _ = checkout
    state = root / ".run/local-agent-bridge"
    earlier = root / "runs/baked/20261207_090000"
    earlier.mkdir(parents=True)
    for name in ("live_scene.json", "bake_request.txt"):
        (earlier / name).write_text("{}\n")
    state.mkdir(parents=True)
    (state / "baked.run-dir").write_text(f"{earlier}\n")
    try:
        start = bridge(checkout, "start", "baked")
        assert start.returncode == 0, start.stderr
        assert "follow skills/i4h-workflow-scene-edit" in start.stdout
        assert f"verify-bake --workflow baked --snapshot {earlier}/live_scene.json" in start.stdout
        assert bridge(checkout, "bake", "baked", "Bake it.").returncode == 0
        run_dir = Path((state / "baked.run-dir").read_text().strip())
        (run_dir / "live_scene.json").write_text("{}\n")
    finally:
        stop = bridge(checkout, "stop", "baked")
    assert stop.returncode == 0, stop.stderr
    assert f"verify-bake --workflow baked --snapshot {run_dir}/live_scene.json" in stop.stdout
    assert not (state / "baked.bake").exists()

    # A report left with visual_checks "pending" (verify-bake --check stopped while capturing), or one that is
    # not JSON, is not a verification yet.
    for report, reason in (
        ('{"passed": true, "visual_checks": "pending"}\n', "stopped before the camera comparison finished"),
        ('{"passed": tr', "unreadable verify_bake.json"),
    ):
        (earlier / "verify_bake.json").write_text(report)
        (state / "baked.run-dir").write_text(f"{earlier}\n")
        try:
            start = bridge(checkout, "start", "baked")
            assert start.returncode == 0, start.stderr
            assert reason in start.stdout
            assert f"verify-bake --workflow baked --snapshot {earlier}/live_scene.json" in start.stdout
        finally:
            assert bridge(checkout, "stop", "baked").returncode == 0

    # Failed or empty reports leave the bake pending.
    for report in ('{"passed": false, "visual_checks": [{"status": "capture failed"}]}\n', "{}\n"):
        (earlier / "verify_bake.json").write_text(report)
        (state / "baked.run-dir").write_text(f"{earlier}\n")
        try:
            start = bridge(checkout, "start", "baked")
            assert start.returncode == 0, start.stderr
            assert f"verify-bake --workflow baked --snapshot {earlier}/live_scene.json" in start.stdout
        finally:
            assert bridge(checkout, "stop", "baked").returncode == 0


def test_bridge_reminds_of_a_bake_until_a_later_session_verifies_it(checkout):
    """NVBug 7184853: verify-bake runs in the reopened session, so the session after that one still names the bake.

    The sequence a user goes through: bake, reopen (a new session), verify-bake --check stopped mid-capture, open
    the scene again. The last session's run directory is then the reopen's, which holds no bake of its own.
    """
    root, _, _ = checkout
    state = root / ".run/local-agent-bridge"
    earlier = root / "runs/baked/20261207_090000"
    earlier.mkdir(parents=True)
    for name in ("live_scene.json", "bake_request.txt"):
        (earlier / name).write_text("{}\n")
    state.mkdir(parents=True)
    (state / "baked.run-dir").write_text(f"{earlier}\n")
    command = f"verify-bake --workflow baked --snapshot {earlier}/live_scene.json"

    def start_and_stop():
        try:
            start = bridge(checkout, "start", "baked")
            assert start.returncode == 0, start.stderr
            return start.stdout
        finally:
            assert bridge(checkout, "stop", "baked").returncode == 0

    # The reopen names the bake, and so does every session after it while no verify-bake has finished.
    for _ in range(2):
        out = start_and_stop()
        assert f"the bake in {earlier} is not verified:" in out
        assert command in out
    assert Path((state / "baked.run-dir").read_text().strip()) != earlier
    # A verify-bake --check that stopped while capturing leaves its report "pending".
    (earlier / "verify_bake.json").write_text('{"passed": true, "visual_checks": "pending"}\n')
    out = start_and_stop()
    assert "stopped before the camera comparison finished" in out
    assert command in out
    # A fully verified report ends the reminder for good.
    (earlier / "verify_bake.json").write_text(
        '{"passed": true, "verified": true, "bounds_passed": true, '
        '"visual_checks": [{"status": "verdict", "verdict": "MATCH"}]}\n'
    )
    assert "verify-bake" not in start_and_stop()
    (earlier / "verify_bake.json").unlink()
    assert "verify-bake" not in start_and_stop()


def test_bridge_does_not_report_ready_when_remote_preparation_returns_json_error(checkout):
    root, _, _ = checkout
    client = root / "third_party/IsaacSim-fixture/skills/isaac-sim-remote/scripts/isaacsim_send.py"
    client.write_text(
        client.read_text().replace(
            '{"status": "ok", "output": "I4H_AUTHORING_READY"}',
            '{"status": "error", "output": "preparation failed"}',
        )
    )
    try:
        result = bridge(checkout, "start", "failed_prepare")
        assert result.returncode != 0
        assert "[bridge] READY" not in result.stdout
        assert "FAILED preparing paused initial state" in result.stderr
        reports = list((root / "runs/failed_prepare").glob("*/authoring_ready.json"))
        assert len(reports) == 1
        assert "preparation failed" in reports[0].read_text()
    finally:
        bridge(checkout, "stop", "failed_prepare")


def test_an_interrupted_start_is_not_ready_until_another_start_finishes_it(checkout):
    """NVBug 7184853 (WF-AI-023): the agent's shell ended the start after 120 s, before the scene was reset and paused.
    Status then said ready, the agent edited a scene with running physics, and the bake could not be exported."""
    root, _, env = checkout
    state = root / ".run/local-agent-bridge"
    client = root / "third_party/IsaacSim-fixture/skills/isaac-sim-remote/scripts/isaacsim_send.py"
    answering = client.read_text()
    client.write_text("raise SystemExit(1)\n")  # Kit is up, its scene is not built yet
    start = subprocess.Popen(
        ["bash", str(root / "local-agent/bridge.sh"), "start", "cut"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        for line in start.stdout:
            if line.startswith("RUN_DIR="):
                break
        during = bridge(checkout, "status", "cut")
        assert during.returncode == 1
        assert "still starting" in during.stdout
        os.killpg(start.pid, signal.SIGTERM)
        start.communicate(timeout=10)
        client.write_text(answering)  # the scene is built, with nobody left to pause it
        pid = (state / "cut.pid").read_text()

        status = bridge(checkout, "status", "cut")
        assert status.returncode == 1
        assert "bridge.sh start cut again" in status.stdout

        again = bridge(checkout, "start", "cut")
        assert again.returncode == 0, again.stderr
        assert "continuing the interrupted start" in again.stdout
        assert "[bridge] READY" in again.stdout
        assert line.strip() in again.stdout  # the same run directory and process, not a second launch
        assert (state / "cut.pid").read_text() == pid
        assert bridge(checkout, "status", "cut").returncode == 0
        third = bridge(checkout, "start", "cut")
        assert third.returncode == 1
        assert "already managed" in third.stderr
    finally:
        if start.poll() is None:
            os.killpg(start.pid, signal.SIGKILL)
        assert bridge(checkout, "stop", "cut").returncode == 0
    assert not (state / "cut.preparing").exists()


def test_bridge_reports_a_missing_gpu_device_at_once(checkout):
    """WF-AI-053 on DGX Spark: with the GPU's memory full, Kit waited on a dialog until the 900 s start timeout."""
    root, _, _ = checkout
    (root / "kit.py").write_text(
        "import time; print('| Total Memory (MB): 124610 | Free Memory: 20123'); "
        "print('[Error] [omni.gpu_foundation_factory.plugin] Failed to create any GPU devices, including an attempt "
        "with compatibility mode.', flush=True); time.sleep(60)"
    )
    result = bridge(checkout, "start", "no_gpu")
    assert result.returncode == 1
    assert "could not create a GPU device" in result.stderr
    assert "Free Memory: 20123" in result.stderr
    assert "do not run setup.sh" in result.stderr
    assert "timed out" not in result.stderr
    assert "stopped scene=no_gpu" in result.stdout
    assert bridge(checkout, "status", "no_gpu").returncode == 1


def test_bridge_start_clears_a_bake_grant_and_stop_keeps_it_for_the_sources(checkout):
    """NVBug 7184853: a grant left by an earlier session's snapshot must not let a later session persist; the stop
    between snapshot and reopen keeps it, since the sources are patched then (WF-AI-078: stop, then the helper refused).
    """
    root, _, _ = checkout
    grant = root / ".run" / "local-agent-bridge" / "granted.apply"
    grant.parent.mkdir(parents=True, exist_ok=True)
    grant.write_text("{}\n")
    try:
        assert bridge(checkout, "start", "granted").returncode == 0
        assert not grant.exists()
        grant.write_text("{}\n")
    finally:
        stopped = bridge(checkout, "stop", "granted")
        assert stopped.returncode == 0
    assert grant.exists()
    assert "not applied yet" in stopped.stdout and "apply_authored_snapshot.py granted" in stopped.stdout
    try:
        assert bridge(checkout, "start", "granted").returncode == 0
        assert not grant.exists()
    finally:
        assert bridge(checkout, "stop", "granted").returncode == 0


def test_a_local_agent_stop_sh_keeps_unsaved_live_edits(checkout):
    """WF-AI-078 at 3d23a15b (NVBug 7184853): bridge.sh refused the stop, and ./stop.sh then ended the session."""
    root, _, env = checkout
    state = root / ".run" / "local-agent-bridge"

    def stop_sh(target, **extra):
        return subprocess.run(
            [sys.executable, str(root / "scripts/run_workflow.py"), "stop", target],
            env={**env, **extra},
            capture_output=True,
            text=True,
            timeout=60,
        )

    try:
        assert bridge(checkout, "start", "edited").returncode == 0
        (state / "live_edit.stamp").touch()
        (state / "user-message.txt").write_text("Move G1 again. Leave the bridge running.\n")
        for target in ("edited", "all"):
            refused = stop_sh(target, I4H_LOCAL_AGENT="1")
            assert refused.returncode == 1 and "not saved" in refused.stderr, refused
            assert bridge(checkout, "status", "edited").returncode == 0
        # The agent stopped it right after this answer, so the answer itself repeats the user's wish (WF-AI-078).
        for message, kept in (
            ("Move G1 again. Leave the bridge running.\n", True),
            ("Move G1 again.\n", False),
            ("Save the scene, but leave the bridge running.\n", False),  # saving stops and opens it again
            ("Add a rule-based task to my_workflow. Leave the bridge running.\n", False),  # so does source work
        ):
            (state / "user-message.txt").write_text(message)
            command = ["bash", str(root / "local-agent/bridge.sh"), "status", "edited"]
            said = subprocess.run(command, env={**env, "I4H_LOCAL_AGENT": "1"}, capture_output=True, text=True).stdout
            assert ("do not stop it" in said) is kept, (message, said)
        # Another conversation's message in the shared file does not answer for the one this command names.
        (state / "user-message.txt").write_text("Stop the bridge.\n")
        (state / "messages").mkdir()
        (state / "messages/ab12.txt").write_text("Leave the bridge running.\n")
        for named in ("ab12", "0000", "none"):  # a message that is named and missing allows nothing
            refused = stop_sh("edited", I4H_LOCAL_AGENT="1", I4H_USER_MESSAGE=named)
            assert refused.returncode == 1 and "not saved" in refused.stderr, refused
        # The user's own stop goes through, and a person at the terminal is not asked.
        (state / "user-message.txt").write_text("Stop the bridge.\n")
        assert stop_sh("edited", I4H_LOCAL_AGENT="1").returncode == 0
        assert bridge(checkout, "status", "edited").returncode == 1
        assert bridge(checkout, "start", "edited").returncode == 0
        (state / "live_edit.stamp").touch()
        (state / "user-message.txt").write_text("Move G1 again.\n")
        assert stop_sh("edited").returncode == 0
        assert bridge(checkout, "status", "edited").returncode == 1
    finally:
        bridge(checkout, "stop", "edited")


def test_bridge_holds_physics_from_the_first_step(checkout):
    """WF-AI-078 at 9c256478 (NVBug 7184853): a saved Franka in the table broke in the steps before the pause."""
    root, _, _ = checkout
    try:
        assert bridge(checkout, "start", "still").returncode == 0
        log = next((root / "runs/still").glob("*/local-agent-live.log")).read_text()
        assert "start paused: 1" in log
    finally:
        assert bridge(checkout, "stop", "still").returncode == 0


def test_bridge_leaves_a_process_that_got_the_launchers_pid_alone(checkout):
    """An interrupted start whose launcher died: its PID may belong to another process by now."""
    root, _, _ = checkout
    state = root / ".run" / "local-agent-bridge"
    state.mkdir(parents=True, exist_ok=True)
    other = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        (state / "reused.preparing").touch()
        (state / "reused.pid").write_text(f"{other.pid}\n")
        (state / "reused.pid-start").write_text("1\n")
        assert "no managed session" in bridge(checkout, "stop", "reused").stdout
        assert other.poll() is None
        (state / "reused.preparing").touch()
        (state / "reused.pid").write_text(f"{other.pid}\n")
        (state / "reused.pid-start").write_text("1\n")
        started = bridge(checkout, "start", "reused")
        assert started.returncode == 0 and "launching scene=reused" in started.stdout, started
        assert bridge(checkout, "status", "reused").returncode == 0
        assert bridge(checkout, "stop", "reused").returncode == 0
        assert other.poll() is None
    finally:
        other.kill()
