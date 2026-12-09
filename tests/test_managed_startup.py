# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launcher integration: reject foreign/failed servers before simulator execution."""

import importlib.util
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from i4h_common.port_lease import PortLease

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("managed_launcher", ROOT / "scripts/run_workflow.py")
launcher = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = launcher
SPEC.loader.exec_module(launcher)


@pytest.fixture(autouse=True)
def restore_signals():
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    yield
    for sig, handler in handlers.items():
        signal.signal(sig, handler)


def test_exited_server_cannot_be_satisfied_by_foreign_listener(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        server = subprocess.Popen([sys.executable, "-c", "pass"])
        server.wait()
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="server exited"):
            launcher._wait_for_port(sock.getsockname()[1], server, tmp_path / "log")
        assert time.monotonic() - started < 1


def test_running_foreign_listener_cannot_satisfy_readiness(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        server = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            with pytest.raises(RuntimeError, match="outside process"):
                launcher._wait_for_port(sock.getsockname()[1], server, tmp_path / "log")
        finally:
            server.terminate()
            server.wait()


def fixture_plan(tmp_path, monkeypatch):
    plan = launcher.plan(["scissor_pick_and_place", "--policy", "--port", "6123", "--run-dir", str(tmp_path / "run")])
    monkeypatch.setattr(launcher, "_decline_telemetry", lambda: None)
    monkeypatch.setattr(launcher, "_summary", lambda _plan: None)
    marker = tmp_path / "simulator-started"
    # The launcher checks that the policy environment exists before anything starts; CI has none.
    plan.server[0] = sys.executable
    plan.command = [
        sys.executable,
        "-c",
        f"from pathlib import Path; Path({str(marker)!r}).touch()",
        "--remote_port",
        "6123",
    ]
    return plan, marker


def test_explicit_collision_never_starts_simulator(tmp_path, monkeypatch):
    plan, marker = fixture_plan(tmp_path, monkeypatch)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        plan.port = sock.getsockname()[1]
        assert launcher.run(plan) == 1
    assert not marker.exists()


def test_a_missing_policy_environment_is_named_before_the_run_directory(tmp_path, monkeypatch):
    plan, marker = fixture_plan(tmp_path, monkeypatch)
    plan.server[0] = str(tmp_path / "tasks/gr00t_n15/.venv/bin/python")
    with pytest.raises(launcher.UsageError, match="missing policy environment: .*; run ./setup.sh"):
        launcher.run(plan)
    assert not plan.run_dir.exists()
    assert not marker.exists()


def test_a_non_numeric_server_timeout_is_refused_before_anything_starts(tmp_path, monkeypatch):
    plan, marker = fixture_plan(tmp_path, monkeypatch)
    monkeypatch.setenv("I4H_SERVER_TIMEOUT_S", "abc")
    with pytest.raises(launcher.UsageError, match="I4H_SERVER_TIMEOUT_S must be a number of seconds, not 'abc'"):
        launcher.run(plan)
    assert not plan.run_dir.exists()
    assert not marker.exists()


def test_failed_start_releases_lease(tmp_path, monkeypatch):
    plan, marker = fixture_plan(tmp_path, monkeypatch)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        plan.port = sock.getsockname()[1]
    plan.server = [sys.executable, "-c", "raise SystemExit(7)", "--port", str(plan.port)]
    assert launcher.run(plan) == 1
    assert not marker.exists()
    with PortLease(plan.port):
        pass


def test_automatic_port_updates_server_and_client_together(tmp_path, monkeypatch):
    plan, marker = fixture_plan(tmp_path, monkeypatch)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        plan.port = sock.getsockname()[1]
    original = plan.port
    observed = tmp_path / "client-port"
    plan.automatic_port = True
    plan.server = [
        sys.executable,
        "-c",
        "import socket,sys,time; s=socket.socket(); "
        's.bind(("127.0.0.1",int(sys.argv[-1]))); s.listen(); time.sleep(30)',
        "--port",
        str(original),
    ]
    plan.command = [
        sys.executable,
        "-c",
        f"from pathlib import Path; import sys; " f"Path({str(observed)!r}).write_text(sys.argv[-1])",
        "--remote_port",
        str(original),
    ]
    with PortLease(original):
        assert launcher.run(plan) == 0
    assert original < plan.port < original + 50
    assert observed.read_text() == str(plan.port)
    with PortLease(plan.port):
        pass


def test_only_the_pi0_server_is_held_to_one_gpu(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    plan = launcher.plan(["ultrasound_liver_scan", "--policy", "--port", "6123", "--run-dir", str(tmp_path / "run")])
    monkeypatch.setattr(launcher, "_decline_telemetry", lambda: None)
    monkeypatch.setattr(launcher, "_summary", lambda _plan: None)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        plan.port = sock.getsockname()[1]
    seen = {"server": tmp_path / "server-gpus", "simulator": tmp_path / "simulator-gpus"}
    report = (
        "import os,sys; from pathlib import Path; "
        "Path(sys.argv[1]).write_text(os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>'))"
    )
    listen = (
        "; import socket,time; s=socket.socket(); s.bind(('127.0.0.1',int(sys.argv[-1]))); s.listen(); time.sleep(30)"
    )
    plan.server = [sys.executable, "-c", report + listen, str(seen["server"]), "--port", str(plan.port)]
    plan.command = [sys.executable, "-c", report, str(seen["simulator"]), "--remote_port", str(plan.port)]
    assert launcher.run(plan) == 0
    assert seen["server"].read_text() == "0"
    assert seen["simulator"].read_text() == "<unset>"


#: A launcher process, as run.sh execs one, running a plan with stand-in server and simulator commands.
LAUNCH = """
import importlib.util, sys
spec = importlib.util.spec_from_file_location("launcher", sys.argv[1])
launcher = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = launcher
spec.loader.exec_module(launcher)
launcher._decline_telemetry = lambda: None
run_dir, port, server, simulator = sys.argv[2:]
plan = launcher.plan(["scissor_pick_and_place", "--policy", "--port", port, "--run-dir", run_dir])
plan.server = [sys.executable, "-c", server, "--port", port]
plan.command = [sys.executable, "-c", simulator, "--remote_port", port]
sys.exit(launcher.run(plan))
"""


@pytest.mark.parametrize("listens", [False, True], ids=["during-the-server-wait", "during-the-run"])
def test_a_stopped_run_stops_what_it_started_and_says_it_was_interrupted(tmp_path, listens):
    """SIGTERM to the launcher's PID, as ./stop.sh or a harness's terminate() sends it."""
    pids, marker = tmp_path / "pids", tmp_path / "simulator-started"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = "import time; time.sleep(60)"
    if listens:
        server = "import socket,sys; s=socket.socket(); s.bind(('127.0.0.1',int(sys.argv[-1]))); s.listen(); " + server
    simulator = f"import time; from pathlib import Path; Path({str(marker)!r}).touch(); time.sleep(60)"
    child = subprocess.Popen(
        [sys.executable, "-c", LAUNCH, str(ROOT / "scripts/run_workflow.py"), str(tmp_path / "run"), str(port)]
        + [server, simulator],
        env={**os.environ, "I4H_PID_DIR": str(pids)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    pid_file = pids / f"scissor_pick_and_place.{child.pid}"
    try:
        # Wait for the server, and with a listening one for the simulator too.
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            recorded = launcher._read_pid_file(pid_file)[1] if pid_file.is_file() else []
            if len(recorded) == (2 if listens else 1) and marker.exists() == listens:
                break
            time.sleep(0.1)
        # Each record carries the start time that stop.sh checks before signalling it.
        assert launcher._read_pid_file(pid_file)[0] == (child.pid, launcher._start_time(child.pid))
        assert all(start == launcher._start_time(pid) for pid, start in recorded)
        groups = [pid for pid, _ in recorded]
        stopped = time.monotonic()
        child.send_signal(signal.SIGTERM)
        _, err = child.communicate(timeout=60)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    assert child.returncode == 130, err
    assert time.monotonic() - stopped < 10
    assert "interrupted" in err
    assert "exited" not in err and "did not listen" not in err
    assert marker.exists() == listens
    assert groups and not any(launcher._running(pid) for pid in groups)
    assert not pid_file.exists()


def test_exited_server_reports_its_bounded_startup_error(tmp_path):
    log = tmp_path / "server.log"
    with log.open("w") as stream:
        server = subprocess.Popen(
            [sys.executable, "-c", "print('old output' * 2000); raise RuntimeError('fixture startup failure')"],
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        server.wait()
    with pytest.raises(RuntimeError, match="fixture startup failure") as caught:
        launcher._wait_for_port(12345, server, log)
    assert "Last server output:" in str(caught.value)
    assert len(str(caught.value)) < 9000
