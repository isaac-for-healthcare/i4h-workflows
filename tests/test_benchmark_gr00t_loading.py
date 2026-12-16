# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An interrupted comparison must release only its own server process group."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except FileNotFoundError:
        return False


@pytest.mark.parametrize("termination", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT])
def test_interruption_preserves_failure_and_stops_server_and_descendant(tmp_path, termination):
    git_env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    subprocess.run(["git", "init", "-q", str(tmp_path)], env=git_env, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "fixture",
            "--allow-empty",
        ],
        cwd=tmp_path,
        env=git_env,
        check=True,
    )
    script = tmp_path / "scripts" / "benchmark_gr00t_loading.py"
    script.parent.mkdir()
    shutil.copyfile(ROOT / "scripts" / script.name, script)
    project = tmp_path / "tasks" / "gr00t_n15"
    manifest = project / "i4h_tasks" / "gr00t_n15" / "manifest" / "probe.yaml"
    manifest.parent.mkdir(parents=True)
    manifest.touch()
    fake_python = project / ".venv" / "bin" / "python"
    fake_python.parent.mkdir(parents=True)
    fake_python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, signal, subprocess, sys, time\n"
        "from pathlib import Path\n"
        # A stubborn descendant must also be stopped if the leader exits first.
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
        "pid_file = Path(os.environ['PROBE_PIDS'])\n"
        "pending = pid_file.with_suffix('.tmp')\n"
        "pending.write_text(json.dumps([os.getpid(), child.pid]))\n"
        "pending.replace(pid_file)\n"
        "time.sleep(60)\n"
    )
    fake_python.chmod(0o755)
    gpu = tmp_path / "nvidia-smi"
    gpu.write_text("#!/bin/sh\necho 'test control GPU, test-driver'\n")
    gpu.chmod(0o755)
    pid_file = tmp_path / "pids.json"
    output = tmp_path / "output"
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "PROBE_PIDS": str(pid_file)}
    process = subprocess.Popen(
        [
            sys.executable,
            str(script),
            "--stack",
            "gr00t_n15",
            "--task",
            "probe",
            "--output-dir",
            str(output),
            "--allow-other-platform",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    pids = []
    try:
        deadline = time.monotonic() + 10
        while not pid_file.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert pid_file.exists(), process.communicate(timeout=1)
        pids = json.loads(pid_file.read_text())
        process.send_signal(termination)
        stdout, stderr = process.communicate(timeout=15)
        assert process.returncode == 128 + termination, stdout + stderr
        rows = json.loads((output / "results.json").read_text())
        assert len(rows) == 1 and rows[0]["interrupted_signal"] == termination
        assert rows[0]["ready_s"] is None
        assert (output / "warmup-0.log").exists()
        deadline = time.monotonic() + 2
        while any(alive(pid) for pid in pids) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not any(alive(pid) for pid in pids)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for pid in pids:
            if alive(pid):
                os.kill(pid, signal.SIGKILL)
