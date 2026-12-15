#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sequential cached GR00T server startup comparisons for NVBug 7083331."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import resource
import signal
import socket
import statistics
import subprocess
import time
from pathlib import Path


class BenchmarkInterrupted(BaseException):
    def __init__(self, signum):
        self.signum = signum


def interrupted(signum, _frame):
    raise BenchmarkInterrupted(signum)


def main():
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stack", choices=["gr00t_n15", "gr00t_n16"], required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument(
        "--allow-other-platform", action="store_true", help="label as a control, never Station validation"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True)
    station = platform.machine() == "aarch64" and "GB300" in gpu
    if not station and not args.allow_other_platform:
        parser.error("Station validation requires aarch64 and GB300; use --allow-other-platform for a control")
    if args.rounds < 3 or args.timeout <= 0:
        parser.error("require at least three measured rounds and a positive timeout")
    project = root / "tasks" / args.stack
    if not (project / "i4h_tasks" / args.stack / "manifest" / f"{args.task}.yaml").is_file():
        parser.error("unknown task")
    python = project / ".venv" / "bin" / "python"
    args.output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "gpu": gpu.strip(),
        "station": station,
        "stack": args.stack,
        "task": args.task,
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "dirty_diff": subprocess.check_output(["git", "diff"], cwd=root, text=True),
        "packages": subprocess.check_output([str(python), "-m", "pip", "list", "--format=json"], text=True)
        if (project / ".venv" / "bin" / "pip").exists()
        else "pip unavailable; inspect uv.lock",
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    rows = []
    # Warm each path once, then alternate order each measured round to bound drift.
    plan = [(True, 0, "0"), (True, 0, "1")]
    for round_index in range(args.rounds):
        plan.extend((False, round_index + 1, mode) for mode in (("0", "1") if round_index % 2 == 0 else ("1", "0")))
    for warmup, round_index, mode in plan:
        label = f"{'warmup' if warmup else round_index}-{mode}"
        log = args.output_dir / f"{label}.log"
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        command = [
            str(python),
            "-u",
            "-m",
            f"i4h_tasks.{args.stack}.serve",
            args.task,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        env = {
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "I4H_GR00T_LOAD_ON_DEVICE": mode,
            "I4H_WORKFLOWS": str(root),
        }
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        start = time.monotonic()
        ready_s = None
        interrupted_signal = None
        with log.open("w") as stream:
            process = subprocess.Popen(
                command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                while process.poll() is None and time.monotonic() - start < args.timeout:
                    if "Server is ready and listening" in log.read_text(errors="replace"):
                        ready_s = time.monotonic() - start
                        break
                    time.sleep(0.1)
            except BenchmarkInterrupted as error:
                interrupted_signal = error.signum
            finally:
                # Ignore repeated disconnect/termination signals during bounded cleanup.
                for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                    signal.signal(signum, signal.SIG_IGN)
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                finally:
                    # The group may contain descendants even after its leader exits.
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                        signal.signal(signum, interrupted)
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        row = {
            "warmup": warmup,
            "round": round_index,
            "load_on_device": mode,
            "ready_s": ready_s,
            "interrupted_signal": interrupted_signal,
            "cpu_s": after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime,
            "exit_status_after_cleanup": process.returncode,
            "command": command,
            "log": str(log),
        }
        rows.append(row)
        (args.output_dir / "results.json").write_text(json.dumps(rows, indent=2))
        print(json.dumps(row), flush=True)
        if interrupted_signal is not None:
            raise SystemExit(128 + interrupted_signal)
        if ready_s is None:
            raise SystemExit(f"failed/timeout startup preserved in {log}; remaining starts not run")
    summary = {
        mode: {"median_s": statistics.median(values), "min_s": min(values), "max_s": max(values)}
        for mode in ("0", "1")
        for values in [[r["ready_s"] for r in rows if not r["warmup"] and r["load_on_device"] == mode]]
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
