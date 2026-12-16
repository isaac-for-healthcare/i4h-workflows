#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run one workflow as several processes on one GPU, each holding a few of the patients.

Distinct patients in one batch cost more than the environments they fill: on a GB300, 64
numerical environments holding 32 patients stepped 2.4 times slower than the same 64 holding 4.
This splits ``--patient-twin`` into shards of ``--patients-per-process`` and runs each shard as
its own ``run.sh`` with ``--envs`` environments cycling through it. Up to ``--processes`` shards
run at once and the rest follow as those finish, so a long patient list rotates through the
GPU a few patients at a time. Arguments after ``--`` go to every ``run.sh`` unchanged.

Example::

    scripts/run_patient_shards.py endoluminal_navigation --envs 64 --patients-per-process 4 \\
        --processes 4 --patient-twin data/twins/s*/patient_twin.yaml -- --rule-based --headless
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def shards(twins: list[str], per_process: int) -> list[list[str]]:
    """Consecutive shards of ``per_process`` twins; the last one holds what is left."""
    if per_process < 1:
        raise ValueError("--patients-per-process must be at least 1")
    if not twins:
        raise ValueError("give at least one --patient-twin")
    return [twins[start : start + per_process] for start in range(0, len(twins), per_process)]


def env_twins(shard: list[str], num_envs: int) -> list[str]:
    """The ``--patient-twin`` values for one process: one twin, or one per environment cycling the shard."""
    if num_envs < len(shard):
        raise ValueError(f"{num_envs} environments cannot hold a shard of {len(shard)} patients")
    if len(shard) == 1:
        return list(shard)
    return [shard[env % len(shard)] for env in range(num_envs)]


def shard_command(workflow: str, shard: list[str], num_envs: int, run_dir: Path, passthrough: list[str]) -> list[str]:
    command = [str(ROOT / "run.sh"), workflow, *passthrough, "--envs", str(num_envs), "--run-dir", str(run_dir)]
    for twin in env_twins(shard, num_envs):
        command += ["--patient-twin", twin]
    return command


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("workflow")
    parser.add_argument("--patient-twin", nargs="+", action="extend", required=True)
    parser.add_argument("--patients-per-process", type=int, required=True)
    parser.add_argument("--envs", type=int, required=True, help="environments in each process")
    parser.add_argument("--processes", type=int, help="shards run at once (default: every shard)")
    parser.add_argument("--run-dir", type=Path, help="parent of the shard_<n> run directories")
    parser.add_argument("--dry-run", action="store_true", help="print each shard's command and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, passthrough = argv[:split], argv[split + 1 :]
    args = _parser().parse_args(argv)
    try:
        groups = shards(args.patient_twin, args.patients_per_process)
        for group in groups:
            env_twins(group, args.envs)
    except ValueError as error:
        print(f"run_patient_shards: {error}", file=sys.stderr)
        return 2
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parent = args.run_dir or ROOT / "runs" / args.workflow / f"{stamp}_shards"
    jobs = [
        (index, shard_command(args.workflow, group, args.envs, parent / f"shard_{index:02d}", passthrough))
        for index, group in enumerate(groups)
    ]
    if args.dry_run:
        for index, command in jobs:
            print(f"shard {index}: " + " ".join(command))
        return 0
    limit = max(1, args.processes or len(jobs))
    pending = list(jobs)
    running: dict[int, tuple[subprocess.Popen, object]] = {}
    failed: list[int] = []
    while pending or running:
        while pending and len(running) < limit:
            index, command = pending.pop(0)
            run_dir = parent / f"shard_{index:02d}"
            run_dir.mkdir(parents=True, exist_ok=True)
            log = open(run_dir / "shard.log", "w", encoding="utf-8")  # noqa: SIM115 - closed when the process ends
            print(f"shard {index}: started, log {run_dir / 'shard.log'}", flush=True)
            running[index] = (subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT), log)
        for index, (process, log) in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            log.close()
            del running[index]
            print(f"shard {index}: exit {code}", flush=True)
            if code:
                failed.append(index)
        time.sleep(1.0)
    print(f"{len(jobs) - len(failed)} of {len(jobs)} shards succeeded; run directories under {parent}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
