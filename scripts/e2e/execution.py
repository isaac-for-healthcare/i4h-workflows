#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Execution facts for the maintained e2e driver (NVBug 7227144).

Only the runner records stage transitions. A nonzero process exit cannot produce
an overall pass, and an unexecuted validation has no fabricated episode count.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

STAGES = ("setup", "record", "mimic", "annotate", "replay", "convert", "visualize", "finetune", "validate")


def write(path: Path, facts: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def validation(run_dir: Path, expected: int) -> dict:
    paths = sorted((run_dir / "validate").glob("outputs/*/episode_results_rank0.jsonl"))
    results = [json.loads(line) for path in paths for line in path.read_text().splitlines() if line.strip()]
    if any(type(result.get("success")) is not bool for result in results):
        raise ValueError("episode success must be a recorded boolean")
    successes = sum(result["success"] for result in results)
    return {
        "successes": successes,
        "episodes": len(results),
        "expected": expected,
        "complete": len(results) == expected,
        "artifacts": [str(path) for path in paths],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("action", choices=("init", "stage", "validate", "finish"))
    parser.add_argument("value", nargs="?", default="")
    parser.add_argument("--skips", default="")
    for field in ("workflow", "scene", "stack", "task", "embodiment", "trainable", "cleanup", "checkpoint"):
        parser.add_argument("--" + field)
    args = parser.parse_args()
    path = args.path
    if args.action == "init":
        # Never overwrite a previous campaign's facts, including an interrupted one.
        with path.open("x", encoding="utf-8") as stream:
            json.dump(
                {
                    "schema_version": 1,
                    "status": "running",
                    "exit_status": None,
                    "stages": {name: {"status": "pending"} for name in STAGES},
                    "skips": args.skips.split(),
                    "validation": None,
                    "context": {
                        field: getattr(args, field)
                        for field in ("workflow", "scene", "stack", "task", "embodiment", "trainable")
                    },
                    "run_dir": str(path.parent.resolve()),
                },
                stream,
            )
        return 0
    facts = json.loads(path.read_text(encoding="utf-8"))
    if args.action == "stage":
        for stage in facts["stages"].values():
            if stage["status"] == "running":
                stage["status"] = "passed"
        name = args.value
        stage = facts["stages"][name]
        if stage["status"] != "pending":
            raise ValueError(f"stage already attempted: {name}")
        stage["status"] = "skipped" if name in facts["skips"] else "running"
        if stage["status"] == "skipped":
            stage["reason"] = (
                "explicit caller selection" if name not in {"finetune", "validate"} else "inference-only task"
            )
    elif args.action == "validate":
        try:
            facts["validation"] = validation(path.parent, int(args.value))
        except (ValueError, KeyError, TypeError) as error:
            facts["validation_error"] = str(error)
            write(path, facts)
            print(f"[e2e] invalid validation evidence: {error}")
            return 1
        count = facts["validation"]
        write(path, facts)
        print(f"[e2e] {count['successes']}/{count['episodes']} validation episodes succeeded")
        return 0 if count["complete"] and count["successes"] > 0 else 1
    else:
        code = int(args.value)
        for stage in facts["stages"].values():
            if stage["status"] == "running":
                stage["status"] = "passed" if code == 0 else "failed"
        complete = all(stage["status"] in {"passed", "skipped"} for stage in facts["stages"].values())
        if code == 0 and not complete:
            code = 1
        facts.update(status="passed" if code == 0 else "failed", exit_status=code)
        facts["cleanup"] = args.cleanup or "not recorded; inspect owned processes before claiming cleanup"
        facts["checkpoint"] = args.checkpoint
        # List only artifacts which exist; a path in a plan is not evidence.
        facts["artifacts"] = {
            name: sorted(str(item.resolve()) for item in path.parent.glob(pattern) if item.is_file())
            for name, pattern in {
                "datasets": "data/*.hdf5",
                "lerobot_metadata": "lerobot/**/meta/*.json*",
                "visualizer": "viz-state/*",
                "verification": "validate/**/*",
                "logs": "**/*.log",
            }.items()
        }
        write(path, facts)
        count = facts["validation"]
        counts = f"{count['successes']}/{count['episodes']}" if count else "not run"
        print(f"[e2e] recorded status={facts['status']} exit_status={code} validation={counts}")
        print(f"[e2e] result={path.resolve()}")
        return 1 if int(args.value) == 0 and code else 0
    write(path, facts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
