#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the ``I4H profiling proposal:`` record for one optimization (NVBug 7185605).

The profile skill proposes one change aimed at the dominant phase and stops until the user accepts it (AGENTS.md).
This script makes the proposal say what the skill asks of it instead of leaving it to the reader:

- the dominant phase of the baseline, its ms per step and its owning code, read from the per-step table that
  ``scripts/nsys_step_table.py`` wrote into ``--run-dir`` (``nsys/step_table.json``) and the skill's phase-to-owner
  table (skills/i4h-workflow-profile/SKILL.md, Map phases to owners);
- whether the change alters what the workflow means, not only how fast it runs: a step cap, a success rule, the
  physics time step, decimation, solver iterations, a camera input a policy consumes or the recorded HDF5 contract
  (SKILL.md, Optimize), classified against ``scripts/profile_meaning_settings.json``.

A headless or visible switch is a different workload, not an optimization (SKILL.md: never compare a visible capture
with a headless one); the script refuses it. ::

    python3 scripts/profile_proposal.py --run-dir <baseline run dir> --id <id> --change "<one change>" \\
        --expected-ms <ms/step> --files <owning file> [...] [--setting <name> ...]

``--setting`` names the configuration fields the change sets (for example ``contact_coupling_iterations``).
A change that alters meaning gets a sentence saying so and needs the user's explicit request; the Local Agent's
profile-approval hook refuses a record whose ``alters_meaning`` disagrees with this classification. Exit 2 on a
malformed or refused proposal. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / "scripts" / "profile_meaning_settings.json"
ID = re.compile(r"^[a-zA-Z0-9_-]{1,80}$")
PREFIX = "I4H profiling proposal: "


def load(path: Path = SETTINGS, key: str = "settings"):
    return json.loads(path.read_text())[key]


def canonical(path: str) -> str:
    """A repository path as the hook resolves it: ``a/../b`` and absolute checkout paths name the same file."""
    p = Path(path.replace("\\", "/"))
    if p.is_absolute():
        try:
            p = p.resolve().relative_to(ROOT)
        except ValueError:
            return os.path.normpath(str(p))
    return os.path.normpath(str(p)).replace("\\", "/")


def meaning_changes(
    change: str, files: list[str], settings: list[str] = (), table: list[dict] | None = None
) -> list[str]:
    """The names of the meaning-changing settings a proposal touches, in table order ([] = speed only)."""
    text = "\n".join([change, *settings])
    names = []
    for entry in table if table is not None else load():
        hit = any(re.search(p, text, re.IGNORECASE) for p in entry.get("patterns", []))
        hit = hit or any(canonical(f) in entry.get("files", []) for f in files)
        if hit:
            names.append(entry["name"])
    return names


def not_optimization(change: str, table: list[dict] | None = None) -> dict | None:
    """The run-setting entry a change matches (a headless switch, ...), or None."""
    for entry in table if table is not None else load(key="not_optimizations"):
        if any(re.search(p, change, re.IGNORECASE) for p in entry.get("patterns", [])):
            return entry
    return None


def _workflow(name: str, root: Path = ROOT) -> tuple[str, dict[str, str]]:
    """A workflow's scene and each mode's policy, read from ``workflows/<specialty>/<name>.yaml`` (stdlib only)."""
    paths = sorted(root.glob(f"workflows/*/{name}.yaml"))
    if not paths:
        return "", {}
    scene, policies, mode = "", {}, None
    for line in paths[0].read_text().splitlines():
        if m := re.match(r"^scene:\s*([\w.-]+)", line):
            scene = m.group(1)
        elif m := re.match(r"^  ([\w-]+):\s*$", line):
            mode = m.group(1)
        elif mode and (m := re.match(r"^    policy:\s*([\w.]+)", line)):
            policies[mode] = m.group(1)
        elif mode and (m := re.match(r"^    server:\s*\{.*stack:\s*([\w-]+)", line)):
            policies.setdefault(mode, f"tasks.{m.group(1)}")
    return scene, policies


def owner_files(phase: str, run_dir: Path, root: Path = ROOT) -> list[str]:
    """The files that own a phase of the profiled workflow (SKILL.md, Map phases to owners), existing ones only.
    The workflow and mode come from the run directory's ``profile.json`` (written by ``run.sh --nsys-range``)."""
    try:
        meta = json.loads((Path(run_dir) / "profile.json").read_text())
    except (OSError, ValueError):
        return []
    scene, policies = _workflow(str(meta.get("workflow") or ""), root)
    base = phase.removesuffix(" without record")
    if base == "env.step" and scene:
        found = [
            f"arena/i4h_arena/scenes/{scene}.py",
            f"arena/i4h_arena/scenes/manifest/{scene}.yaml",
            f"arena/i4h_arena/envcfg/{scene}",
            f"arena/i4h_arena/envcfg/{scene}.py",
        ]
    elif base == "tick" and (policy := policies.get(str(meta.get("mode") or ""))):
        parts = policy.split(".")
        found = [f"tasks/{parts[1]}"] if parts[0] == "tasks" else ["/".join(["arena", *parts[:-1]]) + ".py"]
    elif base == "record":
        found = ["arena/i4h_arena/environments.py"]
    else:
        found = []
    return [f for f in found if (root / f).exists()]


def dominant(run_dir: Path, owners: dict | None = None) -> dict:
    """The baseline's dominant step phase from ``nsys/step_table.json``: phase, ms per step, share, owning code."""
    owners = owners if owners is not None else load(key="owners")
    path = Path(run_dir) / "nsys" / "step_table.json"
    if not path.is_file():
        raise ValueError(f"--run-dir: no {path}; run python3 scripts/nsys_step_table.py <run-dir> first")
    by_name = {p.get("phase"): p for p in json.loads(path.read_text()).get("phases") or []}
    # record runs inside env.step: compare it with env.step without record, not with the whole env.step.
    names = ["tick", "record", "env.step without record" if "env.step without record" in by_name else "env.step"]
    phases = [by_name[n] for n in names if n in by_name]
    if not phases:
        raise ValueError(f"{path} has no {', '.join(owners)} phase")
    top = max(phases, key=lambda p: p.get("ms_per_step") or 0)
    files = owner_files(top["phase"], run_dir)
    return {
        "phase": top["phase"],
        "ms_per_step": round(float(top["ms_per_step"]), 3),
        "share_of_step": round(float(top.get("share_of_step") or 0), 3),
        # the owning file when the workflow resolves it, else the skill's description of the owning code
        "owner": files[0] if files else owners[top["phase"].removesuffix(" without record")],
        "owner_files": files,
    }


def record(
    pid: str,
    change: str,
    expected_ms: float,
    files: list[str],
    settings: list[str] = (),
    run_dir: Path | None = None,
) -> dict:
    if not ID.match(pid or ""):
        raise ValueError("--id: 1-80 letters, digits, '_' or '-'")
    if not change.strip():
        raise ValueError("--change: describe the one change")
    if not (math.isfinite(expected_ms) and expected_ms > 0):
        raise ValueError("--expected-ms: the expected saving in ms per step, above 0")
    if not files:
        raise ValueError("--files: the owning source files the change edits")
    if run_dir is None:
        raise ValueError("--run-dir: the baseline capture's run directory")
    if bad := not_optimization(change):
        raise ValueError(f"{bad['name']} is not an optimization: {bad['why']}")
    top = dominant(run_dir)
    found = meaning_changes(change, files, settings)
    out = {
        "id": pid,
        "change": change.strip(),
        "expected_ms_per_step": expected_ms,
        "files": files,
        "dominant_phase": top["phase"],
        "dominant_ms_per_step": top["ms_per_step"],
        "owner": top["owner"],
        "owner_files": top["owner_files"],
        "alters_meaning": bool(found),
    }
    if found:
        out["meaning"] = found
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--id", required=True)
    p.add_argument("--change", required=True)
    p.add_argument("--expected-ms", type=float, required=True)
    p.add_argument("--files", nargs="+", required=True)
    p.add_argument("--setting", action="append", default=[])
    a = p.parse_args(argv)
    try:
        rec = record(a.id, a.change, a.expected_ms, a.files, a.setting, a.run_dir)
    except ValueError as e:
        print(f"profile_proposal: {e}", file=sys.stderr)
        return 2
    also = [f for f in rec["owner_files"] if f != rec["owner"]]
    print(
        f"Dominant phase: {rec['dominant_phase']} {rec['dominant_ms_per_step']} ms/step; owning file: {rec['owner']}"
        + (f" (also {', '.join(also)})" if also else "")
    )
    if rec["alters_meaning"]:
        print(
            f"This change alters what the workflow means, not only its speed ({', '.join(rec['meaning'])}); "
            "it is out of scope unless you explicitly ask for it. To accept it anyway, reply "
            f'I4H authorization: {{"profile_proposal":"{rec["id"]}","alters_meaning":true}}'
        )
    print(PREFIX + json.dumps(rec, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
