#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the ``I4H profiling proposal:`` record for one optimization (NVBug 7185605).

The profile skill proposes one change and stops until the user accepts it (AGENTS.md). Some changes alter what
the workflow means, not only how fast it runs: a step cap, a success rule, the physics time step, decimation,
solver iterations, a camera input a policy consumes or the recorded HDF5 contract
(skills/i4h-workflow-profile/SKILL.md, Optimize). This script classifies the change against
``scripts/profile_meaning_settings.json`` and prints the record with ``alters_meaning`` set, so the proposal says
so instead of leaving it to the reader:

    python3 scripts/profile_proposal.py --id <id> --change "<one change>" --expected-ms <ms/step> \\
        --files <owning file> [...] [--setting <name> ...]

``--setting`` names the configuration fields the change sets (for example ``contact_coupling_iterations``).
A change that alters meaning gets a sentence saying so and needs the user's explicit request; the Local Agent's
profile-approval hook refuses a record whose ``alters_meaning`` disagrees with this classification. Exit 2 on a
malformed proposal. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / "scripts" / "profile_meaning_settings.json"
ID = re.compile(r"^[a-zA-Z0-9_-]{1,80}$")
PREFIX = "I4H profiling proposal: "


def load(path: Path = SETTINGS) -> list[dict]:
    return json.loads(path.read_text())["settings"]


def meaning_changes(
    change: str, files: list[str], settings: list[str] = (), table: list[dict] | None = None
) -> list[str]:
    """The names of the meaning-changing settings a proposal touches, in table order ([] = speed only)."""
    text = "\n".join([change, *settings])
    names = []
    for entry in table if table is not None else load():
        hit = any(re.search(p, text, re.IGNORECASE) for p in entry.get("patterns", []))
        hit = hit or any(f.replace("\\", "/").lstrip("./") in entry.get("files", []) for f in files)
        if hit:
            names.append(entry["name"])
    return names


def record(pid: str, change: str, expected_ms: float, files: list[str], settings: list[str] = ()) -> dict:
    if not ID.match(pid or ""):
        raise ValueError("--id: 1-80 letters, digits, '_' or '-'")
    if not change.strip():
        raise ValueError("--change: describe the one change")
    if not expected_ms > 0:
        raise ValueError("--expected-ms: the expected saving in ms per step, above 0")
    if not files:
        raise ValueError("--files: the owning source files the change edits")
    found = meaning_changes(change, files, settings)
    out = {
        "id": pid,
        "change": change.strip(),
        "expected_ms_per_step": expected_ms,
        "files": files,
        "alters_meaning": bool(found),
    }
    if found:
        out["meaning"] = found
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--id", required=True)
    p.add_argument("--change", required=True)
    p.add_argument("--expected-ms", type=float, required=True)
    p.add_argument("--files", nargs="+", required=True)
    p.add_argument("--setting", action="append", default=[])
    a = p.parse_args(argv)
    try:
        rec = record(a.id, a.change, a.expected_ms, a.files, a.setting)
    except ValueError as e:
        print(f"profile_proposal: {e}", file=sys.stderr)
        return 2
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
