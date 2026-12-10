#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Report skills whose files no longer match their ``skill.oms.sig`` (NVBug 7079852).

Each ``skills/<name>/skill.oms.sig`` is a Sigstore bundle whose DSSE payload is an in-toto
statement; its ``predicate.resources`` list the sha256 of every file in the skill directory
when the NVSkills service signed it. Any later edit to a skill, including ``SKILL.md`` and
``evals/evals.json``, breaks that signature, and the NVIDIA/skills catalog then keeps serving
the last signed copy. This script finds the drift without the signing certificate or any
dependency: it does not verify the signature itself (``model_signing verify`` does, see
TESTING.md), only whether the signed digests still describe the files.

For each skill it reports files whose digest changed, signed files that are gone, files in
the directory (tracked or not ignored by git, or on disk outside a git checkout) that the signature does not
cover, and a missing ``skill.oms.sig`` or ``BENCHMARK.md``. By default it prints the report and
exits 0; ``--all`` exits 1 when any skill drifted, for use as a release gate.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIGNATURE = "skill.oms.sig"
BENCHMARK = "BENCHMARK.md"


@dataclass
class SkillReport:
    """What no longer matches in one skill directory."""

    name: str
    missing: list[str] = field(default_factory=list)  # skill.oms.sig or BENCHMARK.md absent
    changed: list[str] = field(default_factory=list)  # signed digest differs from the file
    removed: list[str] = field(default_factory=list)  # signed, but no longer in the directory
    unsigned: list[str] = field(default_factory=list)  # in the directory, not in the signature

    @property
    def ok(self) -> bool:
        return not (self.missing or self.changed or self.removed or self.unsigned)

    def lines(self) -> list[str]:
        if self.ok:
            return [f"{self.name}: OK"]
        result = [f"{self.name}: DRIFT"]
        for label, items in (
            ("missing", self.missing),
            ("digest differs", self.changed),
            ("signed but absent", self.removed),
            ("not signed", self.unsigned),
        ):
            result += [f"  {label}: {item}" for item in items]
        return result


def signed_resources(signature: Path) -> tuple[dict[str, str], list[str]]:
    """Return ``({relative path: sha256}, ignore_paths)`` from a skill.oms.sig bundle."""
    bundle = json.loads(signature.read_text(encoding="utf-8"))
    envelope = bundle.get("dsseEnvelope", bundle)
    statement = json.loads(base64.b64decode(envelope["payload"]))
    predicate = statement["predicate"]
    digests = {}
    for resource in predicate["resources"]:
        if resource.get("algorithm", "sha256") != "sha256":
            raise ValueError(f"{signature}: {resource['name']} uses {resource['algorithm']}, not sha256")
        digests[resource["name"]] = resource["digest"]
    return digests, list((predicate.get("serialization") or {}).get("ignore_paths") or [])


def skill_files(skill: Path) -> list[str]:
    """Files of ``skill`` relative to it on disk: in a checkout the tracked ones and the untracked ones
    git does not ignore (``model_signing verify`` hashes those too), otherwise every file."""
    try:
        listed = subprocess.run(
            ["git", "-C", str(skill), "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "."],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return sorted(path.relative_to(skill).as_posix() for path in skill.rglob("*") if path.is_file())
    return sorted(name for name in set(listed.split("\0")) if name and (skill / name).is_file())


def _ignored(name: str, ignore_paths: list[str]) -> bool:
    return name == SIGNATURE or any(name == path or name.startswith(f"{path}/") for path in ignore_paths)


def check_skill(skill: Path) -> SkillReport:
    """Compare one skill directory with its signature."""
    report = SkillReport(skill.name)
    report.missing = [name for name in (SIGNATURE, BENCHMARK) if not (skill / name).is_file()]
    if SIGNATURE in report.missing:
        return report
    digests, ignore_paths = signed_resources(skill / SIGNATURE)
    files = [name for name in skill_files(skill) if not _ignored(name, ignore_paths)]
    for name, digest in sorted(digests.items()):
        path = skill / name
        if not path.is_file():
            report.removed.append(name)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            report.changed.append(name)
    report.unsigned = [name for name in files if name not in digests]
    return report


def skill_dirs(skills_root: Path) -> list[Path]:
    """Every skill directory: a direct child of ``skills_root`` holding a SKILL.md."""
    return sorted(path.parent for path in skills_root.glob("*/SKILL.md"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--all", action="store_true", help="exit 1 if any skill drifted from its signature (release gate)"
    )
    parser.add_argument(
        "--skills-dir", type=Path, default=ROOT / "skills", help="directory holding the skills (default: skills/)"
    )
    parser.add_argument("skills", nargs="*", help="skill names to check (default: every skill)")
    args = parser.parse_args(argv)

    dirs = skill_dirs(args.skills_dir)
    if args.skills:
        known = {path.name: path for path in dirs}
        if unknown := sorted(set(args.skills) - set(known)):
            parser.error(f"no skill named {', '.join(unknown)} in {args.skills_dir}")
        dirs = [known[name] for name in args.skills]
    if not dirs:
        parser.error(f"no skills (*/SKILL.md) in {args.skills_dir}")

    reports = [check_skill(path) for path in dirs]
    for report in reports:
        print("\n".join(report.lines()))
    drifted = [report.name for report in reports if not report.ok]
    print(
        f"\n{len(reports) - len(drifted)} of {len(reports)} skills match their signature"
        + (f"; re-sign: {', '.join(drifted)}" if drifted else "")
    )
    return 1 if args.all and drifted else 0


if __name__ == "__main__":
    sys.exit(main())
