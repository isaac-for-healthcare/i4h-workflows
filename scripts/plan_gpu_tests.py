#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Select GPU checks for a complete PR diff, before allocating an RTX runner."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

from run_tests import GPU_SMOKES, GPU_TESTS, ROOT

SCISSORS = "scissor_pick_and_place"
SCAN = "ultrasound_liver_scan"
TROCAR = "assemble_trocar"
AORTA = "endoluminal_aorta_fluoroscopy"
NAVIGATION = ("endoluminal_navigation", "endoluminal_navigation_arm")

# These projects and offline utilities aren't used by any recorded mode.
NON_GPU_DIRS = (
    "docs/",
    "skills/",
    "local-agent/",
    "tools/",
    "tests/",
    "common/tests/",
    "arena/tests/",
    "rl/tests/",
    "rl/config/",
    "rl/profiles/",
    "tasks/gr00t_n15/tests/",
    "tasks/gr00t_n16/",
    "tasks/gr00t_n17/",
    "tasks/openpi_pi0/",
)
NON_GPU_FILES = {
    "scripts/navigation_step_budget.json",
    "scripts/nsight_profile_png_256.py",
    "scripts/nsys_step_table.py",
    "scripts/profile_meaning_settings.json",
    "scripts/profile_proposal.py",
}

# Only narrow a change when we know the consumers. In particular the arm
# inherits the free navigation scene and both use the same numerical envcfg.
ARENA_CHECKS = {
    "policies/scissors.py": (SCISSORS,),
    "embodiments/so_arm.py": (SCISSORS,),
    "embodiments/manifest/so101.yaml": (SCISSORS,),
    "policies/scan.py": (SCAN,),
    "embodiments/franka.py": (SCAN,),
    "embodiments/manifest/panda.yaml": (SCAN,),
    "policies/gr00t_n15.py": (TROCAR,),
    "embodiments/g1.py": (TROCAR,),
    "embodiments/manifest/g1_dex.yaml": (TROCAR,),
    "policies/aorta.py": (AORTA,),
    "embodiments/manifest/numerical_catheter.yaml": (AORTA,),
    "policies/catheter.py": NAVIGATION,
    "assets/fluoroscopy_catheter_navigation.py": NAVIGATION,
    "embodiments/catheter.py": NAVIGATION,
    "embodiments/franka_catheter.py": NAVIGATION,
    "embodiments/manifest/catheter.yaml": NAVIGATION,
    "embodiments/manifest/franka_catheter.yaml": NAVIGATION,
}
for scene, checks in {
    "soarm_scissors": (SCISSORS,),
    "panda_phantom": (SCAN,),
    "g1_trocar": (TROCAR,),
    AORTA: (AORTA,),
    NAVIGATION[0]: NAVIGATION,
    NAVIGATION[1]: (NAVIGATION[1],),
}.items():
    for pattern in ("scenes/{}.py", "scenes/manifest/{}.yaml", "assets/{}.py", "envcfg/{}.py"):
        ARENA_CHECKS[pattern.format(scene)] = checks


def checks_for_path(path: str) -> tuple[str, ...]:
    # The renderer validation imports this test module for its patient fixture.
    if path in ("scripts/validate_dependency_pins.py", "arena/tests/test_slang_fluoroscopy.py"):
        return ("dependency-pins",)
    if path.startswith(NON_GPU_DIRS) or path in NON_GPU_FILES:
        return ()
    if "/" not in path and path.endswith(".md"):
        return ()
    if path == "scripts/run_patient_shards.py":
        return NAVIGATION
    if path.startswith("rl/i4h_rl/") and path not in ("rl/i4h_rl/runtime.py", "rl/i4h_rl/__init__.py"):
        # Training doesn't run in a smoke. The launchers do import the RL runtime helper.
        return ()
    if path.startswith(("tasks/gr00t_n15/", "third_party/gr00t_n15_", "third_party/gr00t_action_head_")):
        return (TROCAR,)
    if path.startswith("workflows/") and path.endswith(".yaml"):
        workflow = Path(path).stem
        if workflow in GPU_TESTS:
            return (workflow,)
    if path.startswith("arena/i4h_arena/"):
        relative = path.removeprefix("arena/i4h_arena/")
        if relative.startswith("envcfg/endoluminal_navigation/"):
            return NAVIGATION
        if relative.startswith("medical/") or relative == "sensors/fluoroscopy.py":
            return ("dependency-pins", AORTA, *NAVIGATION)
        return ARENA_CHECKS.get(relative, GPU_TESTS)
    # Includes shared code, launchers, locks, setup, CI and unknown paths.
    return GPU_TESTS


def select_tests(paths: Iterable[str]) -> tuple[str, ...]:
    selected = {check for path in paths for check in checks_for_path(path)}
    return tuple(test for test in GPU_TESTS if test in selected)


def plan(base: str | None) -> tuple[str, ...]:
    if not base:
        print("No PR base, running the full GPU suite.", file=sys.stderr)
        return GPU_TESTS
    try:
        # Include both paths of a rename. NUL separation preserves every legal
        # filename, and the merge base includes earlier commits on a copied PR.
        diff = subprocess.check_output(
            ["git", "diff", "--no-renames", "--name-only", "-z", f"{base}...HEAD", "--"], cwd=ROOT
        )
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"Cannot determine PR changes ({error}), running the full GPU suite.", file=sys.stderr)
        return GPU_TESTS
    return select_tests(os.fsdecode(path) for path in diff.split(b"\0") if path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="PR base revision to compare with HEAD (default: full suite)")
    args = parser.parse_args()
    selected = plan(args.base)
    policies = {smoke.workflow for smoke in GPU_SMOKES if smoke.mode == "policy"}
    print("checks=" + " ".join(test for test in selected if test not in policies))
    print("policy=" + " ".join(test for test in selected if test in policies))


if __name__ == "__main__":
    main()
