# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""scripts/profile_proposal.py and scripts/profile_meaning_settings.json (NVBug 7185605): a profiling proposal
says when its change alters what the workflow means, the classification covers every numerical iteration count,
and the Local Agent hook classifies the same way."""

from __future__ import annotations

import ast
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("profile_proposal", ROOT / "scripts" / "profile_proposal.py")
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)

CASES = [
    (
        "Reduce the numerical catheter default contact_coupling_iterations from 32 to 16",
        ["arena/x.py"],
        ["solver iterations"],
    ),
    ("Lower vessel_sweeps to 1", ["arena/x.py"], ["solver iterations"]),
    ("Raise sim.dt to 1/60", ["arena/x.py"], ["physics time step"]),
    ("Double the decimation", ["arena/x.py"], ["decimation"]),
    ("Lower max_episode_steps to 200", ["arena/x.py"], ["step cap"]),
    ("Render fluoroscopy at a 256 resolution", ["arena/x.py"], ["camera input a policy consumes"]),
    ("Stop recording the wrist camera", ["common/i4h_common/episode.py"], ["recorded HDF5 contract"]),
    ("Gate camera renders to the steps that read them", ["scripts/run_workflow.py"], []),
    ("Reuse the route position instead of recomputing it each substep call", ["arena/x.py"], []),
]


@pytest.mark.parametrize("change,files,expected", CASES)
def test_the_change_is_classified(change: str, files: list[str], expected: list[str]) -> None:
    assert pp.meaning_changes(change, files) == expected


def test_a_setting_name_alone_is_enough() -> None:
    assert pp.meaning_changes("Speed up the catheter step", ["arena/x.py"], ["containment_passes"]) == [
        "solver iterations"
    ]


def test_every_numerical_iteration_count_alters_meaning() -> None:
    # The catheter's documented iteration overrides (_NUMERICAL_ITERATIONS) are read from the source, not imported.
    tree = ast.parse((ROOT / "arena/i4h_arena/medical/newton_catheter_physics.py").read_text())
    names = [
        elt.elts[0].value
        for node in tree.body
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "_NUMERICAL_ITERATIONS" for t in node.targets)
        for elt in node.value.elts
    ]
    assert names, "_NUMERICAL_ITERATIONS not found"
    for name in names:
        assert pp.meaning_changes(f"Change {name}", ["arena/x.py"]) == ["solver iterations"], name


def test_the_record_and_its_warning() -> None:
    out = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/profile_proposal.py"),
            "--id",
            "coupling-16",
            "--change",
            "Reduce contact_coupling_iterations from 32 to 16",
            "--expected-ms",
            "8",
            "--files",
            "arena/i4h_arena/medical/newton_catheter_physics.py",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = out.stdout.splitlines()
    assert "alters what the workflow means" in lines[0]
    assert '"alters_meaning":true' in lines[0]
    rec = json.loads(lines[-1].removeprefix(pp.PREFIX))
    assert (
        rec["alters_meaning"] is True and rec["meaning"] == ["solver iterations"] and rec["expected_ms_per_step"] == 8
    )


def test_a_speed_only_record_has_alters_meaning_false() -> None:
    rec = pp.record("gate-1", "Gate camera renders to the steps that read them", 2, ["scripts/run_workflow.py"])
    assert rec["alters_meaning"] is False and "meaning" not in rec


@pytest.mark.parametrize("args", [["--id", "bad id"], ["--expected-ms", "0"], ["--change", " "]])
def test_a_malformed_proposal_exits_2(args: list[str]) -> None:
    base = {"--id": "p-1", "--change": "Gate renders", "--expected-ms": "1"}
    base.update(dict(zip(args[::2], args[1::2], strict=False)))
    argv = [x for kv in base.items() for x in kv] + ["--files", "scripts/run_workflow.py"]
    assert (
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/profile_proposal.py"), *argv], capture_output=True
        ).returncode
        == 2
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js 18 or newer")
def test_the_hook_classifies_like_the_script() -> None:
    plugin = ROOT / "local-agent/opencode-plugin/profile-approval.js"
    cases = json.dumps([[c, f] for c, f, _ in CASES])
    js = (
        f"import({json.dumps(plugin.as_uri())}).then(m => console.log(JSON.stringify("
        f"{cases}.map(([c, f]) => m.meaningChanges(c, f)))))"
    )
    out = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [pp.meaning_changes(c, f) for c, f, _ in CASES]
