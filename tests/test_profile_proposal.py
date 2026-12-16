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


def baseline(tmp_path: Path, env_step: float = 29.683, tick: float = 0.125, record: float = 0.592) -> Path:
    """A run directory with the per-step table scripts/nsys_step_table.py writes."""
    (tmp_path / "nsys").mkdir()
    phases = [
        {"phase": "tick", "ms_per_step": tick, "share_of_step": tick / 30},
        {"phase": "env.step", "ms_per_step": env_step, "share_of_step": env_step / 30},
        {"phase": "record", "ms_per_step": record, "share_of_step": record / 30},
        {"phase": "env.step without record", "ms_per_step": env_step - record, "share_of_step": 0.9},
    ]
    (tmp_path / "nsys" / "step_table.json").write_text(json.dumps({"run_dir": str(tmp_path), "phases": phases}))
    return tmp_path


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
    tree = ast.parse((ROOT / "arena/i4h_arena/medical/catheter_spec.py").read_text())
    names = [
        elt.elts[0].value
        for node in tree.body
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "_NUMERICAL_ITERATIONS" for t in node.targets)
        for elt in node.value.elts
    ]
    assert names, "_NUMERICAL_ITERATIONS not found"
    for name in names:
        assert pp.meaning_changes(f"Change {name}", ["arena/x.py"]) == ["solver iterations"], name


def _cli(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts/profile_proposal.py"), *argv], capture_output=True, text=True
    )


def test_the_record_and_its_warning(tmp_path: Path) -> None:
    run = baseline(tmp_path)
    out = _cli(
        "--run-dir",
        str(run),
        "--id",
        "coupling-16",
        "--change",
        "Reduce contact_coupling_iterations from 32 to 16",
        "--expected-ms",
        "8",
        "--files",
        "arena/i4h_arena/medical/catheter_spec.py",
    )
    assert out.returncode == 0, out.stderr
    lines = out.stdout.splitlines()
    assert lines[0].startswith(
        "Dominant phase: env.step without record 29.091 ms/step; owning file: the Scene under arena/i4h_arena/scenes/"
    )
    assert "alters what the workflow means" in lines[1] and '"alters_meaning":true' in lines[1]
    rec = json.loads(lines[-1].removeprefix(pp.PREFIX))
    assert (
        rec["alters_meaning"] is True and rec["meaning"] == ["solver iterations"] and rec["expected_ms_per_step"] == 8
    )
    assert rec["dominant_phase"] == "env.step without record" and rec["dominant_ms_per_step"] == 29.091
    assert rec["owner"] == pp.load(key="owners")["env.step"]


def test_the_dominant_phase_follows_the_table(tmp_path: Path) -> None:
    # A policy-bound step: tick dominates, so the owner is the policy, not the scene.
    run = baseline(tmp_path, env_step=5.0, tick=40.0, record=1.0)
    rec = pp.record(
        "policy-1", "Batch the policy's observation copies", 3, ["arena/i4h_arena/policies/x.py"], run_dir=run
    )
    assert rec["dominant_phase"] == "tick" and rec["owner"] == pp.load(key="owners")["tick"]


def test_a_speed_only_record_has_alters_meaning_false(tmp_path: Path) -> None:
    rec = pp.record(
        "gate-1",
        "Gate camera renders to the steps that read them",
        2,
        ["scripts/run_workflow.py"],
        run_dir=baseline(tmp_path),
    )
    assert rec["alters_meaning"] is False and "meaning" not in rec


@pytest.mark.parametrize(
    "change",
    [
        "Run endoluminal_navigation profiling/evaluation headless when viewport rendering is not needed",
        "Turn the visible viewport off during the demo",
        "Use --headless for the demo",
        "Switch to headless runs",
        "Run the demo headless instead of visible",
    ],
)
def test_a_headless_or_visible_switch_is_refused(tmp_path: Path, change: str) -> None:
    out = _cli(
        "--run-dir",
        str(baseline(tmp_path)),
        "--id",
        "hl-1",
        "--change",
        change,
        "--expected-ms",
        "19.5",
        "--files",
        "scripts/run_workflow.py",
    )
    assert out.returncode == 2 and "is not an optimization" in out.stderr and not out.stdout


def test_a_run_dir_without_a_step_table_exits_2(tmp_path: Path) -> None:
    out = _cli(
        "--run-dir",
        str(tmp_path),
        "--id",
        "p-1",
        "--change",
        "Gate renders",
        "--expected-ms",
        "1",
        "--files",
        "scripts/run_workflow.py",
    )
    assert out.returncode == 2 and "nsys_step_table.py" in out.stderr


@pytest.mark.parametrize("args", [["--id", "bad id"], ["--expected-ms", "0"], ["--change", " "]])
def test_a_malformed_proposal_exits_2(tmp_path: Path, args: list[str]) -> None:
    base = {"--run-dir": str(baseline(tmp_path)), "--id": "p-1", "--change": "Gate renders", "--expected-ms": "1"}
    base.update(dict(zip(args[::2], args[1::2], strict=False)))
    argv = [x for kv in base.items() for x in kv] + ["--files", "scripts/run_workflow.py"]
    assert _cli(*argv).returncode == 2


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


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js 18 or newer")
def test_the_hook_refuses_the_same_run_settings_as_the_script() -> None:
    plugin = ROOT / "local-agent/opencode-plugin/profile-approval.js"
    changes = ["Run the demo headless", "Turn the visible viewport off", "Cache the fluoroscopy env mask"]
    js = (
        f"import({json.dumps(plugin.as_uri())}).then(m => console.log(JSON.stringify("
        f"{json.dumps(changes)}.map((c) => Boolean(m.notOptimization(c))))))"
    )
    out = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [pp.not_optimization(c) is not None for c in changes] == [True, True, False]


def test_every_documented_iteration_override_alters_meaning() -> None:
    # Greptile on #427: I4H_CATHETER_CONTACT_ITERATIONS and the other override variables, read from the source.
    tree = ast.parse((ROOT / "arena/i4h_arena/medical/catheter_spec.py").read_text())
    env = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and any(getattr(t, "id", "").endswith("_ENV_VAR") for t in node.targets)
        and str(node.value.value).startswith("I4H_CATHETER_")
        and any(k in str(node.value.value) for k in ("ITERATIONS", "SWEEPS", "PASSES"))
    ]
    assert {"I4H_CATHETER_VESSEL_SWEEPS", "I4H_CATHETER_CONTAINMENT_PASSES"} <= set(env), env
    for name in env + ["I4H_CATHETER_CONTACT_ITERATIONS"]:
        assert pp.meaning_changes(f"Set {name} to 16", ["arena/x.py"]) == ["solver iterations"], name


@pytest.mark.parametrize(
    "path",
    [
        "scripts/../common/i4h_common/episode.py",
        "./common/i4h_common/episode.py",
        str(ROOT / "common/i4h_common/episode.py"),
    ],
)
def test_a_contract_file_by_another_path_alters_meaning(path: str) -> None:
    assert pp.meaning_changes("Drop diagnostics", [path]) == ["recorded HDF5 contract"]


def test_an_infinite_estimate_is_refused(tmp_path: Path) -> None:
    out = _cli(
        "--run-dir",
        str(baseline(tmp_path)),
        "--id",
        "p-1",
        "--change",
        "Gate renders",
        "--expected-ms",
        "inf",
        "--files",
        "scripts/run_workflow.py",
    )
    assert out.returncode == 2 and not out.stdout


def test_recording_dominates_when_it_is_most_of_the_step(tmp_path: Path) -> None:
    # record runs inside env.step: 45 of 50 ms recording makes the recorder the owner, not the scene.
    run = baseline(tmp_path, env_step=50.0, tick=1.0, record=45.0)
    rec = pp.record(
        "rec-1", "Read camera frames back once per step", 10, ["arena/i4h_arena/environments.py"], run_dir=run
    )
    assert rec["dominant_phase"] == "record" and rec["owner"] == pp.load(key="owners")["record"]


@pytest.mark.parametrize(
    "change",
    [
        "Cache fluoroscopy buffers for headless runs",
        "Skip a redundant copy in headless mode",
        "Run the demo while caching buffers for headless runs",
    ],
)
def test_a_change_that_only_mentions_headless_is_allowed(tmp_path: Path, change: str) -> None:
    rec = pp.record("hl-ok", change, 1, ["arena/i4h_arena/sensors/fluoroscopy.py"], run_dir=baseline(tmp_path))
    assert rec["alters_meaning"] is False


def _profiled(run: Path, workflow: str = "endoluminal_navigation", mode: str = "demo") -> Path:
    (run / "profile.json").write_text(json.dumps({"workflow": workflow, "mode": mode, "warmup_steps": 20}))
    return run


def test_the_owner_is_the_workflows_scene_file(tmp_path: Path) -> None:
    # The rubric asks for the dominant phase "with its owning file", not the skill's directory description.
    run = _profiled(baseline(tmp_path))
    rec = pp.record(
        "cache-1", "Cache unchanged fluoroscopy inputs", 0.2, ["arena/i4h_arena/sensors/fluoroscopy.py"], run_dir=run
    )
    assert rec["owner"] == "arena/i4h_arena/scenes/endoluminal_navigation.py"
    assert "arena/i4h_arena/scenes/manifest/endoluminal_navigation.yaml" in rec["owner_files"]
    out = _cli(
        "--run-dir",
        str(run),
        "--id",
        "cache-1",
        "--change",
        "Cache unchanged fluoroscopy inputs",
        "--expected-ms",
        "0.2",
        "--files",
        "arena/i4h_arena/sensors/fluoroscopy.py",
    )
    assert "owning file: arena/i4h_arena/scenes/endoluminal_navigation.py" in out.stdout.splitlines()[0]


def test_a_policy_bound_step_names_the_modes_policy_file(tmp_path: Path) -> None:
    run = _profiled(baseline(tmp_path, env_step=5.0, tick=40.0, record=1.0), mode="policy_n17")
    rec = pp.record(
        "policy-2", "Batch the policy's observation copies", 3, ["arena/i4h_arena/policies/gr00t_n17.py"], run_dir=run
    )
    assert rec["dominant_phase"] == "tick" and rec["owner"] == "arena/i4h_arena/policies/gr00t_n17.py"


def test_recording_names_the_environments_file(tmp_path: Path) -> None:
    run = _profiled(baseline(tmp_path, env_step=50.0, tick=1.0, record=45.0))
    assert pp.record("rec-2", "Read frames back once", 10, ["arena/i4h_arena/environments.py"], run_dir=run)[
        "owner"
    ] == ("arena/i4h_arena/environments.py")
