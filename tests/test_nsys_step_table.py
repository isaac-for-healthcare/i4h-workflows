# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""scripts/nsys_step_table.py divides each phase by the captured step count (NVBug 7184853).

A Local Agent profile report gave ``:record`` per instance (1.75 ms, 6.99 ms over 4 instances) instead of per step
(6.99 ms over the 1 ``:env.step`` instance) and never stated that only one step was captured.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
PUSHPOP_HEADER = (
    '"Time (%)","Total Time (ns)","Instances","Avg (ns)","Med (ns)","Min (ns)","Max (ns)","StdDev (ns)","Style","Range"'
)
GPU_PROJ_HEADER = (
    '"Range","Style","Total Proj Time (ns)","Total Range Time (ns)","Range Instances","Proj Avg (ns)",'
    '"Proj Med (ns)","Proj Min (ns)","Proj Max (ns)","Proj StdDev (ns)","Total GPU Ops","Avg GPU Ops",'
    '"Avg Range Lvl","Avg Num Child"'
)


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("nsys_step_table", ROOT / "scripts" / "nsys_step_table.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _capture(run_dir: Path, ranges: dict[str, tuple[int, int, int]], gpu: dict[str, tuple[int, int]] | None = None):
    """A run directory with nsys stats CSVs: {range: (total ns, instances, stddev ns)}, {range: (proj, range ns)}."""
    (run_dir / "nsys").mkdir(parents=True)
    rows = [PUSHPOP_HEADER]
    for name, (total, instances, stddev) in ranges.items():
        rows.append(f'0.0,{total},{instances},0,0,0,0,{stddev},"PushPop",":{name}"')
    (run_dir / "nsys" / "stats_nvtx_pushpop_sum.csv").write_text("\n".join(rows) + "\n")
    if gpu is not None:
        rows = [GPU_PROJ_HEADER]
        for name, (projected, range_time) in gpu.items():
            rows.append(f'":{name}","PushPop",{projected},{range_time},1,0,0,0,0,0,10,10,0,0')
        (run_dir / "nsys" / "stats_nvtx_gpu_proj_sum.csv").write_text("\n".join(rows) + "\n")
    (run_dir / "profile.nsys-rep").write_bytes(b"")
    return run_dir


def test_record_is_per_step_and_one_step_is_too_few(tmp_path, capsys) -> None:
    module = _load()
    run_dir = _capture(
        tmp_path / "run",
        {"env.step": (9_100_000, 1, 0), "tick": (2_000_000, 1, 0), "record": (6_988_321, 4, 300_000)},
    )
    (run_dir / "profile.json").write_text(
        '{"workflow": "scissor_pick_and_place", "mode": "rule-based", "warmup_steps": 50}'
    )

    assert module.main([str(run_dir)]) == 3

    out = capsys.readouterr().out
    assert "captured steps (:env.step instances): 1" in out
    assert "workflow: scissor_pick_and_place  mode: rule-based  warmup: 50" in out
    record = next(line for line in out.splitlines() if line.startswith("record "))
    assert record.split()[1] == "6.988"
    assert "insufficient capture: 1 captured steps" in out
    table = json.loads((run_dir / "nsys" / "step_table.json").read_text())
    phases = {phase["phase"]: phase for phase in table["phases"]}
    assert phases["record"]["ms_per_step"] == pytest.approx(6.988321)
    assert phases["env.step without record"]["ms_per_step"] == pytest.approx(9.1 - 6.988321)
    assert table["step_ms"] == pytest.approx(11.1)


def test_a_multi_step_capture_divides_by_the_step_count(tmp_path, capsys) -> None:
    module = _load()
    run_dir = _capture(
        tmp_path / "run",
        {
            "env.step": (400_000_000, 40, 500_000),
            "tick": (100_000_000, 40, 200_000),
            "record": (80_000_000, 160, 100_000),
            "fluoroscopy": (120_000_000, 40, 0),
        },
        gpu={"env.step": (300_000_000, 400_000_000), "tick": (5_000_000, 100_000_000)},
    )

    assert module.main([str(run_dir)]) == 0

    out = capsys.readouterr().out
    assert "warmup: unknown" in out
    lines = {
        line.split()[0]: line.split() for line in out.splitlines() if line and line.split()[0] in ("tick", "record")
    }
    assert lines["tick"][1:5] == ["2.500", "20.0%", "0.125", "0.05"]
    assert lines["record"][1:3] == ["2.000", "16.0%"]
    env_step = next(line for line in out.splitlines() if line.startswith("env.step "))
    assert env_step.split()[1:5] == ["10.000", "80.0%", "7.500", "0.75"]
    assert "fluoroscopy" in out.split("other ranges")[1]
    assert "insufficient capture" not in out


def test_gpu_proj_columns_that_do_not_match_are_named(tmp_path, capsys) -> None:
    """The gpu_proj column names come from the nsys docs; a report that names them otherwise must not pass silently."""
    module = _load()
    run_dir = _capture(tmp_path / "run", {"env.step": (400_000_000, 40, 0)})
    (run_dir / "nsys" / "stats_nvtx_gpu_proj_sum.csv").write_text(
        '"Range","Style","Total Projected (ns)","Total Range (ns)"\n":env.step","PushPop",300000000,400000000\n'
    )

    assert module.main([str(run_dir)]) == 0

    out = capsys.readouterr().out
    assert "warning: stats_nvtx_gpu_proj_sum.csv has no row with a known range" in out
    assert "expected columns 'Range', 'Total Proj Time (ns)', 'Total Range Time (ns)'" in out
    assert "found 'Range', 'Style', 'Total Projected (ns)', 'Total Range (ns)'" in out
    assert json.loads((run_dir / "nsys" / "step_table.json").read_text())["warnings"]
    # Matching columns give no warning.
    matching = _capture(tmp_path / "ok", {"env.step": (400_000_000, 40, 0)}, gpu={"env.step": (3, 4)})
    module.main([str(matching)])
    assert "warning:" not in capsys.readouterr().out


def test_the_derived_row_is_not_told_to_recapture(tmp_path, capsys) -> None:
    module = _load()
    ranges = {"env.step": (400_000_000, 40, 500_000), "record": (80_000_000, 160, 100_000)}
    before = _capture(tmp_path / "before", ranges)
    after = _capture(tmp_path / "after", ranges)

    module.main([str(before), "--compare", str(after)])

    out = capsys.readouterr().out.split("before -> after, per step:")[1]
    derived = next(line for line in out.splitlines() if line.startswith("env.step without record"))
    assert derived.endswith("derived: see env.step and record")
    record = next(line for line in out.splitlines() if line.startswith("record "))
    assert record.endswith("several instances per step: take one more capture of each")


def test_a_capture_without_env_step_is_refused(tmp_path, capsys) -> None:
    module = _load()
    run_dir = _capture(tmp_path / "run", {"tick": (1_000_000, 1, 0)})

    assert module.main([str(run_dir)]) == 2

    assert "has no :env.step range" in capsys.readouterr().err
    assert not (run_dir / "nsys" / "step_table.json").exists()


def test_compare_reports_the_change_per_step_against_the_spread(tmp_path, capsys) -> None:
    module = _load()
    before = _capture(tmp_path / "before", {"env.step": (400_000_000, 40, 500_000), "tick": (100_000_000, 40, 200_000)})
    after = _capture(tmp_path / "after", {"env.step": (300_000_000, 30, 400_000), "tick": (60_000_000, 30, 2_000_000)})

    assert module.main([str(before), "--compare", str(after)]) == 0

    out = capsys.readouterr().out.split("before -> after, per step:")[1]
    rows = {line.split()[0]: line for line in out.splitlines() if line.startswith(("env.step", "tick"))}
    # env.step: 10 ms -> 10 ms; tick: 2.5 ms -> 2.0 ms, within tick's 2 ms spread.
    assert rows["env.step"].split()[1:5] == ["10.000", "10.000", "+0.000", "+0.0%"]
    assert rows["tick"].split()[1:5] == ["2.500", "2.000", "-0.500", "-20.0%"]
    assert "within (noise)" in rows["tick"]
    comparison = json.loads((after / "nsys" / "step_table.json").read_text())
    assert comparison["compared_with"] == str(before.resolve())
    assert {row["phase"] for row in comparison["comparison"]} == {"tick", "env.step"}


def test_a_nested_range_has_a_share_and_is_compared(tmp_path, capsys) -> None:
    module = _load()
    before = _capture(
        tmp_path / "before",
        {
            "env.step": (400_000_000, 40, 500_000),
            "tick": (100_000_000, 40, 200_000),
            "fluoroscopy.drr": (200_000_000, 40, 300_000),
        },
        gpu={"fluoroscopy.drr": (150_000_000, 200_000_000)},
    )
    after = _capture(
        tmp_path / "after",
        {
            "env.step": (240_000_000, 40, 500_000),
            "tick": (100_000_000, 40, 200_000),
            "fluoroscopy.drr": (40_000_000, 40, 300_000),
        },
    )

    assert module.main([str(before), "--compare", str(after)]) == 0

    tables, comparison = capsys.readouterr().out.split("before -> after, per step:")
    drr = next(line for line in tables.splitlines() if line.startswith("fluoroscopy.drr "))
    # 5 ms of the 12.5 ms step, 3.75 ms of it projected on the GPU.
    assert drr.split()[1:5] == ["5.000", "40.0%", "3.750", "0.75"]
    row = next(line for line in comparison.splitlines() if line.startswith("fluoroscopy.drr "))
    assert row.split()[1:5] == ["5.000", "1.000", "-4.000", "-80.0%"]
    assert "beyond" in row
    saved = json.loads((after / "nsys" / "step_table.json").read_text())
    assert {row["phase"] for row in saved["comparison"]} == {"tick", "env.step", "fluoroscopy.drr"}


def test_a_report_without_csvs_is_exported_first(tmp_path, monkeypatch, capsys) -> None:
    module = _load()
    fake = tmp_path / "bin" / "nsys"
    fake.parent.mkdir()
    # A stand-in for `nsys stats` that writes what the real export does for one 25-step capture.
    fake.write_text(
        "#!/bin/sh\n"
        'if test "$1" = profile; then\n'
        "  for arg do\n"
        '    case "$arg" in --output=*) : > "${arg#--output=}.nsys-rep"; exit 0;; esac\n'
        "  done\n"
        "  exit 1\n"
        "fi\n"
        f'printf "%s\\n" "$*" > "{tmp_path}/nsys_args"\n'
        f"printf '%s\\n' '{PUSHPOP_HEADER}' '0,250000000,25,0,0,0,0,0,\"PushPop\",\":env.step\"'"
        " > nsys/stats_nvtx_pushpop_sum.csv\n"
    )
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")

    # Execute the guide's capture command with a stand-in profiler, then consume its output with the budget CLI.
    guide = (ROOT / "docs/workflows/endoluminal-profiling.md").read_text()
    capture = re.findall(r"```bash\n(.*?)```", guide, re.S)[0]
    subprocess.run(["bash", "-eu", "-c", capture], cwd=tmp_path, check=True)
    [run_dir] = (tmp_path / "runs/endoluminal_navigation").iterdir()
    budget = _budget(tmp_path / "budget.json", {"env.step": 12.0})
    assert module.main([str(run_dir), "--budget", str(budget), "--gpu", "NVIDIA GB300"]) == 0

    args = (tmp_path / "nsys_args").read_text()
    assert args.startswith("stats --force-export=true --format csv --output nsys/stats --report nvtx_pushpop_sum,")
    assert "captured steps (:env.step instances): 25" in capsys.readouterr().out


def test_a_run_directory_without_a_report_is_refused(tmp_path, capsys) -> None:
    module = _load()

    assert module.main([str(tmp_path)]) == 2

    assert "no profile.nsys-rep" in capsys.readouterr().err


def test_the_profile_skill_runs_the_script() -> None:
    skill = (ROOT / "skills" / "i4h-workflow-profile" / "SKILL.md").read_text()
    summarize = skill.split("\n## Summarize\n", 1)[1].split("\n## ", 1)[0]
    script = '"$I4H_WORKFLOWS/scripts/nsys_step_table.py"'
    assert script in summarize
    analysis = (ROOT / "skills" / "i4h-workflow-profile" / "references" / "nsys-analysis.md").read_text()
    assert script in analysis.split("## Compare two captures", 1)[1]
    # The export block cds into the run directory, and the Local Agent's shell keeps that cd.
    for text in (skill, analysis):
        assert "python3 scripts/nsys_step_table.py" not in text


def test_library_domain_ranges_are_left_out_and_long_names_keep_columns_aligned(tmp_path, capsys) -> None:
    run = _capture(
        tmp_path / "run", {"env.step": (2_000_000_000, 20, 0), "a_very_long_phase_name_over_24_chars": (1, 20, 0)}
    )
    csv_path = run / "nsys" / "stats_nvtx_pushpop_sum.csv"
    csv_path.write_text(
        csv_path.read_text() + '0.0,5,20,0,0,0,0,0,"PushPop","CCCL:cub::DeviceRadixSort"\n'
        '0.0,5,20,0,0,0,0,0,"PushPop","cubricUpdate"\n'
    )
    table = _load().step_table(run)
    names = [phase["phase"] for phase in table["other_ranges"]]
    assert names == ["a_very_long_phase_name_over_24_chars"]
    lines = _load().format_table(table).splitlines()
    header = next(line for line in lines if line.startswith("phase"))
    row = next(line for line in lines if line.startswith("a_very_long"))
    assert row.index(" ", len("a_very_long_phase_name_over_24_chars")) == len("a_very_long_phase_name_over_24_chars")
    assert header.index("ms/step") > len("a_very_long_phase_name_over_24_chars")


def _budget(path: Path, phases: dict[str, float], gpu: str = "GB300") -> Path:
    path.write_text(json.dumps({"gpus": {gpu: {"phases": phases}}}))
    return path


def _steady(run_dir: Path) -> Path:
    """25 captured steps: env.step 100 ms, tick 2 ms, fluoroscopy.drr 4 ms per step."""
    return _capture(
        run_dir,
        {
            "env.step": (2_500_000_000, 25, 1_000_000),
            "tick": (50_000_000, 25, 0),
            "fluoroscopy.drr": (100_000_000, 25, 0),
        },
    )


def test_a_capture_within_its_budget_passes(tmp_path, capsys) -> None:
    module = _load()
    run_dir = _steady(tmp_path / "run")
    budget = _budget(tmp_path / "budget.json", {"env.step": 120.0, "fluoroscopy.drr": 5.0})
    assert module.main([str(run_dir), "--budget", str(budget), "--gpu", "NVIDIA GB300"]) == 0
    out = capsys.readouterr().out
    assert "budget (" in out and "every budgeted phase is within its budget" in out


def test_a_phase_over_its_budget_exits_4_and_is_named(tmp_path, capsys) -> None:
    """NVBug 7203811: a change that brings a fixed bottleneck back fails the guard."""
    module = _load()
    run_dir = _steady(tmp_path / "run")
    budget = _budget(tmp_path / "budget.json", {"env.step": 80.0, "fluoroscopy.drr": 5.0})
    assert module.main([str(run_dir), "--budget", str(budget), "--gpu", "NVIDIA GB300"]) == 4
    out = capsys.readouterr().out
    assert "over budget: env.step 100.000 ms > 80.000 ms per step" in out
    assert "fluoroscopy.drr" not in out.split("budget (")[1]


def test_a_budgeted_phase_missing_from_the_capture_is_over_budget(tmp_path, capsys) -> None:
    module = _load()
    run_dir = _steady(tmp_path / "run")
    budget = _budget(tmp_path / "budget.json", {"catheter.control": 10.0})
    assert module.main([str(run_dir), "--budget", str(budget), "--gpu", "NVIDIA GB300"]) == 4
    assert "over budget: catheter.control no such range" in capsys.readouterr().out


def test_a_gpu_without_a_budget_entry_is_reported_and_not_judged(tmp_path, capsys) -> None:
    module = _load()
    run_dir = _steady(tmp_path / "run")
    budget = _budget(tmp_path / "budget.json", {"env.step": 1.0})
    assert module.main([str(run_dir), "--budget", str(budget), "--gpu", "NVIDIA A100"]) == 0
    assert "has no entry for GPU NVIDIA A100; not judged" in capsys.readouterr().out


@pytest.mark.parametrize(
    "gpu,matched",
    [
        ("NVIDIA A40", "A40"),
        ("a40", "A40"),
        ("DGX Station NVIDIA GB300", "GB300"),
        ("NVIDIA RTX A4000", None),
        ("NVIDIA A40M", None),
        ("NVIDIA GB3000", None),
        ("NotAnA40", None),
    ],
)
def test_budget_matching_uses_complete_model_names(tmp_path, capsys, gpu, matched) -> None:
    module = _load()
    run_dir = _steady(tmp_path / "run")
    budget = tmp_path / "budget.json"
    budget.write_text(
        json.dumps(
            {
                "gpus": {
                    "A40": {"phases": {"env.step": 80.0}},
                    "GB300": {"phases": {"env.step": 120.0}},
                }
            }
        )
    )

    assert module.main([str(run_dir), "--budget", str(budget), "--gpu", gpu]) == (4 if matched == "A40" else 0)
    output = capsys.readouterr().out
    if matched is None:
        assert f"has no entry for GPU {gpu}; not judged" in output
    else:
        assert f", {matched}):" in output


def test_a_malformed_budget_is_refused(tmp_path, capsys) -> None:
    module = _load()
    run_dir = _steady(tmp_path / "run")
    bad = tmp_path / "budget.json"
    bad.write_text('{"phases": {}}')
    assert module.main([str(run_dir), "--budget", str(bad), "--gpu", "NVIDIA GB300"]) == 2
    assert "is not a step-time budget" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("gpus", "message"),
    [
        ({"GB300": {}}, "GB300 has no 'phases' object"),
        ({"GB300": {"phases": {"env.step": "fast"}}}, "env.step limit 'fast' is not a number above zero"),
        ({"GB300": {"phases": {"env.step": 0}}}, "env.step limit 0 is not a number above zero"),
        ({}, "'gpus' must be a non-empty object"),
    ],
)
def test_an_invalid_budget_entry_is_refused_with_exit_2(tmp_path, capsys, gpus, message) -> None:
    """A budget the check cannot apply is refused, never a crash or a silent pass."""
    module = _load()
    run_dir = _steady(tmp_path / "run")
    bad = tmp_path / "budget.json"
    bad.write_text(json.dumps({"gpus": gpus}))
    assert module.main([str(run_dir), "--budget", str(bad), "--gpu", "NVIDIA GB300"]) == 2
    assert message in capsys.readouterr().err


def test_a_host_with_several_gpu_models_needs_gpu(tmp_path, monkeypatch, capsys) -> None:
    """The capture may have used either card: without --gpu the budget is not guessed from the first one."""
    module = _load()
    monkeypatch.setattr(module, "_gpu_names", lambda: ["NVIDIA A40", "NVIDIA GB300"])
    run_dir = _steady(tmp_path / "run")
    budget = _budget(tmp_path / "budget.json", {"env.step": 120.0})
    assert module.main([str(run_dir), "--budget", str(budget)]) == 2
    assert "several GPU models (NVIDIA A40, NVIDIA GB300): pass --gpu" in capsys.readouterr().err
    assert module.main([str(run_dir), "--budget", str(budget), "--gpu", "NVIDIA GB300"]) == 0


def test_a_host_with_one_gpu_model_is_judged_without_gpu(tmp_path, monkeypatch, capsys) -> None:
    module = _load()
    monkeypatch.setattr(module, "_gpu_names", lambda: ["NVIDIA GB300", "NVIDIA GB300"])
    run_dir = _steady(tmp_path / "run")
    budget = _budget(tmp_path / "budget.json", {"env.step": 80.0})
    assert module.main([str(run_dir), "--budget", str(budget)]) == 4
    assert "budget (" in capsys.readouterr().out
