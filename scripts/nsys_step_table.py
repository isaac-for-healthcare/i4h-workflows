#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Print a profiled run's per-step phase table from its Nsight Systems stats (NVBug 7184853).

Reads ``<run-dir>/nsys/stats_nvtx_pushpop_sum.csv`` and, when present, ``stats_nvtx_gpu_proj_sum.csv``,
the exports in ``skills/i4h-workflow-profile/references/nsys-analysis.md``; with only
``<run-dir>/profile.nsys-rep`` it runs that ``nsys stats`` export first. Every phase's total is divided
by the ``:env.step`` instance count, the number of captured steps, so ``record`` (several instances per
step) is reported per step, not per instance. Writes ``nsys/step_table.json`` and exits 3 when fewer than
``--min-steps`` steps were captured.

    python3 scripts/nsys_step_table.py <run-dir> [--compare <other-run-dir>]

With ``--compare`` the first run directory is the baseline and the second the change.

With ``--budget scripts/navigation_step_budget.json`` each phase of the (last) capture is checked against the
step-time budget of this GPU (NVBug 7203811): a phase over its budget exits 4 and names the phase. The GPU is
the host's GPU model from ``nvidia-smi`` unless ``--gpu`` names one (a host with several GPU models needs ``--gpu``);
a GPU the budget has no entry for is reported and not judged, and a malformed budget exits 2.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

STEP = "env.step"
TICK = "tick"
RECORD = "record"
PUSHPOP = "stats_nvtx_pushpop_sum.csv"
GPU_PROJ = "stats_nvtx_gpu_proj_sum.csv"
#: The gpu_proj columns read, from the nsys 2024.x docs; checked against an nsys 2025.6.3 report.
GPU_PROJ_COLUMNS = ("Range", "Total Proj Time (ns)", "Total Range Time (ns)")
#: The nsys stats reports nsys-analysis.md exports.
REPORTS = (
    "nvtx_pushpop_sum,nvtx_gpu_proj_sum,cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum"
)


class StepTableError(RuntimeError):
    """The run directory has no usable capture."""


def _number(value: str | None) -> float | None:
    try:
        return float((value or "").replace(",", ""))
    except ValueError:
        return None


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _name(raw: str) -> str:
    """``:env.step`` (a range in the default domain, as nsys stats prints it) is ``env.step``."""
    return raw.strip().lstrip(":")


def export_stats(run_dir: Path) -> None:
    """Run the nsys stats export of nsys-analysis.md when the run directory has a report but no CSVs."""
    report = run_dir / "profile.nsys-rep"
    if not report.is_file():
        raise StepTableError(f"no {PUSHPOP} under {run_dir}/nsys and no profile.nsys-rep to export it from")
    if shutil.which("nsys") is None:
        raise StepTableError(f"{report} has no nsys/{PUSHPOP} and nsys is not on PATH to export it")
    (run_dir / "nsys").mkdir(exist_ok=True)
    command = ["nsys", "stats", "--force-export=true", "--format", "csv", "--output", "nsys/stats"]
    command += ["--report", REPORTS, "profile.nsys-rep"]
    print("exporting: " + " ".join(command), file=sys.stderr)
    done = subprocess.run(command, cwd=run_dir, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        tail = (done.stderr.strip() or done.stdout.strip()).splitlines()[-5:]
        raise StepTableError(f"nsys stats failed with exit {done.returncode}: " + " | ".join(tail))


def step_table(run_dir: Path) -> dict:
    """The capture's per-step phase costs, from its stats CSVs."""
    run_dir = run_dir.resolve()
    pushpop = run_dir / "nsys" / PUSHPOP
    if not pushpop.is_file():
        export_stats(run_dir)
    if not pushpop.is_file():
        raise StepTableError(f"nsys stats wrote no {pushpop}")
    ranges: dict[str, dict] = {}
    pushpop_rows = _rows(pushpop)
    # nsys stats prints default-domain ranges as ":name" and other domains' (CUDA libraries') as "Domain:name";
    # keep the default domain, where the i4h ranges are, whenever the report marks it.
    default_domain = any(row.get("Range", "").strip().startswith(":") for row in pushpop_rows)
    for row in pushpop_rows:
        if default_domain and not row.get("Range", "").strip().startswith(":"):
            continue
        name = _name(row.get("Range", ""))
        total, instances = _number(row.get("Total Time (ns)")), _number(row.get("Instances"))
        if not name or total is None or instances is None:
            continue
        entry = ranges.setdefault(name, {"total_ns": 0.0, "instances": 0, "stddev_ns": 0.0})
        entry["total_ns"] += total
        entry["instances"] += int(instances)
        entry["stddev_ns"] = max(entry["stddev_ns"], _number(row.get("StdDev (ns)")) or 0.0)
    steps = ranges.get(STEP, {}).get("instances", 0)
    if steps <= 0:
        raise StepTableError(
            f"{pushpop} has no :{STEP} range, so the captured step count is unknown; check that the run used "
            "--nsys-range and that its output shows '[i4h] nsys capture range opened'"
        )
    gpu_proj = run_dir / "nsys" / GPU_PROJ
    warnings = []
    if gpu_proj.is_file():
        rows, matched = _rows(gpu_proj), 0
        range_column, proj_column, range_time_column = GPU_PROJ_COLUMNS
        for row in rows:
            entry = ranges.get(_name(row.get(range_column, "")))
            projected, range_time = _number(row.get(proj_column)), _number(row.get(range_time_column))
            if entry is not None and projected is not None:
                matched += 1
                entry["gpu_proj_ns"] = entry.get("gpu_proj_ns", 0.0) + projected
                entry["gpu_range_ns"] = entry.get("gpu_range_ns", 0.0) + (range_time or 0.0)
        if not matched:
            found = ", ".join(repr(column) for column in rows[0]) if rows else "no rows"
            warnings.append(
                f"{gpu_proj.name} has no row with a known range and a GPU-projected time, so the GPU-proj column "
                f"is empty: expected columns {', '.join(repr(column) for column in GPU_PROJ_COLUMNS)}; found {found}"
            )

    def per_step(name: str, total_ns: float, entry: dict | None = None) -> dict:
        phase = {"phase": name, "ms_per_step": total_ns / steps / 1e6}
        if entry is not None:
            phase["instances"] = entry["instances"]
            phase["stddev_ms"] = entry["stddev_ns"] / 1e6
            if "gpu_proj_ns" in entry:
                phase["gpu_proj_ms_per_step"] = entry["gpu_proj_ns"] / steps / 1e6
                if entry.get("gpu_range_ns"):
                    phase["gpu_proj_to_range"] = entry["gpu_proj_ns"] / entry["gpu_range_ns"]
        return phase

    step, record, tick = ranges[STEP], ranges.get(RECORD), ranges.get(TICK)
    phases = []
    if tick is not None:
        phases.append(per_step(TICK, tick["total_ns"], tick))
    phases.append(per_step(STEP, step["total_ns"], step))
    if record is not None:
        phases.append(per_step(RECORD, record["total_ns"], record))
        phases.append({**per_step(f"{STEP} without {RECORD}", step["total_ns"] - record["total_ns"]), "derived": True})
    # tick and env.step are the step's two top-level ranges; record nests inside env.step.
    step_ms = sum(phase["ms_per_step"] for phase in phases if phase["phase"] in (TICK, STEP))
    # Every other range, such as :fluoroscopy.drr nested in :env.step, can be the optimization target too.
    others = [per_step(name, entry["total_ns"], entry) for name, entry in sorted(ranges.items())]
    others = [phase for phase in others if phase["phase"] not in (TICK, STEP, RECORD)]
    for phase in phases + others:
        phase["share_of_step"] = phase["ms_per_step"] / step_ms if step_ms else 0.0
    metadata = {}
    with contextlib.suppress(OSError, ValueError):
        metadata = json.loads((run_dir / "profile.json").read_text(encoding="utf-8"))
    report = run_dir / "profile.nsys-rep"
    return {
        "run_dir": str(run_dir),
        "report": str(report) if report.is_file() else None,
        "workflow": metadata.get("workflow"),
        "mode": metadata.get("mode"),
        "warmup_steps": metadata.get("warmup_steps"),
        "captured_steps": steps,
        "step_ms": step_ms,
        "phases": phases,
        "other_ranges": others,
        "warnings": warnings,
    }


def _ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _known(value: object) -> object:
    return "unknown" if value is None else value


def _width(table: dict) -> int:
    names = [phase["phase"] for phase in table["phases"] + table["other_ranges"]]
    return max([24, *(len(name) for name in names)])


def format_table(table: dict) -> str:
    known = _known
    width = _width(table)
    lines = [
        f"run_dir: {table['run_dir']}",
        f"report: {known(table['report'])}",
        f"workflow: {known(table['workflow'])}  mode: {known(table['mode'])}  warmup: {known(table['warmup_steps'])}",
        f"captured steps (:{STEP} instances): {table['captured_steps']}",
        "",
        f"{'phase':<{width}} {'ms/step':>9} {'share':>7} {'GPU-proj ms/step':>17} {'proj/range':>11}",
    ]
    lines += [_phase_line(phase, width) for phase in table["phases"]]
    lines.append(f"{'step (tick + env.step)':<{width}} {_ms(table['step_ms']):>9}")
    if table["other_ranges"]:
        lines += ["", "other ranges (may nest in the phases above; share is of the whole step):"]
        lines += [_phase_line(phase, width) for phase in table["other_ranges"]]
    lines += [f"warning: {warning}" for warning in table.get("warnings", [])]
    return "\n".join(lines)


def _phase_line(phase: dict, width: int = 24) -> str:
    ratio = phase.get("gpu_proj_to_range")
    return (
        f"{phase['phase']:<{width}} {_ms(phase['ms_per_step']):>9} {phase['share_of_step']:>7.1%} "
        f"{_ms(phase.get('gpu_proj_ms_per_step')):>17} {'-' if ratio is None else f'{ratio:.2f}':>11}"
    )


def compare(before: dict, after: dict) -> list[dict]:
    """Per-phase change from the baseline capture to the changed one, other ranges included by name."""
    after_phases = {phase["phase"]: phase for phase in after["phases"] + after["other_ranges"]}
    rows = []
    for phase in before["phases"] + before["other_ranges"]:
        other = after_phases.get(phase["phase"])
        if other is None:
            continue
        diff = other["ms_per_step"] - phase["ms_per_step"]
        row = {
            "phase": phase["phase"],
            "before_ms": phase["ms_per_step"],
            "after_ms": other["ms_per_step"],
            "diff_ms": diff,
            "change": diff / phase["ms_per_step"] if phase["ms_per_step"] else None,
        }
        if phase.get("derived"):
            row["derived"] = True
        # One instance per step: a step's StdDev is that phase's run-to-run spread (nsys-analysis.md).
        if phase.get("instances") == before["captured_steps"] and other.get("instances") == after["captured_steps"]:
            row["spread_ms"] = max(phase["stddev_ms"], other["stddev_ms"])
            row["beyond_spread"] = abs(diff) > row["spread_ms"]
        rows.append(row)
    return rows


def format_comparison(rows: list[dict]) -> str:
    width = max([24, *(len(row["phase"]) for row in rows)])
    lines = [f"{'phase':<{width}} {'before':>9} {'after':>9} {'diff ms':>9} {'change':>8}  spread"]
    for row in rows:
        change = "-" if row["change"] is None else f"{row['change']:+.1%}"
        if "spread_ms" in row:
            spread = f"{row['spread_ms']:.3f} ms, {'beyond' if row['beyond_spread'] else 'within (noise)'}"
        elif row.get("derived"):
            spread = f"derived: see {STEP} and {RECORD}"
        else:
            spread = "several instances per step: take one more capture of each"
        lines.append(
            f"{row['phase']:<{width}} {_ms(row['before_ms']):>9} {_ms(row['after_ms']):>9} "
            f"{row['diff_ms']:>+9.3f} {change:>8}  {spread}"
        )
    return "\n".join(lines)


def _write(table: dict, extra: dict | None = None) -> Path:
    path = Path(table["run_dir"]) / "nsys" / "step_table.json"
    path.write_text(json.dumps({**table, **(extra or {})}, indent=2) + "\n", encoding="utf-8")
    return path


def _gpu_names() -> list[str]:
    """Every GPU name nvidia-smi lists, in order; empty when nvidia-smi is unavailable or fails."""
    if shutil.which("nvidia-smi") is None:
        return []
    done = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        return []
    return [line.strip() for line in done.stdout.splitlines() if line.strip()]


def host_gpu() -> str:
    """The GPU a budget is chosen for when ``--gpu`` is not given: the host's only GPU model.

    A host with several GPU models cannot tell which one a capture used (``--device cuda:N`` or a visibility mask picks
    it), so it is refused rather than judged against the wrong budget; pass ``--gpu`` there.
    """
    models = sorted(set(_gpu_names()))
    if len(models) > 1:
        raise StepTableError(
            "this host has several GPU models (" + ", ".join(models) + "): pass --gpu with the one the capture used"
        )
    return models[0] if models else ""


def load_budget(budget_path: Path) -> dict[str, dict[str, float]]:
    """``{"gpus": {"<name part>": {"phases": {"<phase>": <max ms per step>, ...}}}}`` as {name part: {phase: limit}}.

    Every entry needs a ``phases`` object of finite limits above zero; anything else is refused.
    """
    try:
        gpus = json.loads(budget_path.read_text(encoding="utf-8"))["gpus"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise StepTableError(f"{budget_path} is not a step-time budget: {error!r}") from None
    if not isinstance(gpus, dict) or not gpus:
        raise StepTableError(f"{budget_path} is not a step-time budget: 'gpus' must be a non-empty object")
    budget: dict[str, dict[str, float]] = {}
    for name, entry in gpus.items():
        phases = entry.get("phases") if isinstance(entry, dict) else None
        if not isinstance(phases, dict) or not phases:
            raise StepTableError(f"{budget_path} is not a step-time budget: {name} has no 'phases' object")
        budget[name] = {}
        for phase, limit in phases.items():
            if isinstance(limit, bool) or not isinstance(limit, int | float) or not math.isfinite(limit) or limit <= 0:
                raise StepTableError(
                    f"{budget_path} is not a step-time budget: "
                    f"{name} {phase} limit {limit!r} is not a number above zero"
                )
            budget[name][phase] = float(limit)
    return budget


def check_budget(table: dict, budget_path: Path, gpu: str) -> tuple[str | None, list[dict]]:
    """The budget entry this GPU matches and the phases of ``table`` over their budget.

    An entry matches complete model tokens in ``gpu`` (case-insensitive), so A40 does not match RTX A4000.
    A budgeted phase the capture has no range for is a violation too: it cannot be shown to be within its budget.
    """
    budget = load_budget(budget_path)
    key = (
        next((name for name in budget if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", gpu, re.I)), None)
        if gpu
        else None
    )
    if key is None:
        return None, []
    measured = {phase["phase"]: phase["ms_per_step"] for phase in table["phases"] + table["other_ranges"]}
    over = []
    for phase, limit in budget[key].items():
        ms = measured.get(phase)
        if ms is None or ms > limit:
            over.append({"phase": phase, "ms_per_step": ms, "budget_ms": limit})
    return key, over


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="the profiled run directory (profile.nsys-rep, nsys/)")
    parser.add_argument("--compare", type=Path, metavar="RUN_DIR", help="a second capture of the changed code")
    parser.add_argument("--min-steps", type=int, default=20, help="fewest captured steps to trust (default 20)")
    parser.add_argument(
        "--budget",
        type=Path,
        metavar="JSON",
        help="step-time budget to check, e.g. " "scripts/navigation_step_budget.json; a phase over its budget exits 4",
    )
    parser.add_argument("--gpu", default=None, help="GPU name to pick the budget entry (default: nvidia-smi's)")
    args = parser.parse_args(argv)
    try:
        tables = [step_table(args.run_dir)]
        if args.compare is not None:
            tables.append(step_table(args.compare))
    except StepTableError as error:
        print(f"nsys_step_table: {error}", file=sys.stderr)
        return 2
    for index, table in enumerate(tables):
        if index:
            print()
        print(format_table(table))
    if len(tables) == 2:
        rows = compare(*tables)
        print("\nbefore -> after, per step:")
        print(format_comparison(rows))
        _write(tables[1], {"compared_with": tables[0]["run_dir"], "comparison": rows})
        _write(tables[0])
    else:
        _write(tables[0])
    short = [table for table in tables if table["captured_steps"] < args.min_steps]
    for table in short:
        print(
            f"insufficient capture: {table['captured_steps']} captured steps in {table['run_dir']}, fewer than "
            f"{args.min_steps}; recapture in a fresh run directory with more --episodes or a lower --nsys-warmup"
        )
    if short:
        return 3
    if args.budget is not None:
        try:
            gpu = args.gpu if args.gpu is not None else host_gpu()
            key, over = check_budget(tables[-1], args.budget, gpu)
        except StepTableError as error:
            print(f"nsys_step_table: {error}", file=sys.stderr)
            return 2
        if key is None:
            print(f"\nbudget: {args.budget} has no entry for GPU {gpu or 'unknown'}; not judged")
            return 0
        print(f"\nbudget ({args.budget}, {key}):")
        for row in over:
            measured = "no such range" if row["ms_per_step"] is None else f"{row['ms_per_step']:.3f} ms"
            print(f"  over budget: {row['phase']} {measured} > {row['budget_ms']:.3f} ms per step")
        if over:
            return 4
        print("  every budgeted phase is within its budget")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
