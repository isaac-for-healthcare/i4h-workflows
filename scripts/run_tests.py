#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run repository test suites or GPU environment smokes."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class TestCommand:
    name: str
    project: str
    paths: tuple[str, ...]
    project_has_dev_extra: bool = True
    # Projects that depend on an internal component checkout cannot even resolve their
    # environment before `./setup.sh` has cloned it, so they are skipped rather than run
    # and reported as a failure.
    requires_checkout: str | None = None
    pytest_args: tuple[str, ...] = ()

    def missing_checkout(self) -> Path | None:
        if self.requires_checkout is None:
            return None
        path = ROOT / self.requires_checkout
        return None if path.is_dir() else path

    def argv(self, *, coverage: bool = False) -> list[str]:
        argv = [
            "uv",
            "run",
            "--project",
            self.project,
        ]
        argv.extend(("--extra", "dev") if self.project_has_dev_extra else ("--with", "pytest>=8.0"))
        if coverage:
            return [
                *argv,
                "--with",
                f"coverage=={COVERAGE_VERSION}",
                "coverage",
                "run",
                "--parallel-mode",
                f"--rcfile={COVERAGE_CONFIG}",
                "-m",
                "pytest",
                "-ra",
                *self.pytest_args,
                *self.paths,
            ]
        return [*argv, "pytest", "-ra", *self.pytest_args, *self.paths]


SUITES = {
    "light": (
        TestCommand(
            "contracts and manifests",
            "common",
            (
                "tests",
                "common/tests",
                "tasks/gr00t_n15/tests",
                "tasks/gr00t_n16/tests",
                "tasks/gr00t_n17/tests/test_serve.py",
                # The openpi-free half of the PI0 trainer tests (W&B options and
                # the GPU pinning); the rest need the openpi checkout and run in
                # that project's environment.
                "tasks/openpi_pi0/tests/test_openpi_pi0_train_options.py",
                "tasks/openpi_pi0/tests/test_train_gpu_pin.py",
                "rl/tests/test_rsl_rl_arm_runtime.py",
            ),
        ),
    ),
    "tools": (
        TestCommand("trajectory mimic", "tools/mimic", ("tools/mimic/tests",)),
        TestCommand("Cosmos adapter", "tools/cosmos", ("tools/cosmos/tests",)),
        TestCommand("VLM annotator", "tools/annotator", ("tools/annotator/tests",)),
        TestCommand("dataset conversion", "tools/dataset", ("tools/dataset/tests",)),
    ),
    "rl": (
        TestCommand(
            "RL CPU regressions",
            "rl",
            ("rl/tests",),
            requires_checkout="third_party/RLinf-a4b6abe",
            pytest_args=("-p", "i4h_rl.pytest_ci"),
        ),
    ),
    "arena": (
        TestCommand(
            "IsaacLab Arena",
            "arena",
            ("arena/tests",),
            project_has_dev_extra=False,
            requires_checkout="third_party/IsaacLab-Arena-67f5b19",
        ),
    ),
}

COVERAGE_VERSION = "7.4.4"
COVERAGE_CONFIG = ROOT / ".coveragerc"
COVERAGE_XML = ROOT / "coverage.xml"
GPU_RECORDING = "verify.hdf5"


@dataclass(frozen=True)
class WorkflowSmoke:
    """Recorded, headless episodes of a workflow mode, run through run.sh in one session."""

    workflow: str
    mode: str
    scored: bool = True
    args: tuple[str, ...] = ()
    episodes: int = 1
    #: How many scored episodes must succeed; None requires every one.
    min_successes: int | None = None


GPU_SMOKES = (
    WorkflowSmoke("surgical_reach_psm", "rule-based"),
    WorkflowSmoke("surgical_lift_needle", "rule-based"),
    # run.sh serves the checkpoint and starts the rollout once the server listens. The
    # checkpoint completes about half of its episodes in this scene, on CI and on a
    # workstation alike, and no seed repeats a rollout: the action head samples fresh
    # noise and the cameras render differently each run. One scored episode therefore
    # failed the suite at random. A working stack completes at least one of six (all six
    # fail with probability 0.5**6, under 2%); a broken one completes none.
    WorkflowSmoke("assemble_trocar", "policy", episodes=6, min_successes=1),
    WorkflowSmoke("ultrasound_liver_scan", "rule-based"),
    WorkflowSmoke("scissor_pick_and_place", "rule-based"),
    WorkflowSmoke("endoluminal_navigation", "demo", scored=False),
    WorkflowSmoke("endoluminal_navigation", "demo", scored=False, args=("--catheter-backend", "legacy")),
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("ci", "all", "gpu", "dependency-pins", *SUITES),
        default="ci",
        help="test group to run (default: ci = light, tools and rl; gpu runs recorded simulator smokes and "
        "dependency-pin checks)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=1200,
        help="seconds allowed for each pytest command, coverage step and GPU smoke "
        "(default: 1200; the dependency-pin check gets 2 x TIMEOUT + 30)",
    )
    parser.add_argument(
        "--coverage",
        action="store_true",
        help="collect CPU-suite coverage and write coverage.xml (not valid with --suite gpu or dependency-pins)",
    )
    parser.add_argument("--verify-recording", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--episode-results", type=Path, nargs="+", help=argparse.SUPPRESS)
    parser.add_argument("--unscored", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--min-successes", type=int, help=argparse.SUPPRESS)
    return parser


def _suite_env() -> dict[str, str]:
    """The environment every suite command runs in.

    On aarch64 Kit refuses to start unless the system OpenMP library is preloaded, which ``run.sh`` and
    ``train.sh`` arrange. The arena suite imports Kit while pytest collects, so it needs the same setup,
    or collection stops with ``SystemExit`` before any test runs.
    """
    env = {**os.environ, "OMNI_KIT_ACCEPT_EULA": "Y", "PRIVACY_CONSENT": "Y"}
    if platform.machine() == "aarch64":
        runtime_file = Path(__file__).resolve().parents[1] / "rl" / "i4h_rl" / "runtime.py"
        spec = importlib.util.spec_from_file_location("i4h_rl_runtime", runtime_file)
        runtime = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runtime)
        runtime.apply_arm_openmp_env(env)
    return env


def _run_command(argv: list[str], *, timeout: int, capture: bool = False) -> subprocess.CompletedProcess[str] | None:
    print("    " + " ".join(argv), flush=True)
    try:
        result = subprocess.run(
            argv,
            cwd=ROOT,
            timeout=timeout,
            check=False,
            text=True,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.STDOUT if capture else None,
            env=_suite_env(),
        )
    except subprocess.TimeoutExpired as exc:
        if exc.stdout:
            print(exc.stdout.decode() if isinstance(exc.stdout, bytes) else exc.stdout, end="")
        print(f"!! timed out after {timeout}s", file=sys.stderr)
        return None
    if capture and result.stdout:
        print(result.stdout, end="")
    return result


def _clear_coverage_artifacts() -> None:
    for path in (COVERAGE_XML, *ROOT.glob(".coverage"), *ROOT.glob(".coverage.*")):
        path.unlink(missing_ok=True)


def _coverage_argv(*args: str) -> list[str]:
    return [
        "uv",
        "run",
        "--project",
        "common",
        "--with",
        f"coverage=={COVERAGE_VERSION}",
        "coverage",
        *args,
    ]


def _finish_coverage(timeout: int) -> bool:
    print("\n==> [coverage] combine CPU suite data", flush=True)
    for args in (("combine",), ("report", "--show-missing"), ("xml", "-o", str(COVERAGE_XML))):
        result = _run_command(_coverage_argv(*args), timeout=timeout)
        if result is None or result.returncode:
            print(f"!! coverage {' '.join(args)} failed", file=sys.stderr)
            return False
    return True


def _run_workflow_smoke(smoke: WorkflowSmoke, timeout: int) -> bool:
    print(f"\n==> [gpu] {smoke.workflow} {smoke.mode}", flush=True)
    parent = ROOT / "runs" / smoke.workflow
    parent.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d_%H%M%S_"), dir=parent))
    argv = [
        str(ROOT / "run.sh"),
        smoke.workflow,
        "--mode",
        smoke.mode,
        "--episodes",
        str(smoke.episodes),
        "--seed",
        "0",
        "--headless",
        "--run-dir",
        str(run_dir),
        "--record",
        str(run_dir / GPU_RECORDING),
        *smoke.args,
    ]
    print("    " + " ".join(argv), flush=True)
    process = subprocess.Popen(argv, cwd=ROOT)
    try:
        returncode = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        # run.sh stops its simulator and policy server on SIGTERM, as on Ctrl+C.
        process.terminate()
        process.wait()
        print(f"!! timed out after {timeout}s", file=sys.stderr)
        return False
    if returncode:
        print("!! run.sh failed", file=sys.stderr)
        return False
    results = sorted(run_dir.glob("outputs/*/episode_results_rank0.jsonl"))
    if not results or not results[-1].read_text().strip():
        print("!! the policy runner reported no completed episode", file=sys.stderr)
        return False
    completed = sum(1 for path in results for line in path.read_text().splitlines() if line.strip())
    if completed != smoke.episodes:
        print(f"!! the policy runner completed {completed} of {smoke.episodes} episodes", file=sys.stderr)
        return False
    recording = run_dir / GPU_RECORDING
    if not recording.is_file():
        print(f"!! rollout recording is missing: {recording}", file=sys.stderr)
        return False
    return _verify_smoke_recording_in_common(
        recording, results, scored=smoke.scored, timeout=timeout, min_successes=smoke.min_successes
    )


def _verify_smoke_recording_in_common(
    recording: Path, results: list[Path], *, scored: bool, timeout: int, min_successes: int | None = None
) -> bool:
    # The outer driver may be system Python; only common declares the HDF5 reader dependencies.
    argv = [
        "uv",
        "run",
        "--locked",
        "--project",
        "common",
        "python",
        str(Path(__file__).resolve()),
        "--verify-recording",
        str(recording),
        "--episode-results",
        *(str(path) for path in results),
    ]
    if not scored:
        argv.append("--unscored")
    if min_successes is not None:
        argv += ["--min-successes", str(min_successes)]
    result = _run_command(argv, timeout=timeout)
    return result is not None and result.returncode == 0


def _verify_smoke_recording(
    recording: Path, results: list[Path], *, scored: bool, min_successes: int | None = None
) -> bool:
    """Check the recording against the episode results; a scored smoke needs ``min_successes`` (default: all)."""
    import h5py
    import numpy as np

    from i4h_common.episode import episodes

    try:
        completed = [json.loads(line) for path in results for line in path.read_text().splitlines() if line.strip()]
        with h5py.File(recording, "r") as handle:
            demos = list(episodes(handle))
            if not demos or len(demos) != len(completed):
                raise ValueError("recorded and completed episode counts differ or are empty")
            for demo, result in zip(demos, completed, strict=True):
                actions = demo.actions
                if actions.ndim != 2 or 0 in actions.shape or not np.isfinite(actions).all():
                    raise ValueError(f"{demo.name}: actions must be nonempty finite two-dimensional data")
                demo.validate()
                if (
                    "success" not in result
                    or "success" not in demo.group.attrs
                    or demo.success != (False if result["success"] is None and not scored else result["success"])
                ):
                    raise ValueError(f"{demo.name}: recording and episode result success disagree")
        if scored:
            succeeded = sum(result.get("success") is True for result in completed)
            required = len(completed) if min_successes is None else min_successes
            if succeeded < required:
                raise ValueError(
                    f"scored smoke did not succeed: {succeeded} of {len(completed)} episodes succeeded, "
                    f"{required} required"
                )
        return True
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"!! invalid smoke recording: {error}", file=sys.stderr)
        return False


def main() -> int:
    args = _parser().parse_args()
    if args.verify_recording is not None:
        if not args.episode_results:
            _parser().error("--verify-recording requires --episode-results")
        return (
            0
            if _verify_smoke_recording(
                args.verify_recording,
                args.episode_results,
                scored=not args.unscored,
                min_successes=args.min_successes,
            )
            else 1
        )
    if shutil.which("uv") is None:
        print("uv is required to run the independently locked test projects", file=sys.stderr)
        return 2
    if args.coverage and args.suite in {"gpu", "dependency-pins"}:
        print("--coverage applies to CPU pytest suites, not GPU environment smokes", file=sys.stderr)
        return 2
    if args.coverage:
        _clear_coverage_artifacts()
    if args.suite == "ci":
        selected = ("light", "tools", "rl")
    elif args.suite == "all":
        selected = tuple(SUITES)
    elif args.suite in {"gpu", "dependency-pins"}:
        selected = ()
    else:
        selected = (args.suite,)
    failures: list[str] = []
    skipped: list[str] = []
    for suite in selected:
        for command in SUITES[suite]:
            print(f"\n==> [{suite}] {command.name}", flush=True)
            missing = command.missing_checkout()
            if missing is not None:
                print(f"    skipped: {missing.relative_to(ROOT)} is missing; run ./setup.sh to clone it")
                if suite == "rl" and os.environ.get("CI"):
                    failures.append(command.name)
                skipped.append(command.name)
                continue
            result = _run_command(command.argv(coverage=args.coverage), timeout=args.timeout)
            if result is None or result.returncode:
                failures.append(command.name)
    if args.coverage and not _finish_coverage(args.timeout):
        failures.append("coverage report")
    if args.suite == "gpu":
        for smoke in GPU_SMOKES:
            if not _run_workflow_smoke(smoke, args.timeout):
                failures.append(f"{smoke.workflow} {smoke.mode}")
    if args.suite in {"gpu", "dependency-pins"}:
        result = _run_command(
            [
                "uv",
                "run",
                "--project",
                "arena",
                "--with",
                "pytest>=8.0",
                "python",
                "scripts/validate_dependency_pins.py",
                "--timeout",
                str(args.timeout),
            ],
            timeout=2 * args.timeout + 30,
        )
        if result is None or result.returncode:
            failures.append("in-Kit CUDA and Vulkan dependency pins")
    if skipped:
        print("\nskipped, no component checkout: " + ", ".join(skipped))
    if failures:
        print("\nfailed: " + ", ".join(failures), file=sys.stderr)
        return 1
    print("\nall selected test suites passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
