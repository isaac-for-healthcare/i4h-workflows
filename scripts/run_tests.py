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
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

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
        if self.project.startswith("tasks/gr00t_"):
            # As setup.sh installs them: a plain run lets newer uv versions rewrite the tracked uv.lock (NVBug 7083316).
            argv.append("--frozen")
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
        # The GR00T-H checkpoint patch to the pinned Isaac-GR00T N1.7 (NVBug 7203814), tested
        # in the venv that imports the patched checkout. CPU only.
        TestCommand(
            "GR00T N1.7 GR00T-H base",
            "tasks/gr00t_n17",
            ("tasks/gr00t_n17/tests/test_gr00t_h_base.py",),
            project_has_dev_extra=False,
            requires_checkout="third_party/Isaac-GR00T-1.7",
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
    # run.sh serves the checkpoint and starts the rollout once the server listens. The
    # checkpoint completes about three quarters of its episodes in this scene, and no seed
    # repeats a rollout: the action head samples fresh noise and the cameras render
    # differently each run. One scored episode would therefore fail the suite at random.
    # A working stack completes at least one of six (all six fail with probability
    # 0.25**6, under 0.1%); a broken one completes none.
    WorkflowSmoke("assemble_trocar", "policy", episodes=6, min_successes=1),
    WorkflowSmoke("ultrasound_liver_scan", "rule-based"),
    WorkflowSmoke("scissor_pick_and_place", "rule-based"),
    WorkflowSmoke("endoluminal_navigation", "demo", scored=False),
    WorkflowSmoke("endoluminal_navigation_arm", "demo", scored=False),
    WorkflowSmoke("endoluminal_aorta_fluoroscopy", "demo", scored=False),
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


_STOP_GRACE = 10.0  # seconds between the Ctrl+C-like SIGINT and SIGKILL when a command times out
# Each suite command adds a fresh tag to this colon-separated list in its environment, which every
# process it starts inherits, so a timeout also finds the processes reparented out of its tree. A list,
# so the tag of a run_tests.py that runs inside another one's command does not hide the outer tag.
_TAG_VARIABLE = "I4H_RUN_TESTS_TAGS"


def _stat(pid: int | str) -> list[str] | None:
    """``/proc/<pid>/stat`` after the command name: state, ppid, pgrp, ... (same parsing as run_workflow.py)."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None


def _alive(pid: int, start: str) -> bool:
    """Still running (not a zombie) and still the same process (stat field 22, starttime, unchanged)."""
    stat = _stat(pid)
    return stat is not None and stat[0] != "Z" and stat[19] == start


def _tagged(entry: Path, tag: str) -> bool:
    """Whether ``/proc/<pid>``'s environment lists ``tag``; False for another user's process or one that exited."""
    prefix = f"{_TAG_VARIABLE}=".encode()
    try:
        environ = (entry / "environ").read_bytes().split(b"\0")
    except OSError:
        return False
    return any(item.startswith(prefix) and tag.encode() in item[len(prefix) :].split(b":") for item in environ)


def _descendants(roots: Iterable[int], tag: str | None = None) -> dict[int, str]:
    """Live descendants of ``roots`` as {pid: starttime}, from one /proc scan; {} where there is no /proc.

    With ``tag``, also every live process whose ``I4H_RUN_TESTS_TAGS`` lists it, and its descendants: a
    process whose parent has exited is reparented out of the tree but keeps the tag it inherited.
    ``roots`` themselves are never included.
    """
    children: dict[int, list[tuple[int, str]]] = {}
    found: dict[int, str] = {}
    for entry in Path("/proc").glob("[0-9]*"):
        stat = _stat(entry.name)
        if stat is not None and stat[0] != "Z":
            children.setdefault(int(stat[1]), []).append((int(entry.name), stat[19]))
            if tag and _tagged(entry, tag):
                found[int(entry.name)] = stat[19]
    roots = set(roots)
    todo = [*roots, *found]
    while todo:
        for pid, start in children.get(todo.pop(), ()):
            if pid not in found:
                found[pid] = start
                todo.append(pid)
    return {pid: start for pid, start in found.items() if pid not in roots}


def _signal(members: dict[int, str], sig: int) -> None:
    for pid, start in members.items():
        if _alive(pid, start):  # never signal a reused pid
            with suppress(ProcessLookupError):
                os.kill(pid, sig)


def _stop_tree(process: subprocess.Popen, tag: str) -> None:
    """Stop a timed-out command and everything it started, as Ctrl+C would, then force what is left.

    The children stay in this script's process group, so Ctrl+C keeps reaching pytest directly. On a
    timeout the tree is read from /proc, and read again throughout the grace period: uv's children are
    reparented once it exits, and so is anything a test starts and then leaves behind by exiting, so
    each scan also takes every process that carries the command's ``tag`` in its environment.
    """
    members = _descendants([process.pid], tag)

    def rescan() -> None:  # uv while it is unreaped, and the members still running as recorded
        roots = [pid for pid, start in members.items() if _alive(pid, start)]
        members.update(_descendants([*roots, *([process.pid] if process.returncode is None else [])], tag))

    try:
        _signal(members, signal.SIGINT)
        deadline = time.monotonic() + (_STOP_GRACE if members else 0)
        while time.monotonic() < deadline:
            rescan()  # what the members start while they stop
            if process.poll() is not None and not any(_alive(pid, start) for pid, start in members.items()):
                break
            time.sleep(0.1)
    finally:
        rescan()
        _signal(members, signal.SIGKILL)  # only those still running as recorded
        process.kill()  # no-op once uv has been reaped
        process.wait()


def _run_command(argv: list[str], *, timeout: int) -> subprocess.CompletedProcess[str] | None:
    print("    " + " ".join(argv), flush=True)
    env, tag = _suite_env(), uuid.uuid4().hex
    env[_TAG_VARIABLE] = ":".join(filter(None, (env.get(_TAG_VARIABLE), tag)))
    with subprocess.Popen(argv, cwd=ROOT, env=env) as process:
        try:
            process.communicate(timeout=timeout)  # keeps run()'s short SIGINT grace on Ctrl+C
        except subprocess.TimeoutExpired:
            _stop_tree(process, tag)
            print(f"!! timed out after {timeout}s", file=sys.stderr)
            return None
        except BaseException:
            process.kill()  # as subprocess.run does; Popen.__exit__ waits
            raise
    return subprocess.CompletedProcess(argv, process.returncode)


def _failed_tests(report: Path, paths: tuple[str, ...] = ()) -> list[str]:
    """Each failed test of a pytest report on ``paths``, as pytest takes it from here, with its reason's first line."""
    # A project with a pytest root of its own, such as tools/mimic, names its tests from there.
    roots = dict.fromkeys([Path(), *(parent for path in paths for parent in Path(path).parents)])
    try:
        cases = ElementTree.parse(report).getroot().iter("testcase")
    except (OSError, ElementTree.ParseError):
        return []  # pytest stopped before it wrote one
    failed = []
    for case in cases:
        problem = next((child for child in case if child.tag in ("failure", "error")), None)
        if problem is not None:
            reason = (problem.get("message") or problem.text or "").strip().splitlines()
            # "tests.test_a.TestB" is tests/test_a.py::TestB, as pytest takes it
            parts = case.get("classname", "").split(".")
            found = [
                ((root / Path(*parts[:n])).with_suffix(".py"), parts[n:])
                for root in roots
                for n in range(len(parts), 0, -1)
                if (ROOT / root / Path(*parts[:n])).with_suffix(".py").is_file()
            ]
            path, classes = found[0] if found else ("/".join(parts), [])
            where = "::".join([str(path), *classes, str(case.get("name"))])
            failed.append(f"{where}: {reason[0][:300]}" if reason else where)
    return failed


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
    failed_tests: list[str] = []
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
            with tempfile.TemporaryDirectory() as folder:
                report = Path(folder) / "junit.xml"
                argv = [*command.argv(coverage=args.coverage), f"--junitxml={report}"]
                result = _run_command(argv, timeout=args.timeout)
                if result is None or result.returncode:
                    failures.append(command.name)
                    failed_tests += _failed_tests(report, command.paths)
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
        # WF-AI-004 (NVBug 7184853): the suites after the failed one pushed its reason out of a reader's "tail -30".
        for line in failed_tests[:20]:
            print(f"failed test: {line}", file=sys.stderr)
        if len(failed_tests) > 20:
            print(f"and {len(failed_tests) - 20} more failed tests", file=sys.stderr)
        print("\nfailed: " + ", ".join(failures), file=sys.stderr)
        return 1
    print("\nall selected test suites passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
