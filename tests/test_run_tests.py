# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import configparser
import importlib.util
import os
import signal
import subprocess
import sys
import textwrap
import time
from contextlib import suppress
from pathlib import Path

import h5py
import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_tests.py"
SPEC = importlib.util.spec_from_file_location("i4h_run_tests", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
run_tests = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = run_tests
SPEC.loader.exec_module(run_tests)


def test_parser_accepts_gpu_suite() -> None:
    assert run_tests._parser().parse_args(["--suite", "gpu"]).suite == "gpu"


def test_help_states_defaults_and_refused_suites(monkeypatch) -> None:
    parser = run_tests._parser()
    helps = {action.option_strings[0]: action.help for action in parser._actions if action.option_strings}
    assert "(default: ci = light, tools and rl;" in helps["--suite"]
    assert "(default: 1200;" in helps["--timeout"] and "2 x TIMEOUT + 30" in helps["--timeout"]
    assert "(not valid with --suite gpu or dependency-pins)" in helps["--coverage"]
    monkeypatch.setenv("COLUMNS", "1000")  # no wrapping, so each help prints on one line
    shown = parser.format_help()
    assert all(helps[option] in shown for option in ("--suite", "--timeout", "--coverage"))


def test_gpu_smoke_workflows() -> None:
    assert [(smoke.workflow, smoke.mode) for smoke in run_tests.GPU_SMOKES] == [
        ("assemble_trocar", "policy"),
        ("ultrasound_liver_scan", "rule-based"),
        ("scissor_pick_and_place", "rule-based"),
        ("endoluminal_navigation", "demo"),
        ("endoluminal_navigation_arm", "demo"),
        ("endoluminal_aorta_fluoroscopy", "demo"),
    ]


class _FakeRun:
    """run.sh that writes what the policy runner would, or nothing.

    Every requested episode ends with ``success``, unless ``outcomes`` lists each episode's.
    """

    def __init__(
        self,
        calls: list[list[str]],
        success: str | None = "true",
        hang: bool = False,
        outcomes: tuple[str, ...] | None = None,
    ) -> None:
        self.calls, self.success, self.hang, self.outcomes = calls, success, hang, outcomes

    def __call__(self, argv: list[str], **_kwargs):
        self.calls.append(argv)
        self.argv = argv
        return self

    def wait(self, timeout: float | None = None) -> int:
        if self.hang and timeout is not None:
            raise subprocess.TimeoutExpired(self.argv, timeout)
        if self.success is not None:
            requested = int(self.argv[self.argv.index("--episodes") + 1]) if "--episodes" in self.argv else 1
            outcomes = self.outcomes or (self.success,) * requested
            run_dir = Path(self.argv[self.argv.index("--run-dir") + 1])
            (run_dir / "outputs" / "run").mkdir(parents=True)
            (run_dir / "outputs" / "run" / "episode_results_rank0.jsonl").write_text(
                "".join(f'{{"success": {outcome}}}\n' for outcome in outcomes)
            )
            with h5py.File(self.argv[self.argv.index("--record") + 1], "w") as handle:
                handle.attrs["format_version"] = 1
                for index, outcome in enumerate(outcomes):
                    demo = handle.create_group(f"data/demo_{index}")
                    demo.attrs["success"] = outcome == "true"
                    demo.attrs["num_samples"] = 2
                    demo.create_dataset("actions", data=np.zeros((2, 3)))
        return 0

    def terminate(self) -> None:
        self.calls.append(["terminate"])


def _smoke(workflow: str):
    return next(smoke for smoke in run_tests.GPU_SMOKES if smoke.workflow == workflow)


def _verify_here(recording, results, *, scored, timeout, min_successes=None):
    """``_verify_smoke_recording_in_common`` without the uv subprocess."""
    return run_tests._verify_smoke_recording(recording, results, scored=scored, min_successes=min_successes)


def test_a_workflow_smoke_records_one_headless_episode_through_run_sh(tmp_path, monkeypatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(run_tests, "_verify_smoke_recording_in_common", _verify_here)
    monkeypatch.setattr(run_tests.subprocess, "Popen", _FakeRun(calls))
    monkeypatch.setattr(run_tests.tempfile, "mkdtemp", lambda **kwargs: str(tmp_path))

    assert run_tests._run_workflow_smoke(_smoke("scissor_pick_and_place"), timeout=30)
    command = calls[0]
    assert command[0].endswith("run.sh")
    assert command[1:4] == ["scissor_pick_and_place", "--mode", "rule-based"]
    assert command[command.index("--episodes") + 1] == "1"
    assert command[command.index("--seed") + 1] == "0"
    assert "--headless" in command


def test_only_the_policy_smoke_scores_several_episodes() -> None:
    """A rule-based controller succeeds every time; the GR00T checkpoint about three times in four."""
    trocar = _smoke("assemble_trocar")

    assert (trocar.episodes, trocar.min_successes) == (6, 1)
    assert {(smoke.episodes, smoke.min_successes) for smoke in run_tests.GPU_SMOKES if smoke is not trocar} == {
        (1, None)
    }


@pytest.mark.parametrize(
    ("outcomes", "passes"),
    [
        (("false",) * 5 + ("true",), True),
        (("true",) * 6, True),
        (("false",) * 6, False),
    ],
    ids=["one-of-six", "six-of-six", "none-of-six"],
)
def test_the_policy_smoke_passes_when_any_of_its_six_episodes_succeeds(tmp_path, monkeypatch, outcomes, passes) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(run_tests, "_verify_smoke_recording_in_common", _verify_here)
    monkeypatch.setattr(run_tests.subprocess, "Popen", _FakeRun(calls, outcomes=outcomes))
    monkeypatch.setattr(run_tests.tempfile, "mkdtemp", lambda **kwargs: str(tmp_path))

    assert run_tests._run_workflow_smoke(_smoke("assemble_trocar"), timeout=30) is passes
    (command,) = calls
    assert command[1:4] == ["assemble_trocar", "--mode", "policy"]
    assert command[command.index("--episodes") + 1] == "6"
    # One seeded session: the episodes start from the seed's successive resets.
    assert command[command.index("--seed") + 1] == "0"


def test_a_smoke_fails_when_the_runner_completes_fewer_episodes_than_it_asked_for(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(run_tests, "_verify_smoke_recording_in_common", _verify_here)
    monkeypatch.setattr(run_tests.subprocess, "Popen", _FakeRun([], outcomes=("true",)))
    monkeypatch.setattr(run_tests.tempfile, "mkdtemp", lambda **kwargs: str(tmp_path))

    assert not run_tests._run_workflow_smoke(_smoke("assemble_trocar"), timeout=30)


def test_a_workflow_smoke_requires_an_episode_result(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(run_tests.subprocess, "Popen", _FakeRun([], success=None))
    monkeypatch.setattr(run_tests.tempfile, "mkdtemp", lambda **kwargs: str(tmp_path))

    assert not run_tests._run_workflow_smoke(_smoke("ultrasound_liver_scan"), timeout=30)


def test_a_workflow_smoke_that_hangs_is_stopped_like_ctrl_c(tmp_path, monkeypatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(run_tests.subprocess, "Popen", _FakeRun(calls, hang=True))
    monkeypatch.setattr(run_tests.tempfile, "mkdtemp", lambda **kwargs: str(tmp_path))

    assert not run_tests._run_workflow_smoke(_smoke("scissor_pick_and_place"), timeout=30)
    assert calls[-1] == ["terminate"]


def test_coverage_command_uses_parallel_coverage_data() -> None:
    command = run_tests.SUITES["light"][0].argv(coverage=True)

    assert f"coverage=={run_tests.COVERAGE_VERSION}" in command
    assert command[command.index("coverage") + 1 : command.index("coverage") + 3] == ["run", "--parallel-mode"]
    assert command[command.index("--project") + 1] == "common"
    assert command[-1] == "rl/tests/test_rsl_rl_arm_runtime.py"


def _coverage_sources() -> set[str]:
    config = configparser.ConfigParser()
    config.read(run_tests.COVERAGE_CONFIG, encoding="utf-8")
    return {line.strip() for line in config["run"]["source"].splitlines() if line.strip()}


def test_every_task_and_tool_package_with_suite_tests_is_measured_by_coverage() -> None:
    # NVBug 7208955: tasks/gr00t_n17 tests ran in the light suite, but its package
    # was missing from .coveragerc, so --coverage silently measured none of it.
    packages = set()
    for commands in run_tests.SUITES.values():
        for command in commands:
            for path in command.paths:
                parts = Path(path).parts
                if len(parts) >= 3 and parts[0] in {"tasks", "tools"} and parts[2] == "tests":
                    packages.add(f"{parts[0]}/{parts[1]}/i4h_{parts[0]}/{parts[1]}")
    assert "tasks/gr00t_n17/i4h_tasks/gr00t_n17" in packages
    assert all((run_tests.ROOT / package).is_dir() for package in packages)
    assert packages - _coverage_sources() == set()


def _arena_command() -> run_tests.TestCommand:
    return run_tests.SUITES["arena"][0]


def _record_suite_runs(monkeypatch, root: Path) -> list[str]:
    projects: list[str] = []

    def fake(argv: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
        projects.append(argv[argv.index("--project") + 1])
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(run_tests, "ROOT", root)
    monkeypatch.setattr(run_tests.shutil, "which", lambda _name: "uv")
    monkeypatch.setattr(run_tests, "_run_command", fake)
    monkeypatch.setattr(sys, "argv", ["run_tests.py", "--suite", "arena"])
    return projects


def test_the_end_of_a_failed_run_names_the_failed_tests(tmp_path, monkeypatch, capsys) -> None:
    """WF-AI-004 (NVBug 7184853): "failed: contracts and manifests" was all that a tail of the output showed."""

    def fake(argv: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
        report = Path(argv[-1].removeprefix("--junitxml="))
        report.write_text(
            '<testsuites><testsuite><testcase classname="tests.test_a" name="test_ok"/>'
            '<testcase classname="tests.test_a" name="test_b[x]"><failure message="AssertionError: add x&#10;0"/>'
            "</testcase></testsuite></testsuites>"
        )
        return subprocess.CompletedProcess(argv, 1)

    (tmp_path / run_tests.SUITES["arena"][0].requires_checkout).mkdir(parents=True)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_a.py").touch()
    _record_suite_runs(monkeypatch, tmp_path)
    monkeypatch.setattr(run_tests, "_run_command", fake)
    assert run_tests.main() == 1
    said = capsys.readouterr().err.splitlines()
    assert "failed test: tests/test_a.py::test_b[x]: AssertionError: add x" in said
    assert said[-1] == "failed: IsaacLab Arena"
    assert run_tests._failed_tests(tmp_path / "none.xml") == []


def test_a_failed_test_is_named_as_pytest_takes_it(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(run_tests, "ROOT", tmp_path)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_a.py").write_text(
        "class TestB:\n    def test_c(self):\n        assert 0\n\n\ndef test_d():\n    assert 0\n"
    )
    pytest_run = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    subprocess.run([*pytest_run, "--junitxml=r.xml", "tests"], cwd=tmp_path, capture_output=True)
    named = [line.split(": ")[0] for line in run_tests._failed_tests(tmp_path / "r.xml")]
    assert named == ["tests/test_a.py::TestB::test_c", "tests/test_a.py::test_d"]
    # a project with a pytest root of its own names its tests from there
    (tmp_path / "tools/mimic/tests").mkdir(parents=True)
    (tmp_path / "tools/mimic/tests/test_e.py").touch()
    (tmp_path / "own.xml").write_text(
        '<testsuite><testcase classname="tests.test_e" name="test_f"><failure message="no"/></testcase></testsuite>'
    )
    own = run_tests._failed_tests(tmp_path / "own.xml", ("tools/mimic/tests",))
    assert own == ["tools/mimic/tests/test_e.py::test_f: no"]
    again = subprocess.run([*pytest_run, *named], cwd=tmp_path, capture_output=True, text=True)
    assert "2 failed" in again.stdout, again.stdout


def test_a_suite_is_skipped_without_its_component_checkout(tmp_path, monkeypatch, capsys) -> None:
    projects = _record_suite_runs(monkeypatch, tmp_path)

    assert run_tests.main() == 0
    assert "arena" not in projects
    assert "skipped, no component checkout: IsaacLab Arena" in capsys.readouterr().out


def test_a_suite_runs_once_its_component_checkout_exists(tmp_path, monkeypatch) -> None:
    checkout = _arena_command().requires_checkout
    assert checkout is not None
    (tmp_path / checkout).mkdir(parents=True)
    projects = _record_suite_runs(monkeypatch, tmp_path)

    assert run_tests.main() == 0
    assert "arena" in projects


@pytest.mark.parametrize("suite", ["ci", "rl"])
def test_rl_suite_executes_when_source_exists(tmp_path, monkeypatch, suite):
    (tmp_path / "third_party/RLinf-a4b6abe").mkdir(parents=True)
    projects = _record_suite_runs(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_tests.py", "--suite", suite])
    assert run_tests.main() == 0
    assert "rl" in projects


def test_ci_requires_rl_source(tmp_path, monkeypatch):
    _record_suite_runs(monkeypatch, tmp_path)
    monkeypatch.setenv("CI", "true")
    monkeypatch.setattr(sys, "argv", ["run_tests.py", "--suite", "rl"])
    assert run_tests.main() == 1


@pytest.mark.parametrize("suite", ["gpu", "dependency-pins"])
def test_dependency_pin_smoke_failure_is_not_skipped(monkeypatch, suite):
    calls = []
    monkeypatch.setattr(run_tests.shutil, "which", lambda _: "uv")
    monkeypatch.setattr(sys, "argv", ["run_tests.py", "--suite", suite, "--timeout", "30"])
    monkeypatch.setattr(run_tests, "_run_workflow_smoke", lambda *_: True)

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 1)

    monkeypatch.setattr(run_tests, "_run_command", run)
    assert run_tests.main() == 1
    assert len(calls) == 1
    assert "scripts/validate_dependency_pins.py" in calls[0][0]
    assert calls[0][1]["timeout"] == 90


@pytest.mark.parametrize(
    "defect",
    [
        "corrupt",
        "empty",
        "missing-actions",
        "nonfinite",
        "one-dimensional",
        "zero-channels",
        "scalar",
        "unsuccessful",
        "mismatched",
        "extra-result",
    ],
)
def test_smoke_rejects_invalid_native_recordings(tmp_path, defect):
    recording = tmp_path / "verify.hdf5"
    results = tmp_path / "results.jsonl"
    results.write_text('{"success": true}\n')
    if defect == "corrupt":
        recording.write_bytes(b"not hdf5")
    else:
        with h5py.File(recording, "w") as handle:
            data = handle.create_group("data")
            if defect != "empty":
                demo = data.create_group("demo_0")
                demo.attrs["success"] = defect not in ("unsuccessful", "mismatched")
                if defect != "missing-actions":
                    values = np.zeros((2, 3))
                    if defect == "nonfinite":
                        values[0, 0] = np.nan
                    elif defect == "one-dimensional":
                        values = np.zeros(2)
                    elif defect == "scalar":
                        values = np.zeros(())
                    elif defect == "zero-channels":
                        values = np.zeros((2, 0))
                    demo.create_dataset("actions", data=values)
    if defect == "unsuccessful":
        results.write_text('{"success": false}\n')
    if defect == "extra-result":
        results.write_text('{"success": true}\n' * 2)
    assert not run_tests._verify_smoke_recording(recording, [results], scored=True)


def test_unscored_smoke_accepts_completed_unsuccessful_episode(tmp_path):
    fake = _FakeRun([], success="false")
    fake(["--run-dir", str(tmp_path), "--record", str(tmp_path / "verify.hdf5")]).wait()
    assert run_tests._verify_smoke_recording(
        tmp_path / "verify.hdf5", [tmp_path / "outputs/run/episode_results_rank0.jsonl"], scored=False
    )


@pytest.mark.parametrize(
    ("min_successes", "valid"), [(None, False), (1, True), (2, False)], ids=["every-episode", "one", "two"]
)
def test_a_scored_smoke_needs_every_episode_unless_it_names_fewer(tmp_path, min_successes, valid):
    fake = _FakeRun([], outcomes=("false", "true"))
    fake(["--run-dir", str(tmp_path), "--record", str(tmp_path / "verify.hdf5")]).wait()

    assert (
        run_tests._verify_smoke_recording(
            tmp_path / "verify.hdf5",
            [tmp_path / "outputs/run/episode_results_rank0.jsonl"],
            scored=True,
            min_successes=min_successes,
        )
        is valid
    )


def test_a_successful_episode_still_has_to_match_its_recording(tmp_path):
    """Scoring by count does not excuse a recording whose success disagrees with the runner's."""
    fake = _FakeRun([], outcomes=("false", "true"))
    fake(["--run-dir", str(tmp_path), "--record", str(tmp_path / "verify.hdf5")]).wait()
    with h5py.File(tmp_path / "verify.hdf5", "a") as handle:
        handle["data/demo_0"].attrs["success"] = True

    assert not run_tests._verify_smoke_recording(
        tmp_path / "verify.hdf5", [tmp_path / "outputs/run/episode_results_rank0.jsonl"], scored=True, min_successes=1
    )


@pytest.mark.parametrize("success", ["true", "false"])
def test_gpu_verification_uses_common_when_driver_has_no_h5py(tmp_path, success):
    fake = _FakeRun([], success=success)
    recording = tmp_path / "verify.hdf5"
    fake(["--run-dir", str(tmp_path), "--record", str(recording)]).wait()
    results = tmp_path / "outputs/run/episode_results_rank0.jsonl"
    # -S excludes all site packages, including h5py, from the outer driver.
    code = """
import importlib.util, runpy, sys
from pathlib import Path
assert importlib.util.find_spec('h5py') is None
module = runpy.run_path(sys.argv[1])
ok = module['_verify_smoke_recording_in_common'](
    Path(sys.argv[2]), [Path(sys.argv[3])], scored=True, timeout=30)
raise SystemExit(0 if ok else 1)
"""
    result = subprocess.run(
        [sys.executable, "-S", "-c", code, str(SCRIPT), str(recording), str(results)],
        cwd=run_tests.ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == (0 if success == "true" else 1), result.stdout + result.stderr
    if success == "false":
        assert "scored smoke did not succeed" in result.stderr


@pytest.mark.parametrize(("min_successes", "passes"), [(1, True), (None, False)], ids=["one-required", "all-required"])
def test_the_success_threshold_reaches_the_verification_in_common(tmp_path, min_successes, passes):
    fake = _FakeRun([], outcomes=("false", "true"))
    recording = tmp_path / "verify.hdf5"
    fake(["--run-dir", str(tmp_path), "--record", str(recording)]).wait()
    results = tmp_path / "outputs/run/episode_results_rank0.jsonl"

    assert (
        run_tests._verify_smoke_recording_in_common(
            recording, [results], scored=True, timeout=120, min_successes=min_successes
        )
        is passes
    )


def test_suite_commands_run_with_the_arm_openmp_setup_on_aarch64(monkeypatch) -> None:
    """NVBug 7067736: pytest stopped collecting arena/tests on aarch64 because Kit wants libgomp preloaded."""
    monkeypatch.delenv("GLIBC_TUNABLES", raising=False)
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    monkeypatch.setattr(run_tests.platform, "machine", lambda: "aarch64")

    env = run_tests._suite_env()

    assert "glibc.rtld.optional_static_tls" in env["GLIBC_TUNABLES"]
    assert env["OMNI_KIT_ACCEPT_EULA"] == "Y"


def test_suite_commands_leave_the_preload_alone_on_x86(monkeypatch) -> None:
    monkeypatch.delenv("GLIBC_TUNABLES", raising=False)
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    monkeypatch.setattr(run_tests.platform, "machine", lambda: "x86_64")

    env = run_tests._suite_env()

    assert "GLIBC_TUNABLES" not in env and "LD_PRELOAD" not in env


# NVBug 7173559: a timed-out suite command must not leave the pytest that uv started running. The
# PARENT below stands in for uv and the GRANDCHILD for its pytest.
needs_proc = pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")


def _parent_of(grandchild: str) -> list[str]:
    parent = f"import subprocess, sys; sys.exit(subprocess.call([sys.executable, '-c', {grandchild!r}]))"
    return [sys.executable, "-c", parent]


def _gone(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except OSError:
        return True
    return stat[0] == "Z"


def _wait_for_pid(mark: Path, timeout: float = 30.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        text = mark.read_text().strip() if mark.is_file() else ""
        if text:
            return int(text)
        time.sleep(0.05)
    raise AssertionError(f"{mark} was never written")


def _wait_gone(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while not _gone(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def _kill_if_alive(*marks: Path) -> None:
    for mark in marks:
        text = mark.read_text().strip() if mark.is_file() else ""
        if text and not _gone(int(text)):
            with suppress(ProcessLookupError):
                os.kill(int(text), signal.SIGKILL)


@needs_proc
def test_timeout_releases_callers_pipe_and_stops_the_tree(tmp_path) -> None:
    """``run_tests.py | tee log`` returned only once the orphaned pytest ended, which was never."""
    mark = tmp_path / "grandchild.pid"
    grandchild = textwrap.dedent(
        f"""
        import os, time
        open({str(mark)!r}, "w").write(str(os.getpid()))
        try:
            time.sleep(600)
        except KeyboardInterrupt:
            print("interrupted in grandchild", flush=True)
            raise
        """
    )
    driver = f"import runpy; runpy.run_path({str(SCRIPT)!r})['_run_command']({_parent_of(grandchild)!r}, timeout=3)"
    try:
        result = subprocess.run(
            [sys.executable, "-c", driver],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=40,
        )
        assert "timed out after 3s" in result.stdout
        assert "interrupted in grandchild" in result.stdout
        assert _wait_gone(_wait_for_pid(mark))
    finally:
        _kill_if_alive(mark)


@needs_proc
def test_timeout_stops_a_process_left_behind_by_one_that_exits(tmp_path) -> None:
    """A test that starts another process on SIGINT and exits leaves it reparented out of uv's tree.

    It inherited the output pipe, so ``run_tests.py | tee log`` waited for it as for the orphaned pytest.
    """
    mark, mark2 = tmp_path / "grandchild.pid", tmp_path / "left_behind.pid"
    grandchild = textwrap.dedent(
        f"""
        import os, signal, subprocess, sys, time
        def leave_one_behind(*_):
            sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
            open({str(mark2)!r}, "w").write(str(sleeper.pid))
            os._exit(0)
        signal.signal(signal.SIGINT, leave_one_behind)
        open({str(mark)!r}, "w").write(str(os.getpid()))
        while True:
            time.sleep(1)
        """
    )
    driver = (
        f"import runpy; run = runpy.run_path({str(SCRIPT)!r})['_run_command']; "
        f"run.__globals__['_STOP_GRACE'] = 2.0; run({_parent_of(grandchild)!r}, timeout=3)"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", driver],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=40,
        )
        assert "timed out after 3s" in result.stdout
        assert _wait_gone(_wait_for_pid(mark))
        assert _wait_gone(_wait_for_pid(mark2))
    finally:
        _kill_if_alive(mark, mark2)


@needs_proc
def test_timeout_escalates_to_sigkill(tmp_path, monkeypatch) -> None:
    """A test that ignores SIGINT and SIGTERM, and starts another process on SIGINT, is still stopped."""
    monkeypatch.setattr(run_tests, "_STOP_GRACE", 1.0)
    mark, mark2 = tmp_path / "grandchild.pid", tmp_path / "great_grandchild.pid"
    grandchild = textwrap.dedent(
        f"""
        import os, signal, subprocess, sys, time
        def started_another(*_):
            sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
            open({str(mark2)!r}, "w").write(str(sleeper.pid))
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, started_another)
        open({str(mark)!r}, "w").write(str(os.getpid()))
        while True:
            time.sleep(1)
        """
    )
    try:
        assert run_tests._run_command(_parent_of(grandchild), timeout=3) is None
        assert _wait_gone(_wait_for_pid(mark))
        assert _wait_gone(_wait_for_pid(mark2))
    finally:
        _kill_if_alive(mark, mark2)


def test_suite_command_stays_in_callers_process_group_and_passes_results_through(capfd) -> None:
    """Ctrl+C on the terminal still reaches pytest directly, and a finished command is reported as before."""
    child = "import os, sys; print('pgid', os.getpgid(0), flush=True); sys.exit(7)"

    result = run_tests._run_command([sys.executable, "-c", child], timeout=30)

    assert result is not None and result.returncode == 7
    assert f"pgid {os.getpgid(0)}" in capfd.readouterr().out


def test_suite_command_keeps_an_outer_runs_tag(monkeypatch, capfd) -> None:
    """A run_tests.py inside another one's suite command adds its tag: the outer timeout still finds its processes."""
    monkeypatch.setenv("I4H_RUN_TESTS_TAGS", "outer")
    child = "import os; print('tags', os.environ['I4H_RUN_TESTS_TAGS'], flush=True)"

    result = run_tests._run_command([sys.executable, "-c", child], timeout=30)

    assert result is not None and result.returncode == 0
    tags = capfd.readouterr().out.split("tags ", 1)[1].split()[0].split(":")
    assert len(tags) == 2 and tags[0] == "outer" and tags[1]


def test_timeout_without_proc_kills_the_command_as_before(monkeypatch) -> None:
    monkeypatch.setattr(run_tests, "_descendants", lambda *_args: {})
    started: list[subprocess.Popen] = []
    real_popen = subprocess.Popen

    def popen(*args, **kwargs):
        started.append(real_popen(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(run_tests.subprocess, "Popen", popen)
    begun = time.monotonic()

    assert run_tests._run_command([sys.executable, "-c", "import time; time.sleep(600)"], timeout=2) is None
    assert time.monotonic() - begun < 5
    assert started[0].poll() is not None


def test_no_gr00t_test_run_rewrites_the_tracked_lock() -> None:
    """WF-AI-053 on DGX Spark: the light suite left tasks/gr00t_n17/uv.lock modified after a live-only request."""
    commands = [c for suite in run_tests.SUITES.values() for c in suite if c.project.startswith("tasks/gr00t_")]
    assert commands
    for command in commands:
        for coverage in (False, True):
            argv = command.argv(coverage=coverage)
            assert "--frozen" in argv[: argv.index("pytest")]
