# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""run.sh launches arena from the environment ./setup.sh made, without syncing it."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

WORKFLOWS_ROOT = Path(__file__).resolve().parent.parent
RUN_SH = WORKFLOWS_ROOT / "run.sh"


def test_every_arena_launch_skips_the_sync() -> None:
    # A sync resolves every path source of arena/pyproject.toml, so one missing
    # component checkout (xray-simulator, numerical_sim) would stop
    # workflows that never import it (NVBug 7047868).
    source = RUN_SH.read_text()
    launches = [line for line in source.splitlines() if re.search(r"uv run --project arena\b", line)]
    for line in launches:
        assert "--no-sync" in line, line
    # The native launcher executes the already-installed interpreter directly.
    # That also avoids dependency resolution and never creates an empty venv.
    assert "exec env -u VIRTUAL_ENV arena/.venv/bin/python" in source
    runner = (WORKFLOWS_ROOT / "scripts/run_workflow.py").read_text()
    assert 'ARENA_PYTHON = ROOT / "arena" / ".venv" / "bin" / "python"' in runner


def test_robot_pd_refuses_an_unsynced_arena(tmp_path: Path) -> None:
    # Without the guard, `uv run --no-sync` would create an empty arena/.venv,
    # which also hides run.sh's own "Run: ./setup.sh" check for later launches.
    shutil.copy2(RUN_SH, tmp_path / "run.sh")
    (tmp_path / "arena").mkdir()
    result = subprocess.run(
        [str(tmp_path / "run.sh"), "robot-pd", "--help"], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "arena is not synced. Run: ./setup.sh" in result.stderr
    assert not (tmp_path / "arena" / ".venv").exists()


def _robot_pd_tree(tmp_path: Path) -> Path:
    # A stand-in arena python: runtime.py runs as the aarch64 host would (the real helper, with the platform and the
    # system libgomp faked); robot_pd_tune.py just prints the environment it was started with.
    shutil.copy2(RUN_SH, tmp_path / "run.sh")
    (tmp_path / "rl" / "i4h_rl").mkdir(parents=True)
    shutil.copy2(WORKFLOWS_ROOT / "rl" / "i4h_rl" / "runtime.py", tmp_path / "rl" / "i4h_rl" / "runtime.py")
    python = tmp_path / "arena" / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(
        "#!/usr/bin/env python3\n"
        "import os, platform, runpy, sys\n"
        "if sys.argv[1].endswith('runtime.py'):\n"
        "    platform.machine = lambda: 'aarch64'\n"
        "    sys.path.insert(0, os.path.dirname(sys.argv[1]))\n"
        "    import runtime\n"
        "    runtime._system_libgomp = lambda: runtime.Path('/lib/aarch64-linux-gnu/libgomp.so.1')\n"
        "    sys.argv[1:] = ['--shell']\n"
        "    runtime.main()\n"
        "else:\n"
        "    print('LD_PRELOAD=' + os.environ.get('LD_PRELOAD', ''))\n"
        "    print('GLIBC_TUNABLES=' + os.environ.get('GLIBC_TUNABLES', ''))\n"
        "    print('ARGS=' + ' '.join(sys.argv[2:]))\n"
    )
    python.chmod(0o755)
    return tmp_path


def test_robot_pd_applies_the_arm_openmp_env(tmp_path: Path) -> None:
    # On aarch64 Isaac Sim exits 1 ("some shared libraries must be loaded before others") unless the system libgomp
    # is preloaded; robot-pd starts it directly, so run.sh has to apply the helper the other launchers use
    # (WF-RUN-027).
    root = _robot_pd_tree(tmp_path)
    env = {"PATH": os.environ["PATH"], "LD_PRELOAD": "/custom/lib.so", "GLIBC_TUNABLES": "glibc.malloc.arena_max=4"}
    result = subprocess.run(
        [str(root / "run.sh"), "robot-pd", "soarm_scissors", "--modes", "inspect-usd"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines() == [
        "LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1:/custom/lib.so",
        "GLIBC_TUNABLES=glibc.malloc.arena_max=4:glibc.rtld.optional_static_tls=2000000",
        "ARGS=soarm_scissors --modes inspect-usd",
    ]


def test_robot_pd_stops_when_the_arm_helper_fails(tmp_path: Path) -> None:
    root = _robot_pd_tree(tmp_path)
    (root / "rl" / "i4h_rl" / "runtime.py").write_text("raise SystemExit(7)\n")
    result = subprocess.run(
        [str(root / "run.sh"), "robot-pd", "--help"], cwd=root, capture_output=True, text=True
    )
    assert result.returncode == 7, result.stdout + result.stderr
    assert "ARGS=" not in result.stdout
