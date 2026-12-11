# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Focused tests for setup selections and external virtual environments."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SETUP = ROOT / "setup.sh"


def _workspace(tmp_path: Path, name: str = "common") -> tuple[Path, Path]:
    workspace = tmp_path / "workspace"
    project = workspace / name
    project.mkdir(parents=True)
    shutil.copy2(SETUP, workspace / "setup.sh")
    (project / "pyproject.toml").write_text("[project]\nname = 'test-project'\nversion = '0'\n", encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        'mkdir -p "$UV_PROJECT_ENVIRONMENT"\n'
        'printf \'%s\\n\' "$*" > "$SETUP_TEST_OUTPUT"\n',
        encoding="utf-8",
    )
    uv.chmod(0o755)
    return workspace, bin_dir


def test_selected_project_uses_external_persistent_venv(tmp_path: Path) -> None:
    workspace, bin_dir = _workspace(tmp_path)
    venv_root = tmp_path / "state" / "venvs"
    output = tmp_path / "uv-args"
    env = os.environ.copy()
    env.update(
        {
            "I4H_SETUP_PROJECTS": "common",
            "I4H_VENV_ROOT": str(venv_root),
            "PATH": f"{bin_dir}{os.pathsep}{env['PATH']}",
            "SETUP_TEST_OUTPUT": str(output),
        }
    )

    result = subprocess.run(
        [str(workspace / "setup.sh")],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert output.read_text(encoding="utf-8").strip() == "sync --project common --locked"
    assert (workspace / "common" / ".venv").is_symlink()
    assert (workspace / "common" / ".venv").resolve() == venv_root / "common"

    linked = subprocess.run(
        [str(workspace / "setup.sh"), "links"],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert linked.returncode == 0, linked.stderr
    assert linked.stdout.strip() == "linked: common"


def test_unknown_project_selection_is_rejected(tmp_path: Path) -> None:
    workspace, bin_dir = _workspace(tmp_path)
    env = os.environ.copy()
    env.update(
        {
            "I4H_SETUP_PROJECTS": "not-a-project",
            "PATH": f"{bin_dir}{os.pathsep}{env['PATH']}",
        }
    )

    result = subprocess.run(
        [str(workspace / "setup.sh")],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert result.stderr.strip() == "unknown I4H_SETUP_PROJECTS entry: not-a-project"


@pytest.mark.parametrize(
    "project", ["tasks/gr00t_n15", "tasks/gr00t_n16", "tasks/gr00t_n17", "tasks/gr00t_n17_tactile"]
)
def test_gr00t_projects_install_the_committed_lock_without_rewriting_it(tmp_path: Path, project: str) -> None:
    # NVBug 7038223: a plain uv sync with uv newer than 0.11.8 re-resolves the
    # GR00T locks and leaves the tracked uv.lock files modified.
    workspace, bin_dir = _workspace(tmp_path, project)
    output = tmp_path / "uv-args"
    env = os.environ.copy()
    env.update(
        {
            "I4H_SETUP_PROJECTS": project,
            "I4H_VENV_ROOT": str(tmp_path / "state" / "venvs"),
            "PATH": f"{bin_dir}{os.pathsep}{env['PATH']}",
            "SETUP_TEST_OUTPUT": str(output),
        }
    )

    result = subprocess.run(
        [str(workspace / "setup.sh")],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert output.read_text(encoding="utf-8").strip() == f"sync --project {project} --frozen"


def _tracked_third_party_files() -> list[str]:
    """The third_party files git tracks, or every file .gitignore whitelists outside a git checkout."""
    listed = subprocess.run(["git", "ls-files", "third_party"], cwd=ROOT, capture_output=True, text=True, check=False)
    if listed.returncode == 0 and listed.stdout.strip():
        return [Path(line).name for line in listed.stdout.splitlines() if line.count("/") == 1]
    whitelist = [
        line[1:].strip("/")
        for line in (ROOT / "third_party" / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.startswith("!")
    ]
    return sorted(
        path.name
        for path in (ROOT / "third_party").iterdir()
        if path.is_file() and any(path.match(pattern) for pattern in whitelist)
    )


def test_clean_keeps_every_tracked_third_party_file(tmp_path: Path) -> None:
    # NVBug 7208349: clean hard-coded its keep-list and deleted the tracked
    # third_party/LICENSE.setup that third_party/.gitignore whitelists.
    workspace, _ = _workspace(tmp_path)
    third_party = workspace / "third_party"
    third_party.mkdir()
    tracked = _tracked_third_party_files()
    assert {".gitignore", "setup.sh", "LICENSE.setup"} <= set(tracked)
    for name in tracked:
        shutil.copy2(ROOT / "third_party" / name, third_party / name)
    checkouts = ("IsaacLab-x", "i4h-physics-simulation")
    for name in checkouts:
        (third_party / name / "src").mkdir(parents=True)
        (third_party / name / "src" / "module.py").write_text("", encoding="utf-8")
    (third_party / "stray-download.tar.gz").write_bytes(b"\0")

    result = subprocess.run(
        ["bash", str(workspace / "setup.sh"), "clean"],
        cwd=workspace,
        env={**os.environ, "I4H_VENV_ROOT": ""},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert sorted(path.name for path in third_party.iterdir()) == sorted(tracked)
    patches = sum(name.endswith(".patch") for name in tracked)
    assert (
        f"clean: removed {len(checkouts) + 1} third_party entries "
        f"(kept .gitignore, setup.sh, LICENSE.setup, {patches} *.patch)"
    ) in result.stdout


def test_clean_keep_list_follows_the_third_party_gitignore(tmp_path: Path) -> None:
    # The keep-list is read from the whitelist, so a newly whitelisted file is kept
    # without editing setup.sh.
    workspace, _ = _workspace(tmp_path)
    third_party = workspace / "third_party"
    third_party.mkdir()
    (third_party / ".gitignore").write_text("*\n!.gitignore\n!/NEW_NOTICE\n!*.diff\n", encoding="utf-8")
    for name in ("NEW_NOTICE", "a.diff", "setup.sh", "checkout"):
        (third_party / name).write_text("", encoding="utf-8")

    result = subprocess.run(
        ["bash", str(workspace / "setup.sh"), "clean"],
        cwd=workspace,
        env={**os.environ, "I4H_VENV_ROOT": ""},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert sorted(path.name for path in third_party.iterdir()) == [".gitignore", "NEW_NOTICE", "a.diff"]
    assert "removed 2 third_party entries (kept .gitignore, NEW_NOTICE, 1 *.diff)" in result.stdout
