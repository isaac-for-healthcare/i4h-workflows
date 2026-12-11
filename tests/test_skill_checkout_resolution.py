# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the shell examples without running any stage commands."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKILLS = sorted(
    path
    for path in (ROOT / "skills").glob("*/SKILL.md")
    if '\nROOT="${I4H_WORKFLOWS:-' in path.read_text() and path.parent.name != "i4h-workflow-setup"
)


def _checkout(path: Path) -> Path:
    (path / "arena/i4h_arena/scenes/manifest").mkdir(parents=True)
    return path


def _resolve(skill: Path, cwd: Path, home: Path, **variables: str) -> subprocess.CompletedProcess[str]:
    text = skill.read_text()
    start = text.index('ROOT="${I4H_WORKFLOWS:-')
    # Stop at the first directory guard, before export/cd or any stage commands.
    end = text.index("exit 2; }", start) + len("exit 2; }")
    script = text[start:end] + '\nprintf "%s\\n" "$ROOT"\n'
    env = {key: value for key, value in os.environ.items() if not key.startswith("I4H_WORKFLOWS")}
    env.update(HOME=str(home), GIT_CEILING_DIRECTORIES=str(cwd.parent), **variables)
    return subprocess.run(["bash", "-c", script], cwd=cwd, env=env, text=True, capture_output=True, check=False)


@pytest.mark.parametrize("skill", SKILLS, ids=lambda path: path.parent.name)
def test_explicit_missing_checkout_does_not_select_another_checkout(skill: Path, tmp_path: Path) -> None:
    home = tmp_path / "home"
    _checkout(home / "i4h-workflows")
    missing = tmp_path / "missing"
    result = _resolve(skill, tmp_path, home, I4H_WORKFLOWS=str(missing))
    assert result.returncode == 2
    assert str(missing) in result.stderr


@pytest.mark.parametrize("skill", SKILLS, ids=lambda path: path.parent.name)
@pytest.mark.parametrize(
    "url", ["https://example.test/team/custom-workflows.git/", "ssh://example.test/custom-workflows.git"]
)
def test_hosted_skill_finds_setup_url_derived_checkout(skill: Path, url: str, tmp_path: Path) -> None:
    home = tmp_path / "home"
    expected = _checkout(home / "custom-workflows")
    _checkout(home / "i4h-workflows")
    result = _resolve(skill, tmp_path, home, I4H_WORKFLOWS_REPO_URL=url)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(expected)


@pytest.mark.parametrize("skill", SKILLS, ids=lambda path: path.parent.name)
def test_explicit_checkout_wins_over_current_repository(skill: Path, tmp_path: Path) -> None:
    expected = _checkout(tmp_path / "selected")
    result = _resolve(skill, ROOT, tmp_path, I4H_WORKFLOWS=str(expected))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(expected)


@pytest.mark.parametrize("skill", SKILLS, ids=lambda path: path.parent.name)
def test_current_repository_wins_over_home_fallback(skill: Path, tmp_path: Path) -> None:
    _checkout(tmp_path / "i4h-workflows")
    result = _resolve(skill, ROOT, tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(ROOT)
