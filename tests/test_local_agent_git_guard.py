# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The destructive-git guard of ``local-agent/tmux-shell.sh`` over a command matrix (NVBug 7035695).

The adapter checks a command before it looks for tmux. Without tmux on ``PATH`` a refused command
exits 1 with the guard's message and any other command exits 127 ("install tmux"), so no command runs.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "local-agent" / "tmux-shell.sh"
TOOLS = ("bash", "id", "mkdir", "chmod", "grep")

pytestmark = pytest.mark.skipif(any(shutil.which(tool) is None for tool in TOOLS), reason="a shell tool is missing")

REFUSED = [
    # Refused before NVBug 7035695, and still refused.
    "git reset --hard",
    "git checkout -- README.md",
    "echo x; git stash",
    "cd . && git reset --hard",
    "git clean -fd",
    "git restore README.md",
    "git stash list",
    "git checkout -b newbranch",
    "ls | git stash",
    "GIT reset --hard",
    'git commit -m "x; git reset y"',
    # Global options before the subcommand.
    "git -C . reset --hard",
    "git -C third_party/IsaacLab-Arena checkout abc123",
    "git -c core.pager=cat reset --hard",
    "git --git-dir=.git --work-tree=. reset --hard",
    "git --git-dir .git reset --hard",
    "git --git-dir=.git --work-tree=. checkout .",
    "git --no-pager stash",
    "git -P reset --hard",
    "git -C . stash list",
    "git -Cthird_party/IsaacLab reset --hard",
    "git -C. -ccore.pager=cat restore README.md",
    "git -ccore.pager=cat clean -fd",
    # Wrappers and assignments.
    "env git checkout -- README.md",
    "env -i git reset --hard",
    "env FOO=1 git reset --hard",
    "GIT_DIR=.git git reset --hard",
    "GIT_DIR= git reset --hard",
    "env FOO= git reset --hard",
    "command git restore README.md",
    "exec git reset --hard",
    "nohup git clean -fdx",
    "time git stash",
    "sudo git clean -fdx",
    "nice -n 5 git reset --hard",
    "nice -n5 git reset --hard",
    "nice --adjustment 5 git restore README.md",
    "nice --adjustment=-5 git clean -fd",
    "nice -5 git stash",
    "sudo -u root git reset --hard",
    "sudo --user root git reset --hard",
    "sudo -uroot git reset --hard",
    "sudo --user=root nice -n 5 git -C. reset --hard",
    "sudo -i git reset --hard",
    "sudo -s git reset --hard",
    # Subshells, groups and negation.
    "(git stash)",
    "( git stash )",
    "{ git stash; }",
    "cd x && (git stash)",
    "cd x && ( git -C . reset --hard )",
    "! git reset --hard",
    "git stash;echo done",
    # A path to git.
    "/usr/bin/git reset --hard",
    "./git reset --hard",
    "true && /usr/bin/git -C . checkout .",
    # git switch that discards changes.
    "git switch -f main",
    "git switch -f -",
    "git switch --discard-changes main",
    "git switch main --force",
    "git switch --force main",
]

# Still allowed: read-only git, git that keeps uncommitted changes, and text that mentions git.
# Not caught, as before: $(...), backticks, bash -c, eval and env -u VAR.
PASSED = [
    "git status --short",
    "git diff -- README.md",
    "git log --oneline -5",
    "git log --oneline reset",
    "git rev-parse --show-toplevel",
    "git lfs pull",
    "git clone https://github.com/isaac-for-healthcare/i4h-workflows x",
    "git fetch origin && git log origin/main -1",
    'git add -A && git commit -m "Reset the scene"',
    "git branch -D old",
    "git push --force",
    "git switch main",
    "git switch -c feature",
    "git switch -C feature",
    "git -C third_party/IsaacLab rev-parse HEAD",
    "git -C third_party/IsaacLab log -1 --format=%H",
    "git -C . log --grep reset",
    "git -C . diff -- reset.py",
    "git -C reset status",
    "git -C clean log",
    "git -c color.ui=never diff",
    "git -Cthird_party/IsaacLab status --short",
    "git -ccore.pager=cat log -1",
    "nice -n 5 git status --short",
    "sudo -u root git diff",
    "nice -n 5 echo git reset --hard",
    "sudo -u git reset --hard",
    "sudo --user git reset --hard",
    "git --no-pager log -1",
    "GIT_PAGER=cat git log -1",
    "git-lfs checkout",
    "digit reset",
    "legit reset",
    "mygit reset --hard",
    "./setup.sh",
    "python3 scripts/run_tests.py --suite light",
    "cat .gitignore",
    "ls ~/.git-credentials",
    'echo "git reset --hard"',
    "echo git reset --hard",
    "echo 'Never run `git reset --hard`'",
    'echo "(git stash) is blocked"',
    'echo "Careful! git reset --hard loses work"',
    'git commit -m "Document why (git reset) is blocked"',
    'grep -rn "git checkout" docs/',
    "grep -rn 'git stash' skills",
    'rg "git reset" .',
    "sed -i 's/(git stash)/x/' file.md",
    "cat > notes.md <<'EOF'\n- git checkout main to switch\nEOF",
    "cat > notes.md <<'EOF'\nNever run `git reset --hard` here.\nEOF",
    "cat > x.md <<'EOF'\n* use git status\n- Git reset is not allowed\nEOF",
    "cat <<'EOF' > a.md\n1. `git checkout` is forbidden\nEOF",
]


@pytest.fixture(scope="module")
def no_tmux_env(tmp_path_factory) -> dict[str, str]:
    bin_dir = tmp_path_factory.mktemp("bin")
    for tool in TOOLS:
        (bin_dir / tool).symlink_to(shutil.which(tool))
    root = tmp_path_factory.mktemp("checkout")
    return dict(os.environ, PATH=str(bin_dir), I4H_AGENT_REPO_ROOT=str(root), I4H_TMUX_SESSION="i4h-git-guard")


def _adapter(command: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run([str(ADAPTER), "-c", command], env=env, capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize("command", REFUSED)
def test_destructive_git_is_refused(no_tmux_env, command) -> None:
    result = _adapter(command, no_tmux_env)
    assert result.returncode == 1, result.stderr
    assert "BLOCKED destructive git" in result.stderr


@pytest.mark.parametrize("command", PASSED)
def test_other_commands_pass_the_guard(no_tmux_env, command) -> None:
    result = _adapter(command, no_tmux_env)
    assert result.returncode == 127, result.stderr
    assert "install tmux" in result.stderr
    assert "BLOCKED" not in result.stderr
