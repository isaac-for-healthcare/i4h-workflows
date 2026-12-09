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
# The adapter takes its session lock before it looks for tmux, so a passing command also needs the lock's tools.
TOOLS = ("bash", "id", "mkdir", "chmod", "grep", "rm", "rmdir", "sed", "sleep")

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
    "git --config-env core.pager=HOME reset --hard",
    "git --attr-source HEAD reset --hard",
    "git --shallow-file .git/shallow checkout .",
    "git -C . --config-env core.pager=HOME stash",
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
    # Wrapper options that take the next word as their value.
    "env -u FOO git checkout -- README.md",
    "env --unset FOO git reset --hard",
    "env -C . git reset --hard",
    "env -C third_party/IsaacLab git reset --hard",
    "env --chdir . git stash",
    "exec -a name git reset --hard",
    "command time -f %e git stash",
    "command time --format %e git reset --hard",
    "command time -o t.txt git reset --hard",
    "command time --output-file t.txt git stash",
    "sudo -u root env -u FOO nice -n 5 git -C . reset --hard",
    "(env -u FOO git stash)",
    # The same options at the end of a bundle of flags, or abbreviated as getopt allows.
    "env -iu FOO git checkout -- README.md",
    "env -vC . git stash",
    "env --uns FOO git reset --hard",
    "env --ch . git stash",
    "exec -ca name git reset --hard",
    "exec -la name git stash",
    "command time -ao t.txt git stash",
    "command time --out t.txt git reset --hard",
    "command time --f %e git stash",
    "nice --adj 5 git reset --hard",
    "nice --a 5 git stash",
    "sudo -Eu root git reset --hard",
    "sudo -iu root git stash",
    "sudo -nu root git checkout .",
    "sudo --us root git clean -fdx",
    "sudo --gr wheel git stash",
    "sudo --non-int git reset --hard",
    # sudo's getopt string gives -a TYPE a value. Where BSD auth is compiled out, as on Ubuntu, sudo then prints
    # its usage and runs nothing.
    "sudo -a x git stash",
    "sudo -a x -u root git stash",
    "sudo -Aa x git stash",
    # Values that are quoted, escaped or a command substitution.
    'git -C "$(git rev-parse --show-toplevel)" checkout .',
    "git -C $(git rev-parse --show-toplevel) reset --hard",
    "git -C $(pwd) reset --hard",
    "git -C `git rev-parse --show-toplevel` stash",
    'git -c "core.pager=less -R" reset --hard',
    "git -c 'core.pager=less -R' stash",
    'git --git-dir="$(git rev-parse --git-dir)" reset --hard',
    'env -C "my dir" git stash',
    "env -C 'my dir' git -C .. reset --hard",
    "env -C my\\ dir git stash",
    'command time -f "%e %U" git stash',
    "command time -f '%e;%U' git reset --hard",
    'exec -a "my name" git reset --hard',
    "nice -n $(nproc) git stash",
    "nice -n $((1 + 2)) git stash",
    'FOO="a b" git reset --hard',
    "FOO='a b' env git stash",
    'sudo -u "$(id -un)" git stash',
    "FOO=$'a\\'b' git reset --hard",
    "git -c a.b=$'x\\'y' reset --hard",
    "env FOO=$'it\\'s' git stash",
    "git -C . -c a.b=$'x\\'y' checkout .",
    "git -C `echo \\`pwd\\`` reset --hard",
    # VAR+=value and VAR[i]=value, and an assignment that env or sudo takes quoted as a whole.
    "FOO+=x git stash",
    "a[0]=x git stash",
    'env "PATH=$PATH" git stash',
    "env 'FOO=a b' git stash",
    'env -i "PATH=$PATH" "HOME=$HOME" git checkout .',
    'sudo "PATH=$PATH" git stash',
    "sudo 'FOO=a b' git reset --hard",
    'sudo -E "PATH=$PATH" git checkout .',
    # A quoted value or $(...) over several lines.
    "git -c 'x.y=a\nb' stash",
    'git -c "core.pager=less\n" reset --hard',
    'git -C "$(\ngit rev-parse --show-toplevel\n)" checkout .',
    "git -C $(\npwd\n) reset --hard",
    'exec -a "x\ny" git stash',
    'command time -f "%e\n%U" git stash',
    'env -u "FOO\n" git stash',
    'FOO="a\nb" git stash',
    # A wrapper named by its path, or a wrapper or git after one backslash.
    "/usr/bin/env git reset --hard",
    "/usr/bin/env -u FOO git checkout -- README.md",
    "/usr/bin/nice -n 5 git stash",
    "/usr/bin/time -f %e git stash",
    "/usr/bin/time -o t.txt git reset --hard",
    "/usr/bin/nohup git stash",
    "\\time -f %e git stash",
    "\\env git reset --hard",
    "\\git reset --hard",
    "cd . && \\git checkout .",
    "sudo /usr/bin/env git stash",
    # Reserved words and the time keyword in front of a command.
    'for d in .; do git -C "$d" checkout .; done',
    "for d in .; do(git stash); done",
    "if true; then git reset --hard; fi",
    "if git diff --quiet; then :; else git stash; fi",
    "if ! git diff --quiet; then git stash; fi",
    "if false; then :; elif git stash; then :; fi",
    "if git stash; then :; fi",
    "if(git stash); then :; fi",
    "while git stash; do break; done",
    "until git stash; do :; done",
    "time (git stash)",
    "time(git stash)",
    "time { git stash; }",
    "time ! git stash",
    "time -p (git stash)",
    "time -p -- { git reset --hard; }",
    # A reserved word after ), }, ]], fi, done or esac, a for loop without in, and coproc.
    "if (true) then git stash; fi",
    "if (true)then git stash; fi",
    "if (true)\tthen\tgit stash; fi",
    "if [[ -d . ]] then git stash; fi",
    "if ((1)) then git reset --hard; fi",
    "if { true; } then git stash; fi",
    "if (false) then (:) elif (true) then git stash; fi",
    "if false; then { :; } else git stash; fi",
    "if (cd .) then env -u FOO git stash; fi",
    "if (true) then time git stash; fi",
    "(true) && if (true) then git reset --hard; fi",
    "while (true) do git stash; break; done",
    "until ((0)) do git stash; break; done",
    "for ((i=0;i<1;i++)) do git reset --hard; done",
    "for ((;;)) { git stash; break; }",
    "if for x in a; do :; done then git stash; fi",
    "if if true; then :; fi then git stash; fi",
    "if case x in x) :;; esac then git stash; fi",
    "set -- a; for x do git stash; done",
    "coproc git stash; wait",
    "coproc { git stash; }; wait",
    "coproc N (git reset --hard); wait",
    # A backslash-newline joins two lines, as in bash, but a comment ends at its newline.
    "git \\\nreset --hard",
    "git -C . \\\ncheckout .",
    "git \\\n  -C . \\\n  stash",
    "nice -n \\\n5 git reset --hard",
    "env \\\n  -u FOO git stash",
    "# done \\\ngit reset --hard",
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
# Not caught: git inside $(...), backticks or <(...), or a substitution as the command; bash -c, sh -c, eval, trap;
# a quoted, escaped or expanded command name other than one leading backslash ("git", g\it, $GIT) or subcommand
# (git "reset", git \stash, git $verb); a redirection before or glued to the subcommand (>/dev/null git stash,
# git 2>&1 stash, git stash>/dev/null); git right after a case pattern, as in case $x in a) git stash;; esac;
# a value that needs nesting or has an unquoted space in ${...} (git -C $(dirname $(pwd)), ${d:-a b}); wrappers
# not handled here (builtin, timeout, xargs, stdbuf, ionice, setsid, find -exec, ...) and env -S; aliases and
# shell functions (g() { git "$@"; }); git aliases (git -c alias.r=reset r --hard); exec -a git-reset git --hard;
# and git-core binaries run directly. A git shim on PATH would catch those.
# Text that reads like a command start before destructive git is refused, also in a here-document or an argument:
# "If git stash fails" (reserved words match in any case) or "(see above) then git stash" (a reserved word after a
# closer). No line of this repository, third_party or the man pages does that.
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
    'git -C "$(git rev-parse --show-toplevel)" status',
    "git -C $(pwd) log -1",
    "git -C `git rev-parse --show-toplevel` diff",
    'git -c "core.pager=less -R" log -1',
    "git --config-env core.pager=PAGER log -1",
    "git --attr-source HEAD diff",
    "nice -n 5 git status --short",
    "sudo -u root git diff",
    "nice -n 5 echo git reset --hard",
    "sudo -u git reset --hard",
    "sudo --user git reset --hard",
    "nice -n 5 make",
    "nice --adj 5 make",
    "nice -n $(nproc) make",
    "sudo -u root ls",
    "sudo -Eu root make",
    "sudo --us root make",
    "sudo -Eu git reset --hard",
    "sudo --us git reset --hard",
    "sudo -n echo git reset --hard",
    "sudo -a x make",
    'sudo "PATH=$PATH" make',
    'env "PATH=$PATH" make',
    'nice "FOO=1" git stash',
    "FOO+=x make",
    "FOO=$'a\\'b' make",
    "echo $'it\\'s'",
    "git -c 'x.y=a\nb' log -1",
    'git commit -m "Title\n\nKeep the reset logic"',
    "env -u FOO python x.py",
    "env -iu FOO python x.py",
    "env -C third_party/IsaacLab git status",
    'env -C "my dir" make',
    "/usr/bin/env python3 x.py",
    "/usr/bin/env -u FOO python x.py",
    "exec -a name python x.py",
    "command time -f %e pytest",
    'command time -f "%e git reset --hard" make',
    "/usr/bin/time -v python x.py",
    "\\time -f %e pytest",
    "time -p make",
    "time -p echo git stash",
    "time (make)",
    "\\git status",
    'for f in *.md; do git diff -- "$f"; done',
    "for x in git reset --hard; do echo $x; done",
    "if git diff --quiet; then echo clean; fi",
    'while read -r f; do git log -1 -- "$f"; done < files.txt',
    "until git fetch; do sleep 1; done",
    "if (true) then echo git stash; fi",
    "if [[ -n $x ]] then git diff; fi",
    "for ((i=0;i<3;i++)) do git status; done",
    "case $x in a) git status;; esac",
    "coproc make",
    "coproc echo git reset --hard",
    "git log \\\n  --oneline -5",
    "make \\\n  -j8",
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
    "cat > notes.md <<'EOF'\nIf the rebase stops, run git status.\nThen git switch back.\nDo not git stash here.\nEOF",
    "cat > notes.md <<'EOF'\nIf set (strictly) then Git uses it.\nStash (see below), then git switch main.\nEOF",
    "cat > notes.md <<'EOF'\nDon't run git -c 'x' here.\nIt's done; git status shows it.\nEOF",
]

# A here-document of about 120 KB, more than a pipe holds.
LONG_HEREDOC = "\ncat > big.txt <<'EOF'\n" + ("x" * 79 + "\n") * 1500 + "EOF"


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


def test_destructive_git_before_a_long_heredoc_is_refused(no_tmux_env) -> None:
    # When grep read the command from a pipe, printf could die of SIGPIPE once grep -q exited at its first match,
    # and pipefail then turned the match into a pass. That race failed open in most runs, so try three.
    for _ in range(3):
        result = _adapter("git reset --hard" + LONG_HEREDOC, no_tmux_env)
        assert result.returncode == 1, result.stderr
        assert "BLOCKED destructive git" in result.stderr


def test_a_long_heredoc_passes_the_guard(no_tmux_env) -> None:
    result = _adapter("git status" + LONG_HEREDOC, no_tmux_env)
    assert result.returncode == 127, result.stderr
    assert "install tmux" in result.stderr
