# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual tmux adapter with a non-secret canary credential."""

import hashlib
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")


@pytest.fixture(autouse=True)
def isolated_tmux(tmp_path, monkeypatch):
    """Use an independent Bash server, unaffected by the user's tmux config."""
    executable = shutil.which("tmux")
    socket = f"i4h-test-{uuid.uuid4().hex}"
    wrapper_dir = tmp_path / "tmux-bin"
    wrapper_dir.mkdir()
    wrapper = wrapper_dir / "tmux"
    wrapper.write_text(f'#!/bin/sh\nexec {executable} -L {socket} -f /dev/null "$@"\n')
    wrapper.chmod(0o755)
    monkeypatch.setenv("PATH", f"{wrapper_dir}:{os.environ['PATH']}")
    subprocess.run(["tmux", "new-session", "-d", "-s", "bootstrap", "sleep 120"], check=True)
    subprocess.run(["tmux", "set-option", "-g", "default-shell", "/bin/bash"], check=True)
    try:
        yield
    finally:
        subprocess.run(["tmux", "kill-server"], capture_output=True)


def _clean_env(**overrides: str) -> dict[str, str]:
    """The test process's environment without any vision key the developer may have exported."""
    env = {k: v for k, v in os.environ.items() if k not in ("I4H_AGENT_VL_API_KEY", "I4H_AGENT_VL_API_KEY_FILE")}
    env.update(overrides)
    return env


def test_the_pane_gets_the_key_file_not_the_key(tmp_path):
    # NVBug 7074720: every agent command could read the vision key's value, and the agent echoed it.
    session = f"i4h-test-{uuid.uuid4().hex}"
    key = "fake-key-with ' quotes $ and spaces"
    key_file = tmp_path / "vl-key"
    key_file.write_text(key)
    key_file.chmod(0o600)
    env = _clean_env(
        I4H_TMUX_SESSION=session,
        I4H_AGENT_REPO_ROOT=str(tmp_path),
        I4H_TMUX_CWD=str(tmp_path),
        I4H_AGENT_VL_API_KEY=key,
        I4H_AGENT_VL_API_KEY_FILE=str(key_file),
    )
    command = (
        "printf '%s|' \"${I4H_AGENT_VL_API_KEY-unset}\"; env; set; export -p; "
        'sha256sum < "$I4H_AGENT_VL_API_KEY_FILE"'
    )
    try:
        digest = hashlib.sha256(key.encode()).hexdigest()
        result = subprocess.run(
            [str(ROOT / "local-agent/tmux-shell.sh"), "-c", command],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.startswith("unset|"), result.stdout[:80]
        assert key not in result.stdout
        assert digest in result.stdout
        pane = subprocess.check_output(["tmux", "capture-pane", "-p", "-S", "-", "-t", session], text=True)
        assert key not in pane
        assert "export I4H_AGENT_VL_API_KEY=" not in pane
        assert not list(tmp_path.glob(".run/local-agent-tmux.*/env.*"))
    finally:
        subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True)


@pytest.mark.parametrize("termination", ["success", "failure", "signal"])
def test_agent_closes_its_tmux_session(tmp_path, termination):
    # NVBug 7074720: neither key reaches the agent's commands or the tmux server OpenCode starts,
    # and the vision key file run.sh writes lasts exactly as long as the run.
    subprocess.run(["tmux", "kill-server"], capture_output=True)  # the adapter starts it from OpenCode's env
    canary = "canary-coding-key"  # config.env makes it the vision key too
    key_dir = tmp_path / f"i4h-agent-sessions-{os.getuid()}"
    seen = tmp_path / "seen"
    agent_dir = tmp_path / "local-agent"
    shutil.copytree(ROOT / "local-agent", agent_dir, ignore=shutil.ignore_patterns("opencode.json", ".run"))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    curl = bin_dir / "curl"
    curl.write_text("#!/bin/sh\nexit 0\n")
    curl.chmod(0o755)
    opencode = bin_dir / "opencode"
    opencode.write_text(
        "#!/usr/bin/env python3\n"
        "import os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "probe = 'env; set; export -p; tmux show-environment -g; stat -c %a \"$I4H_AGENT_VL_API_KEY_FILE\"; '\n"
        "probe += 'sha256sum < \"$I4H_AGENT_VL_API_KEY_FILE\"'\n"
        "out = subprocess.run([os.environ['TEST_ADAPTER'], '-c', probe], capture_output=True, text=True).stdout\n"
        "files = len(list(Path(os.environ['TEST_KEY_DIR']).glob('vl-key.*')))\n"
        "Path(os.environ['TEST_SEEN']).write_text(f'{out}\\nkey-files={files}\\n')\n"
        "Path(os.environ['TEST_READY']).touch()\n"
        "if os.environ['TEST_END'] == 'signal': time.sleep(60)\n"
        "sys.exit(7 if os.environ['TEST_END'] == 'failure' else 0)\n"
    )
    opencode.chmod(0o755)
    session = f"i4h-test-{uuid.uuid4().hex}"
    ready = tmp_path / "ready"
    env = _clean_env(
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        I4H_AGENT_PROFILE="nvidia-hosted",
        I4H_AGENT_API_KEY=canary,
        I4H_AGENT_REPO_ROOT=str(tmp_path),
        I4H_AGENT_OPENCODE_BIN=str(opencode),
        I4H_TMUX_SESSION=session,
        XDG_RUNTIME_DIR=str(tmp_path),
        TEST_ADAPTER=str(agent_dir / "tmux-shell.sh"),
        TEST_READY=str(ready),
        TEST_END=termination,
        TEST_KEY_DIR=str(key_dir),
        TEST_SEEN=str(seen),
    )
    process = subprocess.Popen(
        [str(agent_dir / "run.sh"), "agent", "test"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        if termination == "signal":
            deadline = time.monotonic() + 15
            while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            assert ready.exists()
            process.terminate()
        stdout, stderr = process.communicate(timeout=20)
        assert process.returncode == {"success": 0, "failure": 7, "signal": 143}[termination], stdout + stderr
        assert ready.exists()
        assert subprocess.run(["tmux", "has-session", "-t", f"={session}"], capture_output=True).returncode != 0
        output = seen.read_text()
        assert canary not in output
        lines = output.splitlines()
        assert "600" in lines, output[-400:]
        assert hashlib.sha256(canary.encode()).hexdigest() in output
        assert "key-files=1" in lines
        assert not list(key_dir.glob("vl-key.*"))
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
        subprocess.run(["tmux", "kill-session", "-t", f"={session}"], capture_output=True)


def _agent_with_key_file(tmp_path: Path, key_file: Path) -> subprocess.CompletedProcess:
    """``run.sh agent test`` with the caller's own vision key file; OpenCode records the file it was given."""
    agent_dir = tmp_path / "local-agent"
    shutil.copytree(ROOT / "local-agent", agent_dir, ignore=shutil.ignore_patterns("opencode.json", ".run"))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, source in {
        "curl": "#!/bin/sh\nexit 0\n",
        "opencode": (
            "#!/usr/bin/env python3\nimport os\nfrom pathlib import Path\n"
            "Path(os.environ['TEST_STARTED']).write_text(os.environ.get('I4H_AGENT_VL_API_KEY_FILE', 'unset'))\n"
        ),
    }.items():
        path = bin_dir / name
        path.write_text(source)
        path.chmod(0o755)
    env = _clean_env(
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        I4H_AGENT_PROFILE="nvidia-hosted",
        I4H_AGENT_API_KEY="canary-coding-key",
        I4H_AGENT_REPO_ROOT=str(tmp_path),
        I4H_AGENT_OPENCODE_BIN=str(bin_dir / "opencode"),
        I4H_TMUX_SESSION=f"i4h-key-file-{uuid.uuid4().hex}",
        I4H_AGENT_VL_API_KEY_FILE=str(key_file),
        TEST_STARTED=str(tmp_path / "started"),
        XDG_RUNTIME_DIR=str(tmp_path),
    )
    return subprocess.run(
        [str(agent_dir / "run.sh"), "agent", "test"], env=env, capture_output=True, text=True, timeout=30
    )


def test_agent_passes_the_callers_key_file_through(tmp_path):
    key_file = tmp_path / "my-vl-key"
    key_file.write_text("canary-vision-key")
    key_file.chmod(0o600)

    result = _agent_with_key_file(tmp_path, key_file)

    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "started").read_text() == str(key_file)
    assert key_file.read_text() == "canary-vision-key"  # run.sh neither rewrites nor removes it


@pytest.mark.parametrize(
    ("problem", "reason"),
    [("missing", "no such file"), ("directory", "a directory"), ("unreadable", "not readable by you")],
)
def test_agent_refuses_a_callers_key_file_it_cannot_read(tmp_path, problem, reason):
    # The unreadable file used to be dropped silently, so a hosted vision request failed as though no key
    # were configured, and nothing named the path the caller had set.
    key_file = tmp_path / "my-vl-key"
    if problem == "directory":
        key_file.mkdir()
    elif problem == "unreadable":
        if os.geteuid() == 0:
            pytest.skip("root can read any file")
        key_file.write_text("canary-vision-key")
        key_file.chmod(0)

    result = _agent_with_key_file(tmp_path, key_file)

    assert result.returncode == 2, result.stdout + result.stderr
    assert f"cannot read I4H_AGENT_VL_API_KEY_FILE ({key_file}): {reason}" in result.stderr
    assert not (tmp_path / "started").exists()  # OpenCode never started
    assert not (tmp_path / "local-agent" / "opencode.json").exists()


def test_prefix_session_is_not_reused(tmp_path):
    session = f"i4h-prefix-{uuid.uuid4().hex}"
    other = session + "-long"
    subprocess.run(["tmux", "new-session", "-d", "-s", other, "sleep 60"], check=True)
    env = dict(os.environ, I4H_TMUX_SESSION=session, I4H_AGENT_REPO_ROOT=str(tmp_path))
    result = subprocess.run(
        [str(ROOT / "local-agent/tmux-shell.sh"), "-c", "printf isolated"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "isolated"
    for name in (session, other):
        assert subprocess.run(["tmux", "has-session", "-t", f"={name}"], capture_output=True).returncode == 0
    pane = subprocess.check_output(["tmux", "capture-pane", "-p", "-S", "-", "-t", f"={other}:"], text=True)
    assert "source" not in pane


def test_concurrent_launch_cannot_claim_reserved_session(tmp_path):
    agent_dir = tmp_path / "local-agent"
    shutil.copytree(ROOT / "local-agent", agent_dir, ignore=shutil.ignore_patterns("opencode.json", ".run"))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, source in {
        "curl": "#!/bin/sh\nexit 0\n",
        "opencode": (
            "#!/usr/bin/env python3\nimport os,time\nfrom pathlib import Path\n"
            "Path(os.environ['TEST_READY']).touch()\ntime.sleep(60)\n"
        ),
    }.items():
        path = bin_dir / name
        path.write_text(source)
        path.chmod(0o755)
    session = f"i4h-race-{uuid.uuid4().hex}"
    ready = tmp_path / "ready"
    env = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        I4H_AGENT_PROFILE="nvidia-hosted",
        I4H_AGENT_API_KEY="fake-key",
        I4H_AGENT_REPO_ROOT=str(tmp_path),
        I4H_AGENT_OPENCODE_BIN=str(bin_dir / "opencode"),
        I4H_TMUX_SESSION=session,
        TEST_READY=str(ready),
        XDG_RUNTIME_DIR=str(tmp_path),
    )
    argv = [str(agent_dir / "run.sh"), "agent", "test"]
    first = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 15
        while not ready.exists() and first.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready.exists()
        # OpenCode has started but has not created a tmux pane yet.
        assert subprocess.run(["tmux", "has-session", "-t", f"={session}"], capture_output=True).returncode != 0
        second = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=10)
        assert second.returncode == 1
        assert "already reserved" in second.stderr
        assert first.poll() is None
    finally:
        first.terminate()
        first.communicate(timeout=10)


@pytest.mark.parametrize("server", ["started_by_adapter", "started_by_user_with_keys"])
def test_agent_shell_gets_only_the_allowlisted_environment(tmp_path, server):
    """A tmux server copies its starter's environment into every pane (NVBug 7048362).

    Neither the coding-model key and other variables of the adapter's caller nor those
    of the shell that started an existing server may reach the agent shell.
    """
    subprocess.run(["tmux", "kill-server"], capture_output=True)
    canaries = {"I4H_AGENT_API_KEY": "canary-coding-key", "HF_TOKEN": "canary-hf-token"}
    if server == "started_by_user_with_keys":
        subprocess.run(
            ["tmux", "new-session", "-d", "-s", "user", "sleep 120"],
            env=dict(os.environ, **canaries, USER_ONLY_SECRET="canary-user-secret"),
            check=True,
        )
    session = f"i4h-env-{uuid.uuid4().hex}"
    key_file = tmp_path / "vl-key"
    key_file.write_text("canary-vision-key")
    env = _clean_env(
        **canaries,
        I4H_TMUX_SESSION=session,
        I4H_AGENT_REPO_ROOT=str(tmp_path),
        I4H_TMUX_CWD=str(tmp_path),
        I4H_AGENT_VL_API_KEY="canary-vision-key",
        I4H_AGENT_VL_API_KEY_FILE=str(key_file),
    )
    command = (
        'printf "%s|%s|%s|%s\\n" "${I4H_AGENT_API_KEY-unset}" "${HF_TOKEN-unset}" '
        '"${USER_ONLY_SECRET-unset}" "${I4H_AGENT_VL_API_KEY-unset}"; '
        'env | grep -c canary; [ -n "$I4H_AGENT_VL_API_KEY_FILE" ] && echo file-set; '
        "command -v tmux >/dev/null && echo path-ok"
    )
    try:
        result = subprocess.run(
            [str(ROOT / "local-agent/tmux-shell.sh"), "-c", command],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        lines = result.stdout.split()
        # Only the vision key's file path arrives, never a key (NVBug 7074720); PATH comes from the allowlist.
        assert lines == ["unset|unset|unset|unset", "0", "file-set", "path-ok"]
    finally:
        subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True)


def _annotate_endpoint_block() -> str:
    skill = (ROOT / "skills/i4h-workflow-dataset-annotate/SKILL.md").read_text()
    section = skill.split("\n## Resolve the endpoint\n", 1)[1]
    return section.split("```bash\n", 1)[1].split("```", 1)[0]


def test_the_annotate_skill_passes_the_key_file_in_the_persistent_pane(tmp_path):
    # NVBug 7074720: the skill exported the vision key as OPENAI_API_KEY into the shared pane.
    canary = "canary-vision-key"
    key_file = tmp_path / "vl-key"
    key_file.write_text(canary)
    session = f"i4h-annotate-{uuid.uuid4().hex}"
    env = _clean_env(
        I4H_TMUX_SESSION=session,
        I4H_AGENT_REPO_ROOT=str(tmp_path),
        I4H_TMUX_CWD=str(tmp_path),
        I4H_AGENT_VL_BASE_URL="http://127.0.0.1:9",
        I4H_AGENT_VL_MODEL="vision-model",
        I4H_AGENT_VL_API_KEY=canary,
        I4H_AGENT_API_KEY=canary,
        I4H_AGENT_VL_API_KEY_FILE=str(key_file),
    )
    adapter = str(ROOT / "local-agent/tmux-shell.sh")
    try:
        first = subprocess.run([adapter, "-c", _annotate_endpoint_block()], env=env, capture_output=True, text=True)
        assert first.returncode == 0, first.stdout + first.stderr
        probe = "env; set; export -p; declare -p; printf '%s\\n' \"${VLM_ARGS[@]}\""
        second = subprocess.run([adapter, "-c", probe], env=env, capture_output=True, text=True, timeout=30)
        assert second.returncode == 0, second.stderr
        assert canary not in second.stdout
        assert "OPENAI_API_KEY" not in second.stdout
        lines = second.stdout.splitlines()
        assert lines[-4:] == ["--model", "vision-model", "--api-key-file", str(key_file)], lines[-4:]
    finally:
        subprocess.run(["tmux", "kill-session", "-t", f"={session}"], capture_output=True)

    # Outside the Local Agent the block still exports the key for the annotator, as before.
    plain = _clean_env(I4H_AGENT_VL_BASE_URL="http://127.0.0.1:9", I4H_AGENT_VL_MODEL="m", I4H_AGENT_VL_API_KEY="plain")
    result = subprocess.run(
        ["bash", "-c", _annotate_endpoint_block() + 'printf %s "$OPENAI_API_KEY"'],
        env=plain,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "plain"


def test_tmux_server_started_by_agent_does_not_keep_reservation(tmp_path):
    # The agent's first shell starts the tmux server, which must not inherit the lock.
    subprocess.run(["tmux", "kill-server"], capture_output=True)
    agent_dir = tmp_path / "local-agent"
    shutil.copytree(ROOT / "local-agent", agent_dir, ignore=shutil.ignore_patterns("opencode.json", ".run"))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # A shell stub keeps inherited fds, like OpenCode does; Python's subprocess would close them.
    for name, source in {
        "curl": "#!/bin/sh\nexit 0\n",
        "opencode": (
            '#!/bin/sh\n"$TEST_ADAPTER" -c true || exit 3\ntmux new-session -d -s "keeper-$$" \'sleep 120\' || exit 4\n'
        ),
    }.items():
        path = bin_dir / name
        path.write_text(source)
        path.chmod(0o755)
    session = f"i4h-reuse-{uuid.uuid4().hex}"
    env = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        I4H_AGENT_PROFILE="nvidia-hosted",
        I4H_AGENT_API_KEY="fake-key",
        I4H_AGENT_REPO_ROOT=str(tmp_path),
        I4H_AGENT_OPENCODE_BIN=str(bin_dir / "opencode"),
        I4H_TMUX_SESSION=session,
        TEST_ADAPTER=str(agent_dir / "tmux-shell.sh"),
        XDG_RUNTIME_DIR=str(tmp_path),
    )
    argv = [str(agent_dir / "run.sh"), "agent", "test"]
    first = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=30)
    assert first.returncode == 0, first.stdout + first.stderr
    assert subprocess.run(["tmux", "has-session", "-t", f"={session}"], capture_output=True).returncode != 0
    sessions = subprocess.check_output(["tmux", "list-sessions", "-F", "#S"], text=True).split()
    assert any(name.startswith("keeper-") for name in sessions)
    second = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=30)
    assert second.returncode == 0, second.stdout + second.stderr


def _repo_with_edit(tmp_path: Path) -> Path:
    """A repository with an uncommitted README edit and a second branch at the same commit."""
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*argv: str) -> None:
        subprocess.run(
            ["git", "-c", "user.email=t@t", "-c", "user.name=t", *argv], cwd=repo, check=True, capture_output=True
        )

    git("init", "-q", "-b", "main")
    (repo / "README.md").write_text("base\n")
    git("add", "README.md")
    git("commit", "-q", "-m", "readme")
    git("branch", "other")
    (repo / "README.md").write_text("base\nqa-edit\n")
    return repo


def _run_in_adapter(repo: Path, command: str) -> subprocess.CompletedProcess:
    session = f"i4h-git-{uuid.uuid4().hex}"
    env = dict(os.environ, I4H_TMUX_SESSION=session, I4H_AGENT_REPO_ROOT=str(repo), I4H_TMUX_CWD=str(repo))
    try:
        return subprocess.run(
            [str(ROOT / "local-agent/tmux-shell.sh"), "-c", command],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
    finally:
        subprocess.run(["tmux", "kill-session", "-t", f"={session}"], capture_output=True)


@pytest.mark.parametrize(
    "command",
    [
        "git -C . reset --hard",
        "env git checkout -- README.md",
        "(git stash)",
        "/usr/bin/git reset --hard",
        "git switch -f other",
        "command git restore README.md",
    ],
)
def test_disguised_destructive_git_is_blocked(tmp_path, command):
    # NVBug 7035695: wrappers, paths, subshells and global options do not get past the guard.
    repo = _repo_with_edit(tmp_path)
    result = _run_in_adapter(repo, command)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "BLOCKED destructive git" in result.stderr
    assert "qa-edit" in (repo / "README.md").read_text()
    assert subprocess.run(["git", "stash", "list"], cwd=repo, capture_output=True, text=True).stdout == ""


@pytest.mark.parametrize(
    "command", ["git status --short", "git -C . log --oneline -1", "git switch other", 'echo "git reset --hard"']
)
def test_non_destructive_git_still_runs(tmp_path, command):
    repo = _repo_with_edit(tmp_path)
    result = _run_in_adapter(repo, command)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "qa-edit" in (repo / "README.md").read_text()


@pytest.mark.parametrize(
    "command",
    [
        "cat > notes.md <<'EOF'\n- git checkout main to switch\nNever run `git reset --hard` here.\nEOF\n"
        "wc -l < notes.md",
        'echo "(git stash) is blocked"',
        'echo "Careful! git reset --hard loses work"',
        "git -C reset status || true",
    ],
)
def test_git_text_that_runs_today_still_runs(tmp_path, command):
    # Only command starts count: git in quoted text, a markdown bullet or a -C directory still runs.
    repo = _repo_with_edit(tmp_path)
    result = _run_in_adapter(repo, command)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "BLOCKED" not in result.stderr
