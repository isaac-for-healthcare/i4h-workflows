# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual tmux adapter with a non-secret canary credential."""

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")


@pytest.fixture(autouse=True)
def isolated_tmux(tmp_path, monkeypatch):
    """Let each test start its own Bash server without a shutdown/restart race."""
    executable = shutil.which("tmux")
    socket = f"i4h-test-{uuid.uuid4().hex}"
    wrapper_dir = tmp_path / "tmux-bin"
    wrapper_dir.mkdir()
    wrapper = wrapper_dir / "tmux"
    config = tmp_path / "tmux.conf"
    config.write_text("set-option -g default-shell /bin/bash\n")
    wrapper.write_text(f'#!/bin/sh\nexec {executable} -L {socket} -f "{config}" "$@"\n')
    wrapper.chmod(0o755)
    monkeypatch.setenv("PATH", f"{wrapper_dir}:{os.environ['PATH']}")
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


@pytest.fixture
def bake_session(tmp_path):
    state = tmp_path / ".run" / "local-agent-bridge"
    state.mkdir(parents=True)
    (state / "my_workflow.pid").write_text(str(os.getpid()))
    (state / "my_workflow.bake").write_text("Bake it.\n")
    snapshot = tmp_path / "live_scene.json"
    snapshot.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "workflow": "my_workflow",
                "environment_root": "/World/envs/env_0",
                "items": [],
            }
        )
    )
    command = shlex.join(
        [sys.executable, str(ROOT / "scripts/authoring_info.py"), "snapshot", "my_workflow", str(snapshot)]
    )
    env = _clean_env(
        I4H_AGENT_REPO_ROOT=str(tmp_path), I4H_TMUX_CWD=str(tmp_path), I4H_LOCAL_AGENT="1", I4H_TMUX_SESSION="bake-test"
    )
    return state, command, env


def _bake_command(command, env):
    return subprocess.run(
        [str(ROOT / "local-agent/tmux-shell.sh"), "-c", command], env=env, capture_output=True, text=True, timeout=30
    )


@pytest.mark.parametrize("failure", ["missing_visual_check", "invalid_snapshot", "skipped_snapshot"])
def test_failed_bake_can_retry_without_another_request(tmp_path, bake_session, failure):
    state, command, env = bake_session
    if failure == "missing_visual_check":
        scripts = tmp_path / "scripts"
        scripts.mkdir()
        shutil.copy2(ROOT / "scripts/live_scene_edit.py", scripts / "live_scene_edit.py")
        (tmp_path / "arena").symlink_to(ROOT / "arena", target_is_directory=True)
        export = shlex.join(
            [
                sys.executable,
                str(scripts / "live_scene_edit.py"),
                "export-scene",
                "--workflow",
                "my_workflow",
                "--root-path",
                "/World/envs/env_0",
                "--output-path",
                str(tmp_path / "live_scene.json"),
            ]
        )
        attempt = export + " && " + command
    elif failure == "invalid_snapshot":
        attempt = command.replace("live_scene.json", "missing.json")
    else:
        attempt = "if false; then " + command + "; fi"
    first = _bake_command(attempt, env)
    assert first.returncode == (0 if failure == "skipped_snapshot" else 1), first.stdout + first.stderr
    if failure == "missing_visual_check":
        assert "no visual check" in first.stdout
    assert (state / "my_workflow.bake").read_text() == "Bake it.\n"
    assert not (state / "my_workflow.baked").exists()

    retry = _bake_command(command, env)
    assert retry.returncode == 0, retry.stdout + retry.stderr
    json.loads(retry.stdout)
    assert not (state / "my_workflow.bake").exists()
    assert (state / "my_workflow.baked").read_text() == "Bake it.\n"
    assert "snapshot already taken" in _bake_command(command, env).stderr
    (state / "my_workflow.bake").write_text("Save that too.\n")
    assert _bake_command(command, env).returncode == 0
    assert (state / "my_workflow.baked").read_text() == "Save that too.\n"


def test_a_dropped_first_character_does_not_lose_the_bake_receipt(tmp_path, bake_session):
    # After Ctrl-C bash can drop the first character typed next. The command then ran without its receipt and the
    # request stayed open for a second bake. This tmux always drops it from the line that runs a command.
    state, command, env = bake_session
    fake = tmp_path / "bin" / "tmux"
    fake.parent.mkdir()
    fake.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ $1 == send-keys && ${5:-} == Enter && $4 == *local-agent-tmux.*/*.sh* ]]; then\n'
        f'    exec {shlex.quote(shutil.which("tmux"))} send-keys -t "$3" "${{4:1}}" Enter\n'
        "fi\n"
        f'exec {shlex.quote(shutil.which("tmux"))} "$@"\n'
    )
    fake.chmod(0o755)
    result = _bake_command(command, env | {"PATH": f"{fake.parent}{os.pathsep}{env['PATH']}"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (state / "my_workflow.bake").exists()
    assert (state / "my_workflow.baked").read_text() == "Bake it.\n"


def test_each_command_gets_the_message_it_answers(bake_session):
    # The pane outlives a call: the next command must not keep the previous conversation's message (NVBug 7184853).
    _, _, env = bake_session
    show = 'echo "message=[${I4H_USER_MESSAGE:-}]"'
    for named in ("ab12", "cd34", ""):
        assert f"message=[{named or 'none'}]" in _bake_command(show, env | {"I4H_USER_MESSAGE": named}).stdout


def test_successful_snapshot_consumes_request_even_if_a_later_command_fails(bake_session):
    state, command, env = bake_session
    result = _bake_command(command + "; false", env)
    assert result.returncode == 1, result.stdout + result.stderr
    assert (state / "my_workflow.baked").exists()
    assert not (state / "my_workflow.bake").exists()


def test_queued_snapshot_checks_authorization_after_acquiring_the_lock(tmp_path, bake_session):
    state, command, env = bake_session
    (state / "my_workflow.bake").unlink()
    (state / "messages").mkdir(exist_ok=True)
    (state / "messages/ab12.txt").write_text("Bake it.\n")  # the plugin records the user's message (NVBug 7083316)
    env = env | {"I4H_USER_MESSAGE": "ab12"}
    agent = tmp_path / "local-agent"
    agent.mkdir()
    for name in ("bridge.sh", "user_request.py"):
        shutil.copy2(ROOT / "local-agent" / name, agent / name)
    started, release = tmp_path / "started", tmp_path / "release"
    authorize = shlex.join(["bash", str(agent / "bridge.sh"), "bake", "my_workflow", "Bake it."])
    holder = (
        f"touch {shlex.quote(str(started))}; "
        f"while ! test -f {shlex.quote(str(release))}; do sleep .01; done; {authorize}"
    )
    first = subprocess.Popen(
        [str(ROOT / "local-agent/tmux-shell.sh"), "-c", holder],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    second = None
    try:
        deadline = time.monotonic() + 10
        while not started.exists() and time.monotonic() < deadline:
            assert first.poll() is None
            time.sleep(0.01)
        assert started.exists()
        trace = tmp_path / "queued.trace"
        with trace.open("w") as stderr:
            second = subprocess.Popen(
                ["bash", "-x", str(ROOT / "local-agent/tmux-shell.sh"), "-c", command],
                env=env,
                stdout=subprocess.PIPE,
                stderr=stderr,
                text=True,
            )
            deadline = time.monotonic() + 10
            while "session.lock.d" not in trace.read_text() and second.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert "session.lock.d" in trace.read_text(), trace.read_text()
            assert second.poll() is None
            release.touch()
            stdout, stderr = first.communicate(timeout=10)
            assert first.returncode == 0, stdout + stderr
            output, _ = second.communicate(timeout=10)
            assert second.returncode == 0, trace.read_text()
            json.loads(output)
        assert (state / "my_workflow.baked").exists()
    finally:
        release.touch()
        first.communicate(timeout=10)
        if second is not None:
            second.communicate(timeout=10)


def test_a_slow_pane_runs_a_repeated_line_once(tmp_path, bake_session):
    """The adapter types a line again when the pane has not started it: a pane that was only slow then has both."""
    _, _, env = bake_session
    fake = tmp_path / "bin" / "tmux"
    fake.parent.mkdir()
    real = shlex.quote(shutil.which("tmux"))
    fake.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ $1 == send-keys && ${5:-} == Enter && $4 == *local-agent-tmux.*/run.* ]]; then\n"
        f'    {real} send-keys -t "$3" "$4" Enter\n'
        "fi\n"
        f'exec {real} "$@"\n'
    )
    fake.chmod(0o755)
    count = tmp_path / "count"
    result = _bake_command(
        f"echo ran >> {shlex.quote(str(count))}; sleep .3", env | {"PATH": f"{fake.parent}{os.pathsep}{env['PATH']}"}
    )
    assert result.returncode == 0, result.stdout + result.stderr
    time.sleep(0.5)
    assert count.read_text() == "ran\n"
