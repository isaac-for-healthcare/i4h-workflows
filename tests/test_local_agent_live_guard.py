# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The live-session guards of ``local-agent/tmux-shell.sh`` and ``bridge.sh bake`` (NVBug 7083316).

"Add a blue cube" made the Local Agent export the live stage, resolve its authoring facts and patch the
scene's sources in 2 of 3 runs, and a third run closed the session with ``pkill -f <scene>``. While a
session ``bridge.sh`` started is open, the shell adapter refuses the bake steps until ``bridge.sh bake``
has recorded the user's request (quoted by the model; a keyword check, not proof), a request covers one bake,
and the adapter refuses stopping processes by name at any time.

As in ``test_local_agent_git_guard.py``, ``tmux`` is usually not on ``PATH``: a refused command exits 1 with
the guard's message and any other command exits 127 ("install tmux"), so no command runs. The tests of when a
bake request is used up run commands through a stand-in ``tmux`` and ``arena/.venv/bin/python`` instead.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "local-agent" / "tmux-shell.sh"
# The guard and the session lock; touch runs the command line a stand-in tmux is sent.
TOOLS = ("bash", "id", "mkdir", "chmod", "grep", "mv", "rm", "rmdir", "sed", "sleep", "touch")

pytestmark = pytest.mark.skipif(any(shutil.which(tool) is None for tool in TOOLS), reason="a shell tool is missing")

PY = "arena/.venv/bin/python"
EXPORT = f"{PY} scripts/live_scene_edit.py export-scene --workflow my_workflow --root-path /World/envs/env_0"
SNAPSHOT = f'{PY} scripts/authoring_info.py snapshot my_workflow "$I4H_RUN_DIR/live_scene.json"'

BAKE_STEPS = [
    EXPORT + ' --output-path "$I4H_RUN_DIR/live_scene.json"',
    SNAPSHOT,
    f"{PY} scripts/live_scene_edit.py --timeout 60 export-scene --workflow my_workflow --output-path x.json",
    f"{PY} scripts/live_scene_edit.py export-scene \\\n  --workflow my_workflow \\\n  --output-path x.json",
    'I4H_RUN_DIR="$(./local-agent/bridge.sh rundir my_workflow)"\n' + EXPORT + " --output-path x.json",
    "cd . && python3 scripts/authoring_info.py snapshot my_workflow x.json > facts.json",
    f"{EXPORT} --output-path x.json && {SNAPSHOT}",
]

LIVE_STEPS = [
    f"{PY} scripts/live_scene_edit.py add-cube --prim-path /World/envs/env_0/BlueCube --color 0,0,1",
    f"{PY} scripts/live_scene_edit.py inspect --prim-path /World/envs/env_0/BlueCube",
    f"{PY} scripts/live_scene_edit.py capture-camera --prim-path /World/envs/env_0/Cam --output-path c.png",
    f"{PY} scripts/authoring_info.py asset g1",
    f"{PY} scripts/live_scene_edit.py --help",
    "grep -rn export-scene skills/",
    "./local-agent/bridge.sh status my_workflow",
    "./local-agent/bridge.sh bake my_workflow 'Bake it.'",
    "./local-agent/bridge.sh stop my_workflow",
]

STOP_BY_NAME = [
    'pkill -f "my_workflow"',
    "pkill -f run_workflow.py",
    "killall python3",
    "sudo pkill kit",
    "/usr/bin/pkill -f isaac",
    "cd . && pkill -9 -f my_workflow",
    "echo stopping; killall -q kit",
    "kill $(pgrep -f my_workflow)",
    "kill -9 `pidof kit`",
    "kill -TERM $(/usr/bin/pgrep -f isaac)",
    "pgrep -f my_workflow | xargs kill",
    "pgrep -f my_workflow | xargs -r kill -9",
    "pgrep -f my_workflow | grep -v 1 | xargs kill",
    "timeout 5 pkill -f kit",
    "timeout -s KILL 5 killall kit",
    "sudo timeout --kill-after=2 10 pkill kit",
]

STOP_BY_PID = [
    "kill 12345",
    "kill -TERM -- -12345",
    "./local-agent/bridge.sh stop my_workflow",
    "./stop.sh my_workflow",
    "pgrep -af my_workflow",
    "echo never pkill or killall here",
    "grep -rn pkill docs/",
    "ps -o pid,cmd -p 12345",
    "pgrep -f kit || kill 12345",
    "pgrep -f kit && kill 12345",
    "timeout 5 kill 12345",
    "timeout 30 ./stop.sh my_workflow",
]


@pytest.fixture
def checkout(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in TOOLS:
        (bin_dir / tool).symlink_to(shutil.which(tool))
    root = tmp_path / "checkout"
    (root / ".run" / "local-agent-bridge").mkdir(parents=True)
    env = dict(os.environ, PATH=str(bin_dir), I4H_AGENT_REPO_ROOT=str(root), I4H_TMUX_SESSION="i4h-live-guard")
    return root, env


@pytest.fixture
def live_pid():
    """A session leader standing in for the live scene; not this test's child, so it is reaped once stopped."""
    code = "import os, time; os.setsid(); time.sleep(60)"
    started = subprocess.run(
        ["bash", "-c", f'"$0" -c "{code}" </dev/null >/dev/null 2>&1 & echo $!', sys.executable],
        capture_output=True,
        text=True,
        check=True,
    )
    pid = int(started.stdout)
    yield pid
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _open_session(root: Path, pid: int, scene: str = "my_workflow") -> Path:
    state = root / ".run" / "local-agent-bridge"
    (state / f"{scene}.pid").write_text(f"{pid}\n")
    return state


def _adapter(command: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run([str(ADAPTER), "-c", command], env=env, capture_output=True, text=True, timeout=30)


def _passes(result: subprocess.CompletedProcess) -> bool:
    return result.returncode == 127 and "install tmux" in result.stderr and "BLOCKED" not in result.stderr


# A tmux that runs the adapter's command line at once in the checkout, and a Python that exits 1 when the
# checkout holds fail.<one of its arguments> (fail.export-scene: the export refuses for a missing visual check).
FAKE_TMUX = """#!{bash}
[[ $1 == send-keys && ${{@: -1}} == Enter && ${{@: -2:1}} == *source\\ */run.* ]] || exit 0
cd "$I4H_AGENT_REPO_ROOT" && exec {bash} -c "${{@: -2:1}}"
"""
FAKE_PYTHON = """#!{bash}
for arg; do [[ -e fail.$arg ]] && {{ echo "refused: $arg"; exit 1; }}; done
echo "ran: $2"
if [[ $2 == snapshot && -n ${{I4H_BAKE_SNAPSHOT_RECEIPT:-}} ]]; then
    printf '%s\\n' "$3" >> "$I4H_BAKE_SNAPSHOT_RECEIPT"
fi
"""


@pytest.fixture
def shell(checkout):
    """The checkout with a stand-in tmux on PATH, so the adapter runs commands and reports their status."""
    root, env = checkout
    bash = shutil.which("bash")
    tmux = Path(env["PATH"]) / "tmux"
    tmux.write_text(FAKE_TMUX.format(bash=bash))
    tmux.chmod(0o755)
    python = root / PY
    python.parent.mkdir(parents=True)
    python.write_text(FAKE_PYTHON.format(bash=bash))
    python.chmod(0o755)
    return root, env


@pytest.mark.parametrize("command", BAKE_STEPS)
def test_a_bake_step_is_refused_while_a_live_session_has_no_bake_request(checkout, live_pid, command) -> None:
    root, env = checkout
    _open_session(root, live_pid)

    result = _adapter(command, env)

    assert result.returncode == 1, result.stderr
    assert "BLOCKED bake: scene my_workflow is open live" in result.stderr
    assert "report the live result and wait" in result.stderr
    assert "./local-agent/bridge.sh bake my_workflow" in result.stderr


@pytest.mark.parametrize("command", LIVE_STEPS)
def test_live_edits_and_inspection_pass_during_a_live_session(checkout, live_pid, command) -> None:
    root, env = checkout
    _open_session(root, live_pid)

    assert _passes(_adapter(command, env))


@pytest.mark.parametrize("command", BAKE_STEPS)
def test_a_bake_step_passes_once_the_user_asked_to_bake(checkout, live_pid, command) -> None:
    root, env = checkout
    state = _open_session(root, live_pid)
    (state / "my_workflow.bake").write_text("Bake it.\n")

    assert _passes(_adapter(command, env))


@pytest.mark.parametrize("command", BAKE_STEPS[:2])
def test_a_bake_step_passes_without_a_live_session(checkout, command) -> None:
    root, env = checkout
    # No session, then a pid file whose process has exited (and one with no pid): nothing is live.
    assert _passes(_adapter(command, env))
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    state = _open_session(root, dead.pid)
    (state / "other.pid").write_text("")
    assert _passes(_adapter(command, env))


def test_a_bake_request_covers_one_bake(shell, live_pid) -> None:
    root, env = shell
    state = _open_session(root, live_pid)
    (state / "my_workflow.bake").write_text("Bake it.\n")

    # Export then snapshot, as the skill does: the export leaves the request, the snapshot uses it up.
    assert _adapter(BAKE_STEPS[0], env).returncode == 0
    assert (state / "my_workflow.bake").exists()
    result = _adapter(SNAPSHOT, env)
    assert result.returncode == 0, result.stderr
    assert "ran: snapshot" in result.stdout
    assert not (state / "my_workflow.bake").exists()
    assert (state / "my_workflow.baked").read_text() == "Bake it.\n"

    # "Now move the cube 10 cm left": that edit stays live until the user asks to bake again.
    for command in (BAKE_STEPS[0], SNAPSHOT):
        result = _adapter(command, env)
        assert result.returncode == 1, result.stderr
        assert "its last bake request was used by the snapshot already taken" in result.stderr
        assert "./local-agent/bridge.sh bake my_workflow" in result.stderr
        assert "ran:" not in result.stdout

    (state / "my_workflow.bake").write_text("Save that too.\n")
    assert _adapter(BAKE_STEPS[-1], env).returncode == 0
    assert (state / "my_workflow.baked").read_text() == "Save that too.\n"


def test_missing_tmux_does_not_consume_a_bake_request(checkout, live_pid) -> None:
    root, env = checkout
    state = _open_session(root, live_pid)
    (state / "my_workflow.bake").write_text("Bake it.\n")

    for command in [*BAKE_STEPS[:2], BAKE_STEPS[-1]]:
        assert _passes(_adapter(command, env))
        assert (state / "my_workflow.bake").read_text() == "Bake it.\n"
        assert not (state / "my_workflow.baked").exists()


@pytest.mark.parametrize("step", ["export-scene", "snapshot"])
def test_a_failed_bake_leaves_the_request_for_the_retry(shell, live_pid, step) -> None:
    # An export refused for a missing visual check, or a failed snapshot, did not bake: once the agent has
    # taken the capture, the retry runs on the same request.
    root, env = shell
    state = _open_session(root, live_pid)
    (state / "my_workflow.bake").write_text("Bake it.\n")
    (root / f"fail.{step}").touch()

    result = _adapter(BAKE_STEPS[-1], env)
    assert result.returncode == 1, result.stderr
    assert f"refused: {step}" in result.stdout
    assert (state / "my_workflow.bake").read_text() == "Bake it.\n"
    assert not (state / "my_workflow.baked").exists()

    (root / f"fail.{step}").unlink()
    result = _adapter(BAKE_STEPS[-1], env)
    assert result.returncode == 0, result.stderr
    assert "ran: snapshot" in result.stdout
    assert (state / "my_workflow.baked").read_text() == "Bake it.\n"


def _skill_bake_block() -> str:
    text = (ROOT / "skills" / "i4h-workflow-scene-edit" / "SKILL.md").read_text(encoding="utf-8")
    blocks = [block.split("```", 1)[0] for block in text.split("```bash\n")[1:]]
    (block,) = (block for block in blocks if "export-scene" in block and "authoring_info.py snapshot" in block)
    return block.replace("<scene>", "my_workflow")


def test_the_skill_bake_block_keeps_the_request_when_the_export_is_refused(shell, live_pid) -> None:
    # The scene-edit skill's own block: a refused export must stop the snapshot, which would otherwise run on
    # the live_scene.json an earlier bake left, exit 0 and use up the request the retry needs.
    root, env = shell
    state = _open_session(root, live_pid)
    (state / "my_workflow.bake").write_text("Bake it.\n")
    (root / "fail.export-scene").touch()
    block = _skill_bake_block()

    result = _adapter(block, env)
    assert result.returncode == 1, result.stderr
    assert "refused: export-scene" in result.stdout
    assert "ran: snapshot" not in result.stdout
    assert (state / "my_workflow.bake").read_text() == "Bake it.\n"
    assert not (state / "my_workflow.baked").exists()

    (root / "fail.export-scene").unlink()
    result = _adapter(block, env)
    assert result.returncode == 0, result.stderr
    assert "ran: snapshot" in result.stdout
    assert (state / "my_workflow.baked").read_text() == "Bake it.\n"


def test_a_bake_request_is_checked_under_the_shell_lock(shell, live_pid) -> None:
    # Concurrent calls: a snapshot that waits for the shell sees the request as the call before it left it.
    root, env = shell
    state = _open_session(root, live_pid)
    (state / "my_workflow.bake").write_text("Bake it.\n")
    lock = root / ".run" / f"local-agent-tmux.{os.getuid()}" / "session.lock.d"
    lock.mkdir(parents=True)
    (lock / "owner").write_text(f"{live_pid}\n")

    waiting = subprocess.Popen(
        [str(ADAPTER), "-c", SNAPSHOT], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        time.sleep(0.5)
        assert waiting.poll() is None, waiting.communicate()
        # The call holding the shell bakes and uses the request up, then lets go.
        (state / "my_workflow.bake").rename(state / "my_workflow.baked")
        (lock / "owner").unlink()
        lock.rmdir()
        _, stderr = waiting.communicate(timeout=30)
    finally:
        if waiting.poll() is None:
            waiting.kill()

    assert waiting.returncode == 1, stderr
    assert "its last bake request was used by the snapshot already taken" in stderr


def test_a_bake_request_for_another_scene_does_not_open_this_one(checkout, live_pid) -> None:
    root, env = checkout
    state = _open_session(root, live_pid)
    (state / "other_scene.bake").write_text("Bake it.\n")

    result = _adapter(BAKE_STEPS[0], env)

    assert result.returncode == 1, result.stderr
    assert "BLOCKED bake" in result.stderr


@pytest.mark.parametrize("command", STOP_BY_NAME)
def test_stopping_by_name_is_refused(checkout, command) -> None:
    _, env = checkout

    result = _adapter(command, env)

    assert result.returncode == 1, result.stderr
    assert "BLOCKED stop by name" in result.stderr
    assert "./local-agent/bridge.sh stop <scene>" in result.stderr


@pytest.mark.parametrize("command", STOP_BY_PID)
def test_stopping_by_pid_or_launcher_passes(checkout, command) -> None:
    _, env = checkout

    assert _passes(_adapter(command, env))


# bridge.sh bake, start and stop, in a copy of the checkout whose session is a plain sleeping process.


@pytest.fixture
def bridge_checkout(tmp_path):
    (tmp_path / "local-agent").mkdir()
    # A port of its own: the scene-edit skill runs these tests while a live session holds 8226 (WF-AI-023).
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    bridge = (ROOT / "local-agent" / "bridge.sh").read_text()
    assert "PORT=8226" in bridge
    (tmp_path / "local-agent" / "bridge.sh").write_text(bridge.replace("PORT=8226", f"PORT={port}"))
    shutil.copy2(ROOT / "local-agent" / "user_request.py", tmp_path / "local-agent" / "user_request.py")
    state = tmp_path / ".run" / "local-agent-bridge"
    state.mkdir(parents=True)
    run_dir = tmp_path / "runs" / "my_workflow" / "20261207_120000"
    run_dir.mkdir(parents=True)
    (state / "my_workflow.run-dir").write_text(f"{run_dir}\n")
    return tmp_path, state, run_dir


def _bridge(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(root / "local-agent" / "bridge.sh"), *args],
        capture_output=True,
        text=True,
        timeout=60,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
    )


# user_request.py reads the requests; tests/test_local_agent_user_request.py holds the wordings.
@pytest.mark.parametrize("request_text", ["Do not bake or save it.", "Should we save it?", "Save a screenshot."])
def test_bake_needs_the_users_words_asking_for_it(bridge_checkout, live_pid, request_text) -> None:
    root, state, run_dir = bridge_checkout
    (state / "my_workflow.pid").write_text(f"{live_pid}\n")

    result = _bridge(root, "bake", "my_workflow", request_text)

    assert result.returncode == 2, result.stderr
    assert "the edits stay live-only" in result.stderr
    assert not (state / "my_workflow.bake").exists()


@pytest.mark.parametrize("request_text", ["Bake it.", "- bake all changes and stop.", "Save the scene"])
def test_bake_records_the_request_for_the_open_session(bridge_checkout, live_pid, request_text) -> None:
    root, state, run_dir = bridge_checkout
    (state / "my_workflow.pid").write_text(f"{live_pid}\n")

    result = _bridge(root, "bake", "my_workflow", request_text)

    assert result.returncode == 0, result.stderr
    assert (state / "my_workflow.bake").read_text() == request_text + "\n"
    assert (run_dir / "bake_request.txt").read_text() == request_text + "\n"


def test_a_local_agent_bake_takes_the_user_words_of_this_turn(bridge_checkout, live_pid) -> None:
    """NVBug 7083316, WF-AI-078 at afcd077e: the agent reused an earlier turn's request, then wrote its own; also when
    bridge.sh is called from inside a script, the words must be sentences of the message the plugin recorded."""
    root, state, _ = bridge_checkout
    (state / "my_workflow.pid").write_text(f"{live_pid}\n")
    agent = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"I4H_LOCAL_AGENT": "1"}

    def bake(words: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(root / "local-agent" / "bridge.sh"), "bake", "my_workflow", words],
            capture_output=True,
            text=True,
            timeout=60,
            env=agent,
        )

    assert bake("Bake it.").returncode == 2  # no recorded message: refused
    (state / "user-message.txt").write_text(
        "Move G1 to another pose. Save this second edit to the owning source, stop, and reopen.\n"
    )
    for words in ("Persist the current live scene edits", "save", "Move G1 to another pose"):
        result = bake(words)
        assert result.returncode == 2, words
        assert "user's own words" in result.stderr
    assert not (state / "my_workflow.bake").exists()
    assert bake("Save this second edit to the owning source, stop, and reopen.").returncode == 0
    assert bake("“Save this second edit to the owning source, stop, and reopen”").returncode == 0
    # WF-AI-023 at ebd4c5e1: the message as OpenCode kept it, wrapped in quotes with escaped inner quotes.
    (state / "user-message.txt").write_text(
        '"Edit my_workflow live: add a surgical table and a room camera from the perspective view, check it visually, '
        'then \\"Bake all changes and stop.\\""\n'
    )
    assert bake("Bake all changes and stop.").returncode == 0
    assert bake("then bake all changes and stop").returncode == 2
    # A person at the terminal (no Local Agent) records whatever they type, as before.
    assert _bridge(root, "bake", "my_workflow", "Bake it.").returncode == 0


def test_bake_needs_an_open_session(bridge_checkout) -> None:
    root, state, _ = bridge_checkout

    result = _bridge(root, "bake", "my_workflow", "Bake it.")

    assert result.returncode == 1
    assert "no managed session for my_workflow" in result.stderr
    assert not (state / "my_workflow.bake").exists()


def test_stop_clears_the_bake_request(bridge_checkout, live_pid) -> None:
    root, state, _ = bridge_checkout
    (state / "my_workflow.pid").write_text(f"{live_pid}\n")
    assert _bridge(root, "bake", "my_workflow", "Bake it.").returncode == 0

    result = _bridge(root, "stop", "my_workflow")

    assert result.returncode == 0, result.stderr
    assert "stopped scene=my_workflow" in result.stdout
    assert not (state / "my_workflow.bake").exists()
    assert not _alive(live_pid)


def test_a_local_agent_stop_does_not_discard_a_bake_the_user_asked_for(bridge_checkout, live_pid, monkeypatch) -> None:
    """NVBug 7184853, WF-AI-004 at 6803bf11: bake, then stop with no snapshot, three times; every edit was lost."""
    root, state, run_dir = bridge_checkout
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    (state / "my_workflow.pid").write_text(f"{live_pid}\n")
    (state / "user-message.txt").write_text("Bake all changes and stop.\n")
    baked = _bridge(root, "bake", "my_workflow", "Bake all changes and stop.")
    assert baked.returncode == 0, baked.stderr
    assert "nothing is saved yet" in baked.stdout and f"snapshot my_workflow {run_dir}/live_scene.json" in baked.stdout

    refused = _bridge(root, "stop", "my_workflow")

    assert refused.returncode == 1
    assert "was not stopped" in refused.stderr and "export-scene --workflow my_workflow" in refused.stderr
    assert _alive(live_pid) and (state / "my_workflow.bake").exists()

    # A bake that cannot be done does not keep the simulator open: the repeated stop runs and says what was lost.
    stopped = _bridge(root, "stop", "my_workflow")

    assert stopped.returncode == 0, stopped.stderr
    assert "live edits of my_workflow are discarded" in stopped.stdout
    assert not _alive(live_pid)
    assert not list(state.glob("my_workflow.bake")) and not list(state.glob("my_workflow.stop-asked"))


@pytest.mark.parametrize(
    ("message", "stops"),
    [
        ("Create a scene with a table. Report the pose, but leave the bridge running.", False),
        ("Add a cube. Do not stop the session.", False),
        ("Have G1 walk forward and stop near the table.", False),
        ("Place the cube close to it.", False),
        ("Set the joints and leave the bridge running until I say stop.", False),
        ("Stop the robot and leave the bridge running.", False),
        ("Can I stop now without losing my edits?", False),
        ("Don't stop and restart the bridge. Leave it running.", False),
        ("Move the cart. No need to stop or restart the bridge. Leave it running.", False),
        ("No need to save or stop the bridge. I want to keep editing.", False),
        ("Do not save, stop or restart.", False),
        ("Can you tell me whether I should save or stop the bridge?", False),
        ("Do not restart the simulator. Just stop the bridge.", True),
        ("Do not stop or restart the bridge.", False),
        ("Please don't close the session and reopen the scene.", False),
        ("Don't save, just stop the bridge.", True),
        ("Don't save it. Stop.", True),
        ("Stop without saving.", True),
        ("Stop the bridge when you're done.", True),
        ("Could you stop the session?", True),
        ('Edit it live, check it, then "Bake all changes and stop."', True),
        ("Stop.", True),
        ("Discard the edits.", True),
        ("Close the live session.", True),
    ],
)
def test_a_local_agent_stop_keeps_unsaved_edits_the_user_did_not_give_up(
    bridge_checkout, live_pid, monkeypatch, message, stops
) -> None:
    """WF-AI-078 at caf51fee: told to leave the bridge running, the agent stopped it and lost every edit."""
    root, state, _ = bridge_checkout
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    pid_file = state / "my_workflow.pid"
    pid_file.write_text(f"{live_pid}\n")
    (state / "user-message.txt").write_text(message + "\n")
    (state / "live_edit.stamp").touch()
    edited = pid_file.stat().st_mtime_ns + 1_000_000_000
    os.utime(state / "live_edit.stamp", ns=(edited, edited))

    result = _bridge(root, "stop", "my_workflow")

    assert (result.returncode == 0) is stops, result.stderr
    assert _alive(live_pid) is not stops
    assert ("live edits that are not saved" in result.stderr) is not stops
    if not stops:  # nothing is lost without an edit since the session opened
        os.utime(state / "live_edit.stamp", ns=(1, 1))
        assert _bridge(root, "stop", "my_workflow").returncode == 0


def test_a_local_agent_stop_keeps_edits_made_after_the_snapshot_or_the_reopen(
    bridge_checkout, live_pid, monkeypatch
) -> None:
    root, state, run_dir = bridge_checkout
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    (state / "my_workflow.pid").write_text(f"{live_pid}\n")
    (state / "my_workflow.baked").write_text("Bake it.\n")
    snapshot, stamp = run_dir / "live_scene.json", state / "live_edit.stamp"
    snapshot.write_text("{}\n")
    stamp.touch()
    (state / "user-message.id").write_text("ses_a:2\n")
    (state / "user-message.txt").write_text("Move G1 again. Leave the bridge running.\n")
    at = snapshot.stat().st_mtime_ns
    os.utime(stamp, ns=(at + 10**9, at + 10**9))
    assert "not saved" in _bridge(root, "stop", "my_workflow").stderr
    # the one stop the user asked for was used before the reopen
    (state / "user-message.txt").write_text("Save, stop and reopen. Verify the bake and leave the bridge running.\n")
    (state / "my_workflow.stop-message").write_text("ses_a:2\n")
    assert "not saved" in _bridge(root, "stop", "my_workflow").stderr
    assert _alive(live_pid)
    # a snapshot of the repair lets the session be reopened again
    os.utime(snapshot, ns=(at + 2 * 10**9, at + 2 * 10**9))
    assert _bridge(root, "stop", "my_workflow").returncode == 0


@pytest.mark.parametrize(
    ("message", "stands"),
    [("Bake it. No, do not save it.", False), ("Don't save yet, check it first. Then save it.", True)],
)
def test_a_later_refusal_withdraws_the_request(bridge_checkout, live_pid, monkeypatch, message, stands) -> None:
    root, state, _ = bridge_checkout
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    (state / "my_workflow.pid").write_text(f"{live_pid}\n")
    (state / "user-message.txt").write_text(message + "\n")
    codes = [_bridge(root, "bake", "my_workflow", part).returncode for part in re.split(r"(?<=\.) ", message)]
    assert (0 in codes) is stands, codes


def test_a_failed_bake_leaves_the_session_open_when_no_stop_was_asked(bridge_checkout, live_pid, monkeypatch) -> None:
    root, state, _ = bridge_checkout
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    (state / "my_workflow.pid").write_text(f"{live_pid}\n")
    (state / "my_workflow.bake").write_text("Bake it.\n")
    (state / "user-message.txt").write_text("Bake it.\n")
    refused = _bridge(root, "stop", "my_workflow").stderr
    assert "leave the session running and tell the user" in refused and "repeat this stop" not in refused


@pytest.mark.parametrize("verified", [False, True])
def test_a_stop_says_when_the_reopened_bake_was_never_compared(bridge_checkout, live_pid, verified) -> None:
    """WF-AI-023 at 06a31803: the reopened session was stopped with its bake unverified."""
    root, state, run_dir = bridge_checkout
    (state / "my_workflow.pid").write_text(f"{live_pid}\n")
    for name in ("live_scene.json", "bake_request.txt"):
        (run_dir / name).write_text("{}\n")
    if verified:
        (run_dir / "verify_bake.json").write_text('{"verified": true, "visual_checks": []}\n')
    (state / "my_workflow.unverified-bake").write_text(f"{run_dir}\n")
    stopped = _bridge(root, "stop", "my_workflow")
    assert stopped.returncode == 0
    assert (
        f"verify-bake --workflow my_workflow --snapshot {run_dir}/live_scene.json" in stopped.stdout
    ) is not verified


def test_a_stop_and_the_status_name_the_comparison_an_applied_bake_still_needs(bridge_checkout, live_pid) -> None:
    """WF-AI-023 at 0f520539: "bake all changes and stop" ended at the stop, with the saved scene never compared."""
    root, state, run_dir = bridge_checkout
    (state / "my_workflow.pid").write_text(f"{live_pid}\n")
    (state / "my_workflow.baked").write_text("Bake it.\n")
    (state / "my_workflow.applied").write_text(f"{run_dir}\n")
    for name in ("live_scene.json", "bake_request.txt"):
        (run_dir / name).write_text("{}\n")
    steps = "bridge.sh start my_workflow, then arena/.venv/bin/python scripts/live_scene_edit.py verify-bake"
    for command in ("stop", "status"):
        said = _bridge(root, command, "my_workflow").stdout
        assert "NOT FINISHED" in said and steps in said, said
    # a newer snapshot still to be applied comes first: a start would end its grant
    (state / "my_workflow.apply").write_text("{}\n")
    assert "NOT FINISHED" not in _bridge(root, "status", "my_workflow").stdout
    (state / "my_workflow.apply").unlink()
    # compared, whatever it found, or not applied yet: neither is an open comparison
    (run_dir / "verify_bake.json").write_text('{"verified": false, "visual_checks": []}\n')
    assert "NOT FINISHED" not in _bridge(root, "status", "my_workflow").stdout
    (run_dir / "verify_bake.json").unlink()
    (state / "my_workflow.applied").unlink()
    assert "NOT FINISHED" not in _bridge(root, "status", "my_workflow").stdout


def test_a_stop_cut_short_has_still_answered_the_request(bridge_checkout, live_pid, monkeypatch) -> None:
    """WF-AI-078 at f2dace5e: the agent gave the stop 10 s; the next one then closed the reopened, verified scene."""
    root, state, _ = bridge_checkout
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    deaf = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"  # still closing down
    with subprocess.Popen([sys.executable, "-c", deaf], start_new_session=True) as scene:
        try:
            time.sleep(0.5)
            (state / "my_workflow.pid").write_text(f"{scene.pid}\n")
            (state / "user-message.txt").write_text(
                "Save the scene, then stop. Reopen it in a fresh simulator process.\n"
            )
            (state / "user-message.id").write_text("ses_a:1\n")
            with pytest.raises(subprocess.TimeoutExpired):
                subprocess.run(
                    ["bash", str(root / "local-agent" / "bridge.sh"), "stop", "my_workflow"],
                    capture_output=True,
                    timeout=3,
                )
            assert (state / "my_workflow.stop-message").read_text() == "ses_a:1\n"
        finally:
            scene.kill()


@pytest.mark.parametrize(
    ("message", "bake", "refused"),
    [
        ("Stop.", None, True),
        ("Stop the bridge and open the scene again.", None, False),
        ("Stop the bridge. Then add a lamp to my_workflow live.", None, False),
        ("Move the cart.", None, False),  # a stop of an earlier message
        ("Save the scene and stop.", "unverified", False),  # reopened once for verify-bake
        ("Save the scene and stop.", "verified", True),
    ],
)
def test_a_scene_the_user_stopped_is_not_opened_again(bridge_checkout, monkeypatch, message, bake, refused) -> None:
    """WF-AI-053 at ca375081: asked to stop, the agent stopped the scene and started it again."""
    root, state, run_dir = bridge_checkout
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    (state / "user-message.txt").write_text(message + "\n")
    (state / "user-message.id").write_text("ses_a:2\n")
    (state / "my_workflow.stop-message").write_text("ses_a:1\n" if message.startswith("Move") else "ses_a:2\n")
    if bake:
        for name in ("live_scene.json", "bake_request.txt"):
            (run_dir / name).write_text("{}\n")
        (run_dir / "verify_bake.json").write_text(
            f'{{"verified": {str(bake == "verified").lower()}, "visual_checks": []}}\n'
        )
        (state / "my_workflow.unverified-bake").write_text(f"{run_dir}\n")
        (state / "my_workflow.run-dir").write_text(f"{run_dir.parent}/20261207_130000\n")  # the reopened session
    started = _bridge(
        root, "start", "my_workflow"
    )  # this checkout has no simulator: a start that is let through fails later
    assert ("the user asked to stop it" in started.stderr) is refused, started.stderr
    assert started.returncode != 0


def test_a_session_does_not_start_in_the_run_directory_of_a_bake(bridge_checkout) -> None:
    """WF-AI-078 at f2dace5e: the reopened session wrote its log and state over those of the bake."""
    root, state, run_dir = bridge_checkout
    for name in ("live_scene.json", "bake_request.txt"):
        (run_dir / name).write_text("{}\n")
    (run_dir / "local-agent-live.log").write_text("the session that baked\n")
    refused = _bridge(root, "start", "my_workflow", str(run_dir))
    assert refused.returncode == 2
    assert "bridge.sh start my_workflow without a directory" in refused.stderr
    assert f"--snapshot {run_dir}/live_scene.json" in refused.stderr
    assert (run_dir / "local-agent-live.log").read_text() == "the session that baked\n"
    assert not (state / "my_workflow.pid").exists()


def test_the_scene_the_user_asked_to_reopen_stays_open_once_verified(bridge_checkout, live_pid, monkeypatch) -> None:
    root, state, run_dir = bridge_checkout
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    (state / "my_workflow.pid").write_text(f"{live_pid}\n")
    (state / "user-message.txt").write_text("Save the scene, then stop. Reopen it in a fresh simulator process.\n")
    (state / "user-message.id").write_text("ses_a:1\n")
    (state / "my_workflow.stop-message").write_text("ses_a:1\n")  # the stop before the reopen
    for name in ("live_scene.json", "bake_request.txt"):
        (run_dir / name).write_text("{}\n")
    (state / "my_workflow.unverified-bake").write_text(f"{run_dir}\n")
    # WF-AI-078 at ca375081: closed before it was compared with its own bake
    for report in (
        None,
        '{"passed": false, "visual_checks": "pending"}\n',
        '{"passed": fal',
    ):  # never run, cut short, cut off
        if report:
            (run_dir / "verify_bake.json").write_text(report)
        never = _bridge(root, "stop", "my_workflow")
        assert never.returncode == 1 and "its comparison with the bake has no result" in never.stderr, report
        assert f"--snapshot {run_dir}/live_scene.json" in never.stderr and _alive(live_pid)
    (run_dir / "verify_bake.json").write_text('{"verified": true, "visual_checks": []}\n')

    refused = _bridge(root, "stop", "my_workflow")

    assert refused.returncode == 1 and "did not ask to stop it now" in refused.stderr
    assert _alive(live_pid)
    # a bake that did not verify needs another stop to be repaired; so does "Bake it and stop." at the end
    (run_dir / "verify_bake.json").write_text('{"verified": false}\n')
    assert _bridge(root, "stop", "my_workflow").returncode == 0


@pytest.mark.parametrize("message", [None, ""])
def test_a_stop_without_a_recorded_message_keeps_unsaved_edits(bridge_checkout, live_pid, monkeypatch, message) -> None:
    """No recorded user message is no permission to lose the user's edits (NVBug 7184853)."""
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    root, state, _ = bridge_checkout
    (state / "my_workflow.pid").write_text(f"{live_pid}\n")
    if message is not None:
        (state / "user-message.txt").write_text(message)
    (state / "live_edit.stamp").touch()
    os.utime(state / "my_workflow.pid", (1, 1))
    refused = _bridge(root, "stop", "my_workflow")
    assert refused.returncode != 0 and "the user did not ask to stop" in refused.stderr
    assert _alive(live_pid)


def test_a_local_agent_stop_after_the_snapshot_runs_at_once(bridge_checkout, live_pid, monkeypatch) -> None:
    root, state, _ = bridge_checkout
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    (state / "my_workflow.pid").write_text(f"{live_pid}\n")
    (state / "my_workflow.baked").write_text("Bake it.\n")

    result = _bridge(root, "stop", "my_workflow")

    assert result.returncode == 0, result.stderr
    assert "discarded" not in result.stdout
    assert not _alive(live_pid)


def test_stop_reports_a_used_bake_and_clears_it(bridge_checkout, live_pid) -> None:
    root, state, run_dir = bridge_checkout
    (state / "my_workflow.pid").write_text(f"{live_pid}\n")
    (state / "my_workflow.baked").write_text("Bake it.\n")
    (run_dir / "live_scene.json").write_text("{}\n")

    result = _bridge(root, "stop", "my_workflow")

    assert result.returncode == 0, result.stderr
    assert "bridge: baked session" in result.stdout
    assert "verify-bake --workflow my_workflow" in result.stdout
    # A command a model can run as printed: a real yes/no rubric, not a placeholder.
    assert "--check 'Does the reopened scene show" in result.stdout and "<" not in result.stdout
    assert not (state / "my_workflow.baked").exists()


def test_start_clears_a_bake_request_left_by_an_earlier_session(bridge_checkout) -> None:
    root, state, _ = bridge_checkout
    (state / "my_workflow.bake").write_text("Bake it.\n")
    (state / "my_workflow.baked").write_text("Bake it.\n")

    # The copy has no run.sh, so the launch itself fails; the request is gone before it.
    result = _bridge(root, "start", "my_workflow")

    assert result.returncode == 1
    assert not (state / "my_workflow.bake").exists()
    assert not (state / "my_workflow.baked").exists()


@pytest.mark.parametrize("words", ["- bake all changes and stop.", "bake all changes and stop."])
def test_the_words_a_refused_bake_names_pass_the_bridge_too(bridge_checkout, live_pid, monkeypatch, words) -> None:
    """The plugin's refusal prints the user's sentence in lower case, a list marker included (WF-AI-023, WF-AI-004)."""
    root, state, _ = bridge_checkout
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    (state / "my_workflow.pid").write_text(f"{live_pid}\n")
    message = 'Add a table.\n  - Bake all changes and stop.\nThen "Bake all changes and stop."\n'
    (state / "user-message.txt").write_text(message)

    result = _bridge(root, "bake", "my_workflow", words)

    assert result.returncode == 0, result.stderr


def test_one_message_authorizes_one_applied_bake(bridge_checkout, live_pid, monkeypatch) -> None:
    """NVBug 7083316: repeating bridge.sh bake with the same words opened a second bake for later edits."""
    root, state, run_dir = bridge_checkout
    monkeypatch.setenv("I4H_LOCAL_AGENT", "1")
    (state / "my_workflow.pid").write_text(f"{live_pid}\n")
    (state / "user-message.txt").write_text("Bake it.\n")
    (state / "user-message.id").write_text("ses_a:1\n")
    assert _bridge(root, "bake", "my_workflow", "Bake it.").returncode == 0
    # the snapshot was taken but not applied yet: the same request may be repeated
    assert _bridge(root, "bake", "my_workflow", "Bake it.").returncode == 0
    (state / "my_workflow.applied").write_text("grant\n")
    again = _bridge(root, "bake", "my_workflow", "Bake it.")
    assert again.returncode == 2
    assert "already applied" in again.stderr
    # a restart does not make the same message a new request, and drops the old session's export
    (state / "my_workflow.export").write_text("{}\n")
    (state / "my_workflow.pid").unlink()
    _bridge(root, "start", "my_workflow", str(run_dir))
    assert not (state / "my_workflow.applied").exists() and not (state / "my_workflow.export").exists()
    (state / "my_workflow.pid").write_text(f"{live_pid}\n")
    assert _bridge(root, "bake", "my_workflow", "Bake it.").returncode == 2
    # unless verify-bake found that bake wrong: it may be repaired and saved again
    report = run_dir / "verify_bake.json"
    report.write_text('{"passed": false, "visual_checks": "pending", "mismatch": false}\n')
    assert _bridge(root, "bake", "my_workflow", "Bake it.").returncode == 2
    report.write_text('{"passed": false, "mismatch": true}\n')
    assert _bridge(root, "bake", "my_workflow", "Bake it.").returncode == 0
    # once: the repaired bake is newer than that report
    applied = state / "my_workflow.applied"
    applied.write_text(f"{run_dir}\n")
    later = report.stat().st_mtime_ns + 1_000_000
    os.utime(applied, ns=(later, later))
    assert _bridge(root, "bake", "my_workflow", "Bake it.").returncode == 2
    (state / "user-message.id").write_text("ses_a:2\n")  # the user asks again
    assert _bridge(root, "bake", "my_workflow", "Bake it.").returncode == 0


def test_a_repeated_stop_or_a_failed_start_keeps_the_grant_to_apply(bridge_checkout, live_pid) -> None:
    root, state, run_dir = bridge_checkout
    (state / "my_workflow.pid").write_text(f"{live_pid}\n")
    grant = state / "my_workflow.apply"
    grant.write_text("{}\n")
    assert _bridge(root, "stop", "my_workflow").returncode == 0
    assert _bridge(root, "stop", "my_workflow").returncode == 0
    assert grant.exists()
    # a start refused before its launch
    assert _bridge(root, "start", "my_workflow", "/elsewhere").returncode == 2
    assert grant.exists()
    _bridge(root, "start", "my_workflow")  # launched (there is no run.sh here, so it fails after that)
    assert not grant.exists()
