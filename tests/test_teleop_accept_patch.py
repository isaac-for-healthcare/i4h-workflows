# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The accept control that lets a scene without a success term save a demonstration (NVBug 7185735)."""

import ast
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
ACCEPT = ROOT / "third_party/isaaclab_teleop_accept.patch"
NO_RECORD = ROOT / "third_party/isaaclab_teleop_no_record.patch"
SETUP = ROOT / "third_party/setup.sh"
GUIDE = ROOT / "docs/workflows/tablecloth.md"


def _added(patch_text: str) -> str:
    return "".join(
        line[1:] for line in patch_text.splitlines(keepends=True) if line.startswith("+") and not line.startswith("+++")
    )


class _Recorder:
    def __init__(self):
        self.calls = []

    def record_pre_reset(self, ids, force_export_or_skip):
        self.calls.append(("record_pre_reset", ids, force_export_or_skip))

    def set_success_to_episodes(self, ids, success):
        self.calls.append(("set_success", ids, success))

    def export_episodes(self, ids):
        self.calls.append(("export", ids))


def _load_helper(no_record: bool):
    """Compile process_accept_request from the patch's own added lines."""
    tree = ast.parse("from __future__ import annotations\n" + _function_source())
    namespace = {
        "gym": SimpleNamespace(Env=object),
        "args_cli": SimpleNamespace(no_record=no_record),
        "torch": SimpleNamespace(tensor=lambda value, dtype, device: ("tensor", value, dtype, device), bool="bool"),
    }
    exec(compile(tree, "isaaclab_teleop_accept.patch", "exec"), namespace)  # noqa: S102
    return namespace["process_accept_request"]


def _function_source() -> str:
    text = _added(ACCEPT.read_text())
    start = text.index("def process_accept_request")
    end = text.index("\n\n\n", start)
    return text[start:end] + "\n"


def _env(episode_length: int = 42):
    return SimpleNamespace(recorder_manager=_Recorder(), device="cuda:0", episode_length_buf=[episode_length])


def test_accept_exports_the_current_episode_as_successful():
    env = _env()
    assert _load_helper(no_record=False)(env, None, True) is True
    assert env.recorder_manager.calls == [
        ("record_pre_reset", [0], False),
        ("set_success", [0], ("tensor", [[True]], "bool", "cuda:0")),
        ("export", [0]),
    ]


@pytest.mark.parametrize(
    ("success_term", "accept_requested", "no_record"),
    [
        (None, False, False),  # the operator has not accepted
        (object(), True, False),  # a scene with a success term decides by itself
        (None, True, True),  # --no-record never exports
    ],
)
def test_accept_exports_nothing_unless_it_applies(success_term, accept_requested, no_record):
    env = _env()
    assert _load_helper(no_record)(env, success_term, accept_requested) is False
    assert env.recorder_manager.calls == []


def test_accept_on_the_step_the_episode_timed_out_saves_nothing(capsys):
    """The time-out already reset the episode, so the recorder holds the fresh, empty one."""
    env = _env(episode_length=0)
    assert _load_helper(no_record=False)(env, None, True) is False
    assert env.recorder_manager.calls == []
    assert "Accept ignored: the episode timed out on this step and was not saved" in capsys.readouterr().out


def test_no_success_term_warning_points_at_the_accept_key():
    patch = ACCEPT.read_text()
    assert '-            " Will not be able to mark recorded demos as successful."' in patch
    assert '+            " Press [A] in the Kit window to accept a demonstration as successful."' in patch
    assert "timed-out episode resets without being saved" in GUIDE.read_text()


def test_patch_binds_the_key_and_resets_after_an_accept():
    added = _added(ACCEPT.read_text())
    assert 'control_keyboard.add_callback("A", accept_recording_instance)' in added
    assert "[A] accept demonstration" in added
    # Each refusal names its own reason: teleoperation without recording is not a success-term scene.
    assert "Accept ignored: this session does not record (--no_record)" in added
    assert re.search(
        r"if running_recording_instance and process_accept_request\(env, success_term, accept_requested\):\n"
        r"\s+success_reset_needed = True",
        added,
    )


def test_inner_loop_declares_the_accept_flag_nonlocal():
    """inner_loop resets accept_requested after each step; without nonlocal that is an UnboundLocalError."""
    patch = ACCEPT.read_text()
    assert re.search(
        r"(?m)^\+\s+nonlocal current_recorded_demo_count, success_step_count, should_reset_recording_instance, "
        r"accept_requested$",
        patch,
    )
    assert re.search(r"(?m)^\+\s+accept_requested = False$", patch)


def test_patch_applies_on_top_of_the_no_record_patch_state(tmp_path):
    """Rebuild the file the accept patch edits from its own context, apply it, and check it is idempotent."""
    text = ACCEPT.read_text()
    lines = []
    for hunk in re.split(r"(?m)^@@ ", text)[1:]:
        header, body = hunk.split("\n", 1)
        start = int(re.match(r"-(\d+)", header)[1])
        lines.extend(["# padding\n"] * (start - 1 - len(lines)))
        lines.extend(line[1:] for line in body.splitlines(keepends=True) if line.startswith((" ", "-")))
    target = tmp_path / "scripts/tools/record_demos.py"
    target.parent.mkdir(parents=True)
    target.write_text("".join(lines))
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)

    def git_apply(*options):
        return subprocess.run(
            ["git", "-C", str(tmp_path), "apply", "--recount", *options, str(ACCEPT)], capture_output=True, text=True
        )

    assert git_apply("--check").returncode == 0
    assert git_apply().returncode == 0
    assert "def process_accept_request" in target.read_text()
    assert git_apply("--check", "-R").returncode == 0  # setup.sh's apply_patch_once sees it as applied


def test_setup_installs_the_accept_patch_after_the_no_record_patch():
    setup = SETUP.read_text()
    assert setup.index("apply_teleop_patch.py") < setup.index("isaaclab_teleop_accept.patch")
    assert "isaaclab_teleop_accept.patch" in GUIDE.read_text()
    assert NO_RECORD.exists()


def test_native_accept_routes_enter_to_the_existing_export_flow():
    patch = ROOT / "third_party/isaaclab_teleop_native_accept.patch"
    # Execute the patched callback map with the actual acceptance/export helper.
    # A remains available to keyboard devices as a movement key.
    postimage = "".join(
        line[1:]
        for line in patch.read_text().splitlines(keepends=True)
        if line.startswith((" ", "+")) and not line.startswith("+++")
    )
    start = postimage.index('        "START":')
    end = postimage.index("    }", start)
    env = _env()

    def accept():
        return _load_helper(no_record=False)(env, None, True)

    namespace = {
        "accept_recording_instance": accept,
        "start_recording_instance": lambda: None,
        "stop_recording_instance": lambda: None,
        "reset_recording_instance": lambda: None,
    }
    exec("callbacks = {\n" + postimage[start:end] + "}\n", namespace)  # noqa: S102
    assert "A" not in namespace["callbacks"]
    assert namespace["callbacks"]["ENTER"]() is True
    assert env.recorder_manager.calls[-1] == ("export", [0])
    setup = SETUP.read_text()
    assert setup.index('"${THIRD_PARTY_DIR}/isaaclab_teleop_accept.patch"') < setup.index(patch.name)
