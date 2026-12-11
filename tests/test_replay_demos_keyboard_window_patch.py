# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A headless replay builds no half-made pause/resume keyboard, so it prints no Traceback (NVBug 7220934)."""

import gc
import os
import re
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SETUP = ROOT / "third_party/setup.sh"
HEADLESS = ROOT / "third_party/isaaclab_replay_demos_headless.patch"
WINDOW = ROOT / "third_party/isaaclab_replay_demos_keyboard_window.patch"
TARGET = "scripts/tools/replay_demos.py"
# Complete, unmodified TARGET from isaac-sim/IsaacLab at this revision, exported with git show REV:TARGET.
# Keep independent of the patches under test.
ISAACLAB_REV = "0e073af84d22439a71dcbb5078d37e354673c058"
FIXTURE = ROOT / "tests/fixtures/replay_demos_headless/replay_demos.py.txt"


@pytest.fixture(autouse=True)
def _isolated_git(monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)


def _checkout(root: Path, *patches: Path) -> Path:
    """The pinned replay_demos.py in a scratch Git checkout, with the given patches applied in order."""
    target = root / TARGET
    target.parent.mkdir(parents=True)
    target.write_bytes(FIXTURE.read_bytes())
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    for patch in patches:
        subprocess.run(["git", "-C", str(root), "apply", str(patch)], check=True)
    return target


def _setup_snippet() -> str:
    """setup.sh's apply_patch_once and its two replay_demos lines, as setup.sh runs them."""
    setup = SETUP.read_text()
    helper = re.search(r"(?ms)^apply_patch_once\(\) \{.*?^\}$", setup)
    block = re.search(
        r"(?ms)^  # Isaac Lab 3\.0's replay_demos\.py builds a keyboard"
        r".*?isaaclab_replay_demos_keyboard_window\.patch\"$\n",
        setup,
    )
    assert helper is not None and block is not None
    return "set -euo pipefail\n" + helper[0] + "\n" + textwrap.dedent(block[0])


def _run_setup(third_party: Path) -> None:
    env = dict(os.environ, THIRD_PARTY_DIR=str(third_party), ISAACLAB_DIR="isaaclab", LOG_PREFIX="test")
    for patch in (HEADLESS, WINDOW):
        (third_party / patch.name).write_bytes(patch.read_bytes())
    subprocess.run(["bash", "-c", _setup_snippet()], env=env, check=True, capture_output=True, text=True)


def test_the_fixture_matches_the_setup_isaaclab_revision() -> None:
    pin = re.search(r'^ISAACLAB_REV="([0-9a-f]{40})"$', SETUP.read_text(), re.MULTILINE)
    assert pin is not None
    assert pin[1] == ISAACLAB_REV, "refresh the replay_demos.py fixture from the new Isaac Lab pin"


@pytest.mark.parametrize("state", ["fresh", "headless patch only", "both patches"])
def test_setup_ends_with_both_patches_from_every_checkout_state(tmp_path, state) -> None:
    """A new checkout, one set up before this fix, and a second ./setup.sh run all end in the same file."""
    expected = _checkout(tmp_path / "expected", HEADLESS, WINDOW).read_text()
    patches = {"fresh": (), "headless patch only": (HEADLESS,), "both patches": (HEADLESS, WINDOW)}[state]
    target = _checkout(tmp_path / "third_party/isaaclab", *patches)
    _run_setup(tmp_path / "third_party")
    assert target.read_text() == expected
    _run_setup(tmp_path / "third_party")  # every later run leaves it alone
    assert target.read_text() == expected


class _Window:
    def get_keyboard(self):
        return "keyboard"


class _Keyboard:
    """Se3Keyboard with a Kit window: it takes the window's keyboard and records the callbacks."""

    built = []

    def __init__(self, cfg):
        self._input = "input"
        self.callbacks = {}
        _Keyboard.built.append(self)

    def add_callback(self, key, func):
        self.callbacks[key] = func

    def __del__(self):
        self._input.upper()


class _HeadlessKeyboard(_Keyboard):
    """Se3Keyboard in a headless Kit app: its constructor stops at se3_keyboard.py:68, before it sets _input."""

    def __init__(self, cfg):
        raise AttributeError("module 'omni' has no attribute 'appwindow'")


def _keyboard_block(source: str) -> str:
    """replay_dataset's keyboard lines, from `teleop_interface = None` to the pause/resume prompt."""
    start = source.index("    teleop_interface = None\n")
    end = source.index("""print('Press "B" to pause and "N" to resume the replayed actions.')""", start)
    return textwrap.dedent(source[start : source.index("\n", end) + 1])


def _helper(source: str) -> str:
    match = re.search(r"(?ms)^def kit_keyboard_available\(\).*?(?=^\n\n)", source)
    return match[0] if match else "def kit_keyboard_available():\n    raise AssertionError('not patched')\n"


def _replay_keyboard(source: str, keyboard: type, omni: types.ModuleType, monkeypatch):
    """Run the keyboard block as replay_dataset does; return the keyboard and every error raised in a __del__."""
    unraisable = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)
    monkeypatch.setitem(sys.modules, "omni", omni)
    namespace = {"Se3Keyboard": keyboard, "Se3KeyboardCfg": dict, "play_cb": object(), "pause_cb": object()}
    exec(compile(_helper(source), "replay_demos.py", "exec"), namespace)  # noqa: S102
    exec(compile(_keyboard_block(source), "replay_demos.py", "exec"), namespace)  # noqa: S102
    gc.collect()
    return namespace["teleop_interface"], [hook.exc_value for hook in unraisable]


def test_a_headless_replay_builds_no_keyboard_and_prints_no_traceback(tmp_path, monkeypatch, capsys) -> None:
    source = _checkout(tmp_path, HEADLESS, WINDOW).read_text()
    teleop_interface, errors = _replay_keyboard(source, _HeadlessKeyboard, types.ModuleType("omni"), monkeypatch)
    assert teleop_interface is None
    assert errors == []
    assert "No keyboard input in this Kit app; replaying without pause controls." in capsys.readouterr().out


def test_with_a_kit_window_the_pause_and_resume_keys_still_work(tmp_path, monkeypatch, capsys) -> None:
    source = _checkout(tmp_path, HEADLESS, WINDOW).read_text()
    omni = types.ModuleType("omni")
    omni.appwindow = types.SimpleNamespace(get_default_app_window=_Window)
    teleop_interface, errors = _replay_keyboard(source, _Keyboard, omni, monkeypatch)
    assert isinstance(teleop_interface, _Keyboard)
    assert sorted(teleop_interface.callbacks) == ["B", "N"]
    assert errors == []
    assert 'Press "B" to pause' in capsys.readouterr().out


@pytest.mark.parametrize("appwindow", [None, types.SimpleNamespace(get_default_app_window=lambda: None)])
def test_no_window_or_no_appwindow_means_no_keyboard(tmp_path, monkeypatch, appwindow) -> None:
    source = _checkout(tmp_path, HEADLESS, WINDOW).read_text()
    omni = types.ModuleType("omni")
    if appwindow is not None:
        omni.appwindow = appwindow
    teleop_interface, errors = _replay_keyboard(source, _HeadlessKeyboard, omni, monkeypatch)
    assert teleop_interface is None
    assert errors == []
