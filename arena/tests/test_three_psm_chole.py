# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Three-arm action and cavity contract checks, without a simulator."""

from types import SimpleNamespace
from unittest.mock import Mock

import torch

from i4h_arena.devices.three_psm_keyboard import ThreePSMKeyboard
from i4h_arena.scenes.three_psm_chole import without_cavity


def test_removes_all_cavity_contacts_but_preserves_other_systems():
    case = {
        "assets": {"tissue": {}, "cavity": {}, "blood": {}},
        "systems": [
            {"type": "static_contact", "mesh": "cavity", "body": "tissue"},
            {"type": "static_contact", "mesh": "cavity", "body": "blood"},
            {"type": "static_contact", "mesh": "other"},
            {"type": "tet"},
        ],
    }
    without_cavity(case)
    assert set(case["assets"]) == {"tissue", "blood"}
    assert case["systems"] == [{"type": "static_contact", "mesh": "other"}, {"type": "tet"}]


def test_keyboard_keeps_grips_and_only_selected_hook_gets_energy():
    device = object.__new__(ThreePSMKeyboard)
    device.cfg = SimpleNamespace(sim_device="cpu")
    device.selected = 2
    device.grip = [1.0, 0.0, 0.0]
    device._active = lambda key: key in {"W", "LEFT_SHIFT"}
    command = device.advance().reshape(3, 8)
    assert command.shape == (3, 8)
    assert command[0, 6] == 1 and command[2, 0] == 1 and command[2, 7] == 1
    assert torch.count_nonzero(command) == 3
    device.selected = 1
    command = device.advance().reshape(3, 8)
    assert command[1, 0] == 1 and command[2, 7] == 0


def test_keyboard_selection_grip_and_reset_callbacks(monkeypatch):
    import sys

    types = SimpleNamespace(KEY_PRESS=1, KEY_REPEAT=2, KEY_RELEASE=3)
    monkeypatch.setitem(sys.modules, "carb", SimpleNamespace(input=SimpleNamespace(KeyboardEventType=types)))
    device = object.__new__(ThreePSMKeyboard)
    called = []
    device._callbacks = {"R": lambda: called.append("reset")}
    device.reset()

    def press(key):
        device._on_event(SimpleNamespace(input=SimpleNamespace(name=key), type=types.KEY_PRESS))

    press("KEY_2")
    press("F")
    assert device.selected == 1 and device.grip == [0, 1, 0]
    press("KEY_3")
    press("V")
    assert device.grip == [0, 1, 0]
    press("R")
    assert device.selected == 0 and device.grip == [0, 0, 0] and called == ["reset"]


def test_keyboard_accepts_once_per_press_without_using_a_motion_key(monkeypatch):
    import sys

    types = SimpleNamespace(KEY_PRESS=1, KEY_REPEAT=2, KEY_RELEASE=3)
    monkeypatch.setitem(sys.modules, "carb", SimpleNamespace(input=SimpleNamespace(KeyboardEventType=types)))
    device = object.__new__(ThreePSMKeyboard)
    device.cfg = SimpleNamespace(sim_device="cpu", key_hold_ttl_s=0.5)
    device._buttons = {}
    device._callbacks = {}
    device.reset()
    accepted = []
    device.add_callback("ENTER", lambda: accepted.append(True))

    def event(key, event_type):
        device._on_event(SimpleNamespace(input=SimpleNamespace(name=key), type=event_type))

    event("A", types.KEY_PRESS)
    assert device.advance().reshape(3, 8)[0, 1] == -1
    assert accepted == []
    event("A", types.KEY_RELEASE)
    event("ENTER", types.KEY_PRESS)
    event("ENTER", types.KEY_REPEAT)
    event("ENTER", types.KEY_RELEASE)
    assert accepted == [True]
    assert torch.count_nonzero(device.advance()) == 0
    event("ENTER", types.KEY_PRESS)
    assert accepted == [True, True]


def test_keyboard_polling_failure_warns_once_and_preserves_event_timeout(monkeypatch, caplog):
    device = object.__new__(ThreePSMKeyboard)
    device.cfg = SimpleNamespace(key_hold_ttl_s=0.5)
    device._buttons = {"W": object(), "S": object()}
    device._keyboard = object()
    device._input = SimpleNamespace(get_keyboard_value=Mock(side_effect=RuntimeError("poll unavailable")))
    device._held = {"W": 10.0}
    monkeypatch.setattr("i4h_arena.devices.three_psm_keyboard.time.monotonic", lambda: 10.1)

    assert device._active("W")
    assert not device._active("S")
    assert device._active("W")
    device._input.get_keyboard_value.assert_called_once()
    assert len(caplog.records) == 1
    assert "Keyboard polling failed" in caplog.text and "0.50 s" in caplog.text
    assert "poll unavailable" in caplog.text

    monkeypatch.setattr("i4h_arena.devices.three_psm_keyboard.time.monotonic", lambda: 10.6)
    assert not device._active("W")
    assert len(caplog.records) == 1
