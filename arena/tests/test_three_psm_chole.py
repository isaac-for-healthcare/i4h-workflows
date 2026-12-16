# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Three-arm action and cavity contract checks, without a simulator."""

from types import SimpleNamespace
from unittest.mock import Mock

import torch

from i4h_arena.devices.three_psm_keyboard import ThreePSMKeyboard


def test_arena_preserves_authored_cavity_and_contacts(monkeypatch):
    import pxr

    # Arena imports the Kit-only PhysX schema even for Newton scenes.
    monkeypatch.setattr(pxr, "PhysxSchema", Mock(), raising=False)
    from i4h_arena.envcfg import three_psm_chole

    contacts = [
        {"type": "static_contact", "mesh": "cavity", "body": "tissue", "parts": ["liver", "fat", "gallbladder"]},
        {"type": "static_contact", "mesh": "cavity", "body": "blood"},
        {"type": "static_contact", "mesh": "cavity", "body": "bile"},
    ]
    case = {"assets": {"cavity": {"type": "static_mesh"}}, "systems": contacts.copy()}

    def configuration(options):
        assert options["cavity_contact"] and options["fluids"]
        authored = Mock()
        authored.sim.physics.solver_cfg.case = case
        return authored, case

    monkeypatch.setattr(three_psm_chole, "configuration", configuration)
    cfg = three_psm_chole.make_environment().env_cfg_callback(SimpleNamespace())
    result = cfg.sim.physics.solver_cfg.case
    assert result["assets"]["cavity"]["type"] == "static_mesh"
    assert result["systems"] == contacts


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


def test_keyboard_panel_shares_selection_grip_and_camera():
    import numpy as np

    from i4h_arena.devices.three_psm_panel import ThreePSMPanel, show_anatomy

    device = object.__new__(ThreePSMKeyboard)
    device.cfg = SimpleNamespace(sim_device="cpu")
    device.reset()
    device._active = lambda key: key == "W"
    panel = object.__new__(ThreePSMPanel)
    panel.device = device
    panel.view = SimpleNamespace(action=np.zeros((3, 8), dtype=np.float32))
    panel.selection = Mock()
    panel.window = Mock()
    device.panel = panel
    panel.select(1)
    panel.motion(0, 1)
    panel.grip(1)
    command = device.advance().reshape(3, 8)
    assert command[1, 0] == 1 and command[1, 6] == 1
    device._press("3")
    assert not panel.view.action.any()
    panel.motion(7, 1)
    assert device.advance()[23] == 1
    panel.stop()
    assert device.advance()[23] == 0
    panel.overview()
    assert panel.view.camera_pending and panel.view.camera_offset == (0.9, -1.2, 0.7)
    panel.view.visualizer = Mock()
    show_anatomy(panel.view)
    assert not panel.view.camera_pending
    panel.view.visualizer.set_camera_view.assert_called_once_with(
        (-0.00666, -0.26302, 0.26616), (-0.01741, 0.0, 0.24961)
    )
    device.close()


def test_steel_overrides_tip_material_and_smooths_only_shaft_sides():
    import numpy as np
    from pxr import Usd, UsdGeom, UsdShade

    from i4h_arena.assets.three_psm_chole import apply_instrument_steel

    stage = Usd.Stage.CreateInMemory()
    tip = UsdGeom.Mesh.Define(stage, "/View/tools/arm0/jaw")
    original = UsdShade.Material.Define(stage, "/Original")
    UsdShade.MaterialBindingAPI.Apply(tip.GetPrim()).Bind(original)
    shaft = UsdGeom.Mesh.Define(stage, "/World/envs/env_0/PSM_left/psm_main_insertion_link_3/visuals_xform/visuals")
    points = [(1, 0, 0), (0, 1, 0), (-1, 0, 0), (1, 0, 1), (0, 1, 1), (-1, 0, 1)]
    shaft.CreatePointsAttr(points)
    shaft.CreateFaceVertexCountsAttr([3, 3, 3])
    shaft.CreateFaceVertexIndicesAttr([0, 1, 3, 1, 4, 3, 3, 4, 5])
    shaft.CreateNormalsAttr([(0.707, 0.707, 0)] * 6 + [(0, 0, 1)] * 3)
    shaft.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    apply_instrument_steel(SimpleNamespace(usd_stage=stage, root="/View"), ["left"])
    for mesh in (tip, shaft):
        material = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()[0]
        shader = material.ComputeSurfaceSource()[0]
        assert shader.GetInput("metallic").Get() == 1
        assert 0 < shader.GetInput("roughness").Get() < 0.4
    normals = np.asarray(shaft.GetNormalsAttr().Get())
    np.testing.assert_allclose(normals[6:], [(0, 0, 1)] * 3)
    np.testing.assert_allclose(normals[1], normals[3])
    assert not np.allclose(normals[0], normals[1])
    np.testing.assert_allclose(shaft.GetPointsAttr().Get(), points)
