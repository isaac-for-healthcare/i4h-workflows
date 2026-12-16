# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qualification input cannot accept unsuccessful demonstrations or run forever."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "navigation_qualification_device", Path(__file__).parents[1] / "scripts/navigation_qualification_device.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_scripted_input_replays_resets_and_fails_on_exhaustion(tmp_path, monkeypatch):
    path = tmp_path / "actions.npy"
    actions = np.array([[0.009, 0, 0, 0], [0, 0.1, 0, 0]], np.float32)
    np.save(path, actions)
    monkeypatch.setenv("I4H_QUALIFICATION_ACTIONS", str(path))
    device = module.ScriptedNavigationDevice(SimpleNamespace(sim_device="cpu"))
    starts = []
    device.add_callback("START", lambda: starts.append(True))
    for value in actions:
        np.testing.assert_array_equal(device.advance().numpy(), value)
    with pytest.raises(RuntimeError, match="exhausted"):
        device.advance()
    device.reset()
    np.testing.assert_array_equal(device.advance().numpy(), actions[0])
    assert len(starts) == 2
