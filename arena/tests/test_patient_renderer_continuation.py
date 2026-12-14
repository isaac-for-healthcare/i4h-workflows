# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selected episode history restores real cinematic output without rewinding peers."""

from types import SimpleNamespace

import numpy as np
import torch

from i4h_arena.medical.fluoroscopy_continuation import arrays, restore
from i4h_arena.medical.fluoroscopy_display import CinematicStyle


def test_selected_patient_restores_cine_rng_and_pan_without_touching_peers():
    class Renderer:
        def __init__(self, seed):
            self.cine = CinematicStyle(height=8, width=8, device=torch.device("cpu"), seed=seed)

        def continuation_arrays(self, count):
            return self.cine.continuation_arrays(count)

        def sync_display_state(self):
            pass

    renderers = [Renderer(42), Renderer(71)]
    members = [SimpleNamespace(_pan_m=np.array([0.1, 0.2, 0.3])), SimpleNamespace(_pan_m=np.array([0.4, 0.5, 0.6]))]
    groups = [np.array([0, 2]), np.array([1])]
    sensor = SimpleNamespace(
        patient_groups=[(None, group) for group in groups],
        _group_env_ids=groups,
        _patient_renderers=renderers,
        _carm_provider=SimpleNamespace(_providers=members, _env_ids=groups),
        _slang_renderers=lambda: renderers,
    )
    frames = [torch.full((2, 8, 8), 0.5), torch.full((1, 8, 8), 0.7)]
    for renderer, frame in zip(renderers, frames):
        renderer.cine(frame, key="drr")
    saved = {name: value[[1]].copy() for name, value in arrays(sensor, 3).items()}
    expected = renderers[1].cine(frames[1], key="drr").clone()
    renderers[0].cine(frames[0], key="drr")
    members[1]._pan_m[1] = 9
    before = arrays(sensor, 3)
    restore(sensor, 3, saved, np.array([1]))
    after = arrays(sensor, 3)
    for name in before:
        np.testing.assert_array_equal(after[name][[0, 2]], before[name][[0, 2]])
    assert members[1]._pan_m[1] == 0.5
    torch.testing.assert_close(renderers[1].cine(frames[1], key="drr"), expected, rtol=0, atol=0)


def test_sensor_configuration_restores_render_settings_and_preserves_wiring():
    from i4h_arena.medical.fluoroscopy_continuation import configuration, restore_configuration
    from i4h_arena.sensors.fluoroscopy import FluoroscopySensorCfg

    recorded = FluoroscopySensorCfg(
        prim_path="/recorded/Fluoroscopy",
        backend="slang",
        vessel_contrast=True,
        dsa=False,
        dsa_gamma=1.4,
        width=96,
        height=64,
        hardware_sampling=True,
        patient_twin_manifest=["a", "b"],
        slang_device_type="cuda",
    )
    saved = configuration(recorded)
    reconstructed = FluoroscopySensorCfg(
        prim_path="/solo/Fluoroscopy", patient_twin_manifest="a", slang_device_type="vulkan"
    )
    restore_configuration(reconstructed, saved)
    assert configuration(reconstructed) == saved
    assert reconstructed.prim_path == "/solo/Fluoroscopy"
    assert reconstructed.patient_twin_manifest == "a"
    assert reconstructed.slang_device_type == "vulkan"
    before = configuration(reconstructed)
    import pytest

    with pytest.raises(ValueError, match="supported configuration fields"):
        restore_configuration(reconstructed, {**saved, "class_type": "untrusted.import"})
    assert configuration(reconstructed) == before
    with pytest.raises((TypeError, ValueError)):
        restore_configuration(reconstructed, {**saved, "width": "bad width"})
    assert configuration(reconstructed) == before
