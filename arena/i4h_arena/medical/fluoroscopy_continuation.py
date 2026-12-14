# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gather/scatter patient-local renderer histories as independent episode rows."""

import numpy as np
import torch


def destinations(sensor, envs):
    result = []
    groups = getattr(sensor, "patient_groups", ())
    if groups:
        if not sensor._patient_renderers:
            sensor._ensure_patient_renderers(sensor._carm_provider.snapshot(envs))
        renderers = zip(sensor._patient_renderers, sensor._group_env_ids)
    else:
        sensor._ensure_renderer()
        renderers = [(sensor._renderer, np.arange(envs))]
    for renderer, ids in renderers:
        ids = np.asarray(ids, dtype=np.int64)
        for name, value in renderer.continuation_arrays(len(ids)).items():
            result.append((f"fluoroscopy_renderer_{name}", ids, value))
    provider = sensor._carm_provider
    providers = (
        zip(provider._providers, provider._env_ids)
        if hasattr(provider, "_providers")
        else [(provider, np.arange(envs))]
    )
    for member, ids in providers:
        if hasattr(member, "_pan_m"):
            if member._pan_m is None:
                member._pan_m = np.zeros(envs, np.float64)
            # C-arm member providers track global rows, whereas renderers use local rows.
            result.append(("carm_pan", np.asarray(ids), member._pan_m, True))
    return result


def arrays(sensor, envs):
    result, coverage = {}, {}
    for entry in destinations(sensor, envs):
        name, ids, value = entry[:3]
        value = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
        if name not in result:
            result[name] = np.empty((envs, *value.shape[1:]), dtype=value.dtype)
            coverage[name] = np.zeros(envs, bool)
        result[name][ids] = value[ids] if len(entry) == 4 else value
        coverage[name][ids] = True
    if any(not covered.all() for covered in coverage.values()):
        raise ValueError("patient renderer continuation does not cover every environment")
    return result


def restore(sensor, envs, source, ids):
    for entry in destinations(sensor, envs):
        name, group, value = entry[:3]
        for row, world in enumerate(ids):
            local = np.flatnonzero(group == world)
            if not len(local):
                continue
            target = int(world) if len(entry) == 4 else int(local[0])
            if isinstance(value, torch.Tensor):
                value[target] = torch.as_tensor(source[name][row], device=value.device)
            else:
                value[target] = source[name][row]
    for renderer in sensor._slang_renderers():
        renderer.sync_display_state()
