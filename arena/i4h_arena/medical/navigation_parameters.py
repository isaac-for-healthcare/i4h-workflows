# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Episode-local numerical Model parameters, including live material edits."""

import numpy as np
from i4h_physics.storage import Owner


def destinations(scene):
    storage = getattr(scene, "storage", None)
    if storage is None:
        return {}
    result = {}
    for key, field in storage.declarations.fields.items():
        if field.owner is not Owner.MODEL or field.indexing != "world/local row" or not field.domain.custom:
            continue
        worlds = storage.declarations.rows(field.domain)[0]
        if np.any(worlds < 0):
            raise ValueError("navigation Model parameters must belong to explicit environments")
        name = storage.declarations.name(key)
        result[name] = getattr(scene.model.i4h, name), worlds
    return result


def capture(scene, world):
    return {
        name: {"dtype": str(array.numpy().dtype), "values": array.numpy()[rows == world].tolist()}
        for name, (array, rows) in destinations(scene).items()
    }


def restore(scene, parameters):
    """Apply a single reconstructed episode's Model configuration, validating all fields first."""
    arrays = destinations(scene)
    if scene.envs != 1 or set(arrays) != set(parameters):
        raise ValueError("navigation Model parameter layout differs from recorded episode")
    writes = []
    for name, (array, rows) in arrays.items():
        item = parameters[name]
        if not isinstance(item, dict) or set(item) != {"dtype", "values"}:
            raise ValueError(f"invalid navigation Model parameter: {name}")
        value = np.asarray(item["values"], dtype=item["dtype"])
        expected = array.numpy()
        if value.shape != expected.shape or value.dtype != expected.dtype or not np.isfinite(value).all():
            raise ValueError(f"navigation Model parameter shape/dtype/value mismatch: {name}")
        writes.append((array, value))
    for array, value in writes:
        array.assign(value)
