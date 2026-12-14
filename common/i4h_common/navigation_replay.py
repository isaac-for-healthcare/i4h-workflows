# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read an episode's numerical configuration before constructing the simulator."""

import hashlib
import json
from pathlib import Path

import numpy as np


def episode_configuration(path, episode=None):
    import h5py

    with h5py.File(path, "r") as handle:
        # Match HDF5DatasetFileHandler.get_episode_names(): replay indexes the
        # group's own iteration order, including tracked-order and sparse IDs.
        demos = list(handle["data"])
        if not demos:
            raise ValueError("navigation recording contains no episodes")
        if episode is not None and not 0 <= episode < len(demos):
            raise ValueError(f"navigation recording has no episode {episode}")
        selected = demos[episode] if episode is not None else demos[0]
        configurations = {}
        for name in [selected] if episode is not None else demos:
            field = handle["data"][name].get("initial_state/navigation/host/episode_configuration")
            if field is None:
                raise ValueError("navigation recording lacks schema-2 episode configuration; use its original release")
            value = np.asarray(field)
            if value.dtype != np.uint8 or value.ndim != 2 or len(value) != 1:
                raise ValueError("navigation episode configuration has invalid shape/dtype")
            try:
                config = json.loads(value[0].tobytes().split(b"\0", 1)[0])
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError("invalid navigation episode configuration") from error
            if not isinstance(config, dict) or config.get("num_envs") != 1 or config.get("env_anatomies") is not None:
                raise ValueError("navigation replay needs an independent single-episode configuration")
            configurations[name] = config
        if any(config != configurations[selected] for config in configurations.values()):
            raise ValueError(
                "navigation recording contains different patients/configurations; select one with --episode N"
            )
        config = configurations[selected]
        patient = config.get("patient_twin_manifest")
        if patient:
            expected = config.get("patient_twin_sha256")
            if not expected or hashlib.sha256(Path(patient).read_bytes()).hexdigest() != expected:
                raise ValueError(
                    "replay patient anatomy differs from selected episode; restore its original patient bundle"
                )
        return config
