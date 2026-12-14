# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selected mixed-patient replay discovers only the selected episode's anatomy."""

import hashlib
import json

import h5py
import numpy as np
import pytest

from i4h_common.navigation_replay import episode_configuration


def test_selected_mixed_episode_does_not_require_other_patients(tmp_path):
    path = tmp_path / "recording.hdf5"
    selected = tmp_path / "patient-b.yaml"
    selected.write_text("patient b")
    with h5py.File(path, "w") as handle:
        for index, patient in enumerate(("missing/patient-a.yaml", str(selected))):
            config = dict(
                num_envs=1,
                env_anatomies=None,
                patient_twin_manifest=patient,
                lumen_padding=[8, 7, 5],
                patient_twin_sha256=hashlib.sha256(b"patient b").hexdigest(),
            )
            encoded = json.dumps(config).encode()
            handle.create_dataset(
                f"data/demo_{index}/initial_state/navigation/host/episode_configuration",
                data=np.frombuffer(encoded, np.uint8)[None],
            )
    assert episode_configuration(path, 1)["patient_twin_manifest"] == str(selected)
    with pytest.raises(ValueError, match="select one with --episode"):
        episode_configuration(path)
    with pytest.raises(ValueError, match="no episode"):
        episode_configuration(path, 2)
    selected.write_text("changed anatomy")
    with pytest.raises(ValueError, match="anatomy differs"):
        episode_configuration(path, 1)


def test_old_recording_gets_an_actionable_compatibility_message(tmp_path):
    path = tmp_path / "old.hdf5"
    with h5py.File(path, "w") as handle:
        handle.create_group("data/demo_0")
    with pytest.raises(ValueError, match="original release"):
        episode_configuration(path, 0)
