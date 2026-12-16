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


@pytest.mark.parametrize("track_order", [False, True])
def test_episode_index_matches_native_hdf5_iteration_order(tmp_path, track_order):
    path = tmp_path / "recording.hdf5"
    with h5py.File(path, "w") as f:
        data = f.create_group("data", track_order=track_order)
        for number in [2, 0, 10, 1, 11, 3, 4, 5, 6, 7, 8, 9]:
            config = {"num_envs": 1, "env_anatomies": None, "patient_twin_manifest": None, "selection_marker": number}
            data.create_dataset(
                f"demo_{number}/initial_state/navigation/host/episode_configuration",
                data=np.frombuffer(json.dumps(config).encode(), np.uint8)[None],
            )
    with h5py.File(path) as f:
        expected = list(f["data"])
    for index, name in enumerate(expected):
        assert episode_configuration(path, index)["selection_marker"] == int(name.rsplit("_", 1)[-1])
    for index in [-1, len(expected)]:
        with pytest.raises(ValueError, match="no episode"):
            episode_configuration(path, index)


def test_sparse_episode_names_use_replay_position(tmp_path):
    path = tmp_path / "sparse.hdf5"
    with h5py.File(path, "w") as f:
        for number in [0, 10, 5]:
            config = {"num_envs": 1, "env_anatomies": None, "patient_twin_manifest": None, "selection_marker": number}
            f.create_dataset(
                f"data/demo_{number}/initial_state/navigation/host/episode_configuration",
                data=np.frombuffer(json.dumps(config).encode(), np.uint8)[None],
            )
    assert episode_configuration(path, 1)["selection_marker"] == 10


@pytest.mark.parametrize(
    "field,variable,matching,conflicting,invalid",
    [
        ("coupling_solver", "I4H_CATHETER_COUPLING", "proxy", "sequential", "bad"),
        ("coupling_iterations", "I4H_CATHETER_COUPLING_ITERATIONS", "3", "4", "nan"),
        ("coupling_relaxation", "I4H_CATHETER_COUPLING_RELAXATION", "aitken", "fixed", "bad"),
    ],
)
def test_replay_coupling_override_contract(field, variable, matching, conflicting, invalid):
    from i4h_common.navigation_replay import validate_coupling_overrides

    config = {field: int(matching) if field == "coupling_iterations" else matching}
    validate_coupling_overrides(config, {})
    validate_coupling_overrides(config, {variable: matching})
    for value in (conflicting, invalid):
        with pytest.raises(ValueError, match=variable):
            validate_coupling_overrides(config, {variable: value})


def test_recorded_termination_layout_retains_criteria_and_older_schema():
    from i4h_common.navigation_replay import configure_recorded_terminations

    success, timeout = object(), object()
    terms = {"success": success, "time_out": timeout}
    configure_recorded_terminations(terms, None)
    assert terms == {"success": success, "time_out": timeout}
    for invalid in (["unknown"], ["success", "success"], "success"):
        with pytest.raises(ValueError):
            configure_recorded_terminations(terms, invalid)
        assert terms == {"success": success, "time_out": timeout}
    configure_recorded_terminations(terms, ["success"])
    assert terms == {"success": success, "time_out": None}
