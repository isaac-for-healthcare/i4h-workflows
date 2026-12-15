# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json

import h5py
import pytest

from i4h_common.catheter_backend import CONTINUATION_SCHEMA, recording_provenance, resolve_backend


def recording(tmp_path, native):
    path = tmp_path / "demos.hdf5"
    with h5py.File(path, "w") as file:
        file.create_group("data").attrs["env_args"] = json.dumps(native)
    return path


def test_a_fresh_run_defaults_to_the_numerical_solver():
    assert resolve_backend(scene="endoluminal_navigation") == "numerical"
    with pytest.raises(ValueError, match="retired"):
        resolve_backend("legacy", scene="endoluminal_navigation")


def test_the_mounted_arm_defaults_to_the_numerical_solver():
    assert resolve_backend(scene="endoluminal_navigation_arm") == "numerical"
    assert resolve_backend("numerical", scene="endoluminal_navigation_arm") == "numerical"


@pytest.mark.parametrize("backend", ["numerical", "legacy"])
def test_replay_selects_backend_and_rejects_explicit_mismatch(tmp_path, backend):
    path = recording(
        tmp_path,
        dict(
            catheter_backend=backend,
            numerical_sim_revision="abc",
            workflows_source_sha256="a" * 64,
            continuation_schema_version=CONTINUATION_SCHEMA,
        ),
    )
    if backend == "legacy":
        with pytest.raises(ValueError, match="retired"):
            resolve_backend(recording=path, scene="endoluminal_navigation")
    else:
        assert resolve_backend(recording=path, scene="endoluminal_navigation") == "numerical"
        with pytest.raises(ValueError, match="retired"):
            resolve_backend("legacy", path, scene="endoluminal_navigation")


def test_old_recording_requires_its_original_release(tmp_path):
    path = recording(tmp_path, {})
    for requested in (None, "numerical", "legacy"):
        with pytest.raises(ValueError, match="original compatible release"):
            resolve_backend(requested, path, scene="endoluminal_navigation")


def test_conflicting_sidecar_is_rejected(tmp_path):
    path = recording(tmp_path, {"catheter_backend": "numerical"})
    (tmp_path / "run.json").write_text(json.dumps({"catheter_backend": "legacy"}))
    with pytest.raises(ValueError, match="conflicting"):
        recording_provenance(path)


@pytest.mark.parametrize("requested", [None, "legacy", "numerical"])
def test_invalid_scene_rejected_even_for_explicit_backend_or_replay(tmp_path, requested):
    for path in (None, recording(tmp_path, {"catheter_backend": "legacy"})):
        with pytest.raises(ValueError, match="unknown navigation scene") as error:
            resolve_backend(requested, path, scene="not_a_scene")
        assert "endoluminal_navigation_arm" in str(error.value)
        assert "endoluminal_navigation" in str(error.value)


def test_null_optional_patient_lists_are_absent(tmp_path):
    path = recording(
        tmp_path, dict(patient_twins=None, patient_twin_sha256s=None, patient_twin="twin", patient_twin_sha256="abc")
    )
    (tmp_path / "run.json").write_text(json.dumps(dict(patient_twin="twin", patient_twin_sha256="abc")))
    assert recording_provenance(path) == dict(patient_twin="twin", patient_twin_sha256="abc")


def test_old_numerical_recording_cannot_take_source_identity_from_a_sidecar(tmp_path):
    path = recording(
        tmp_path,
        dict(
            catheter_backend="numerical",
            numerical_sim_revision="same-physics",
            continuation_schema_version=CONTINUATION_SCHEMA,
        ),
    )
    (tmp_path / "run.json").write_text(json.dumps({"workflows_source_sha256": "a" * 64}))
    with pytest.raises(ValueError, match="original compatible release"):
        resolve_backend(recording=path, scene="endoluminal_navigation")
