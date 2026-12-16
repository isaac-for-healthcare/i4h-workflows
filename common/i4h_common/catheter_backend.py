# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dependency-light navigation backend selection and recording provenance."""

from __future__ import annotations

import json
from pathlib import Path

CONTINUATION_SCHEMA = 2
PROVENANCE_KEYS = (
    "catheter_backend",
    "numerical_sim_revision",
    "workflows_source_sha256",
    "fluoro_hardware_sampling",
    "continuation_schema_version",
    "patient_twin",
    "patient_twin_sha256",
    "patient_twins",
    "patient_twin_sha256s",
    "fluoro_device",
    "fluoro_resolution",
    "termination_terms",
)


def recording_provenance(path):
    import h5py

    path = Path(path)
    native = {}
    if path.is_file():
        with h5py.File(path, "r") as handle:
            native = json.loads(handle["data"].attrs.get("env_args", "{}"))
    sidecar = path.parent / "run.json"
    external = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
    # Optional per-environment lists were emitted as null by older single-twin writers.
    for metadata in (native, external):
        for key in ("patient_twins", "patient_twin_sha256s"):
            if metadata.get(key) is None:
                metadata.pop(key, None)
    for key in PROVENANCE_KEYS:
        if key in native and key in external and native[key] != external[key]:
            raise ValueError(f"conflicting recording provenance: {key}")
    return {
        key: (
            native.get(key)
            if key == "workflows_source_sha256" and path.is_file()
            else native.get(key, external.get(key))
        )
        for key in PROVENANCE_KEYS
        if key in native or key in external
    }


#: Fresh navigation and compatible schema-2 replay use the maintained numerical solver.
DEFAULT_BACKENDS = {"endoluminal_navigation": "numerical", "endoluminal_navigation_arm": "numerical"}


BACKENDS = ("numerical", "legacy")


def backend_help():
    defaults = "; ".join(f"{scene}: {backend}" for scene, backend in DEFAULT_BACKENDS.items())
    return f"Catheter solver (fresh defaults: {defaults}; replay uses the recorded solver)."


def backend_argument(value):
    """Reject retired direct-launch flags while parsing, before AppLauncher."""
    import argparse

    try:
        return resolve_backend(value, scene="endoluminal_navigation")
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def resolve_backend(requested=None, recording=None, *, scene):
    retired = (
        "The legacy catheter solver is retired. Replay legacy or metadata-less recordings with their "
        "original compatible release; the last supported reference is Workflows c9d00786 "
        "with its pinned physics v0.10.0-rc5. Offline dataset reading and conversion remain supported."
    )
    if scene not in DEFAULT_BACKENDS:
        raise ValueError(f"unknown navigation scene {scene!r}; expected one of {', '.join(DEFAULT_BACKENDS)}")
    if requested == "legacy":
        raise ValueError(retired)
    if requested is not None and requested not in BACKENDS:
        raise ValueError(f"unknown catheter backend {requested!r}")
    if recording is None:
        return requested or DEFAULT_BACKENDS[scene]
    metadata = recording_provenance(recording)
    recorded = metadata.get("catheter_backend")
    if recorded in (None, "legacy"):
        raise ValueError(retired)
    if recorded not in BACKENDS:
        raise ValueError(f"unknown recorded catheter backend {recorded!r}")
    if requested is not None and requested != recorded:
        raise ValueError(
            f"requested catheter backend {requested} differs from recording backend {recorded}; "
            f"replay with --catheter-backend {recorded} (or omit the override)"
        )
    if recorded == "numerical" and (
        metadata.get("continuation_schema_version") != CONTINUATION_SCHEMA
        or not metadata.get("numerical_sim_revision")
        or not isinstance(metadata.get("workflows_source_sha256"), str)
        or len(metadata["workflows_source_sha256"]) != 64
    ):
        raise ValueError(
            "numerical recording has unsupported or incomplete continuation provenance; "
            "use its original compatible release"
        )
    return recorded
