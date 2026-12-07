# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the physics preset and backend a run records (NVBug 7035867)."""

from __future__ import annotations

import json
from argparse import Namespace
from types import SimpleNamespace

from isaaclab_arena.utils.physics_backend import PhysicsBackend

from i4h_arena.physics_provenance import physics_backend_of, requested_preset, update_run_metadata


class NewtonCfg:
    """Stands in for isaaclab_newton's class, matched by name."""


class PhysxCfg:
    """Stands in for isaaclab_physx's class, matched by name."""


class TunedNewtonCfg(NewtonCfg):
    pass


def _env_cfg(physics) -> SimpleNamespace:
    return SimpleNamespace(sim=SimpleNamespace(physics=physics))


def test_the_requested_preset_is_a_plain_string() -> None:
    preset = requested_preset(Namespace(presets=PhysicsBackend.NEWTON))
    assert preset == "newton"
    assert type(preset) is str
    assert requested_preset(Namespace(presets="physx")) == "physx"
    assert requested_preset(Namespace(presets=None)) is None
    assert requested_preset(Namespace()) is None


def test_the_backend_is_the_physics_class_the_environment_builds_with() -> None:
    assert physics_backend_of(_env_cfg(NewtonCfg())) == "newton"
    assert physics_backend_of(_env_cfg(TunedNewtonCfg())) == "newton"
    assert physics_backend_of(_env_cfg(PhysxCfg())) == "physx"
    assert physics_backend_of(_env_cfg(object())) is None
    assert physics_backend_of(_env_cfg(None)) is None
    assert physics_backend_of(SimpleNamespace(sim=SimpleNamespace())) is None
    assert physics_backend_of(SimpleNamespace()) is None


def test_the_real_physics_classes_are_recognised() -> None:
    from isaaclab_newton.physics import NewtonCfg as RealNewtonCfg
    from isaaclab_physx.physics import PhysxCfg as RealPhysxCfg

    assert physics_backend_of(_env_cfg(RealNewtonCfg())) == "newton"
    assert physics_backend_of(_env_cfg(RealPhysxCfg())) == "physx"


def test_run_metadata_is_added_to_only_where_the_launcher_wrote_it(tmp_path) -> None:
    missing = tmp_path / "direct" / "run.json"
    update_run_metadata(missing, physics_backend="newton")
    assert not missing.parent.exists()

    sidecar = tmp_path / "run.json"
    sidecar.write_text(json.dumps({"fluoro_device": "cuda", "physics_preset": "newton"}))
    update_run_metadata(sidecar, physics_preset="newton", physics_backend="newton")
    assert json.loads(sidecar.read_text()) == {
        "fluoro_device": "cuda",
        "physics_preset": "newton",
        "physics_backend": "newton",
    }
    assert sidecar.read_text().endswith("}\n")
    assert sorted(path.name for path in tmp_path.iterdir()) == [".run-metadata.lock", "run.json"]


def test_physics_backend_recorder_writes_env_args() -> None:
    from i4h_arena.embodiments.recorders import PhysicsBackendRecorder, PhysicsBackendRecorderCfg

    succeeded, failed = [], []
    recorder = object.__new__(PhysicsBackendRecorder)
    recorder.cfg = PhysicsBackendRecorderCfg(preset="newton", backend="newton")
    recorder._env = SimpleNamespace(
        recorder_manager=SimpleNamespace(
            _dataset_file_handler=SimpleNamespace(add_env_args=succeeded.append),
            _failed_episode_dataset_file_handler=SimpleNamespace(add_env_args=failed.append),
        )
    )
    assert recorder.record_post_reset([0]) == (None, None)
    assert succeeded == failed == [{"physics_preset": "newton", "physics_backend": "newton"}]

    recorder._env = SimpleNamespace(
        recorder_manager=SimpleNamespace(_dataset_file_handler=None, _failed_episode_dataset_file_handler=None)
    )
    assert recorder.record_post_reset([0]) == (None, None)
    assert len(succeeded) == 1
