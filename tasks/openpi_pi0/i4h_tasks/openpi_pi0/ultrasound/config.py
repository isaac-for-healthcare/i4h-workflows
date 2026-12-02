# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""openpi training-config registration for the ultrasound liver-scan PI0 model.

The dataset and model layout remains compatible with the released checkpoints.
"""

from __future__ import annotations

import dataclasses

from openpi.models.pi0 import Pi0Config
from openpi.shared import download
from openpi.training.config import DataConfig, TrainConfig
from openpi.training.weight_loaders import CheckpointWeightLoader

from i4h_tasks.openpi_pi0.ultrasound.utils import LeRobotDataConfig

_CONFIG_REGISTRY: dict = {}


@dataclasses.dataclass(frozen=True)
class PublicCheckpointWeightLoader(CheckpointWeightLoader):
    """openpi's ``CheckpointWeightLoader`` for a checkpoint in a public GCS bucket (NVBug 7049365).

    openpi's public assets moved from the S3 bucket ``openpi-assets``, which no longer exists, to
    the GCS bucket of the same name. The pinned openpi looks up the host's Google credentials
    before reading a ``gs://`` path; this downloads it anonymously, as openpi reads its other
    public buckets, into the same cache, where the parent's ``load`` then finds it.

    openpi's ``gs://`` download does not report a failed transfer and caches what arrived. If the
    first download fails or is interrupted, delete
    ``${OPENPI_DATA_HOME:-~/.cache/openpi}/openpi-assets/checkpoints/pi0_base/params*`` and rerun.
    """

    def load(self, params):
        download.maybe_download(self.params_path, gs={"token": "anon"})
        return super().load(params)


def register_config(name: str):
    def _register(config_fn):
        _CONFIG_REGISTRY[name] = config_fn
        return config_fn

    return _register


def get_config(name: str, repo_id: str, exp_name: str | None = None) -> TrainConfig:
    if name not in _CONFIG_REGISTRY:
        raise ValueError(f"Config '{name}' not found. Available: {list(_CONFIG_REGISTRY.keys())}")
    return _CONFIG_REGISTRY[name](repo_id, exp_name)


@register_config("robotic_ultrasound")
def _robotic_ultrasound(repo_id: str, exp_name: str | None) -> TrainConfig:
    return TrainConfig(
        name="robotic_ultrasound",
        model=Pi0Config(),
        data=LeRobotDataConfig(
            repo_id=repo_id,
            base_config=DataConfig(
                local_files_only=True,
                prompt_from_task=True,
                # Workflow LeRobot converter writes the action sequence under "action"
                # (singular), not openpi's legacy default "actions".
                action_sequence_keys=("action",),
            ),
        ),
        weight_loader=PublicCheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=30_000,
        resume=True,
        exp_name=exp_name,
    )
