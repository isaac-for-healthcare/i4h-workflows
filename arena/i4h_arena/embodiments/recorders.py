# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recorder terms the i4h embodiments hand to Isaac Lab's RecorderManager.

Arena's policy runner records with them into a requested dataset, and Isaac Lab's
``record_demos.py`` records demonstrations with them.
"""

from __future__ import annotations

from typing import Any

import torch
from isaaclab.managers import RecorderTerm, RecorderTermCfg
from isaaclab.utils import configclass

from i4h_arena.tensor_utils import to_torch


def action_state_recorders(trajectory_terms: Any | None = None) -> Any:
    """Isaac Lab's action/state recorder terms, plus Arena's trajectory terms when it asked for them."""
    from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg  # noqa: PLC0415
    from isaaclab.managers.recorder_manager import RecorderManagerBaseCfg  # noqa: PLC0415
    from isaaclab_arena.utils.configclass import combine_configclass_instances  # noqa: PLC0415

    terms = ActionStateRecorderManagerCfg()
    if trajectory_terms is None:
        return terms
    return combine_configclass_instances("RecorderCfg", terms, trajectory_terms, bases=(RecorderManagerBaseCfg,))


class JointPositionRecorder(RecorderTerm):
    """``obs/joint_pos``: the robot's joint positions, where the dataset converter reads its state.

    The articulations named in ``assets`` are concatenated in order. Within one,
    joints follow ``joint_names`` when it is given, otherwise the articulation's own
    order. An embodiment whose policy observations already hold ``joint_pos``
    records it through Isaac Lab's observation term instead.
    """

    def __init__(self, cfg: "JointPositionRecorderCfg", env: Any) -> None:
        super().__init__(cfg, env)
        self._indices: list[list[int]] | None = None

    def record_pre_step(self) -> tuple[str, torch.Tensor]:
        if self._indices is None:
            self._indices = []
            for asset in self.cfg.assets:
                names = list(self._env.scene[asset].data.joint_names)
                order = self.cfg.joint_names or names
                self._indices.append([names.index(name) for name in order])
        parts = [
            to_torch(self._env.scene[asset].data.joint_pos)[:, indices]
            for asset, indices in zip(self.cfg.assets, self._indices, strict=True)
        ]
        return "obs/joint_pos", torch.cat(parts, dim=-1).clone()


@configclass
class JointPositionRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = JointPositionRecorder
    assets: tuple[str, ...] = ("robot",)
    joint_names: tuple[str, ...] = ()


@configclass
class _JointPositionTermsCfg:
    record_joint_pos: JointPositionRecorderCfg = JointPositionRecorderCfg()


def with_joint_positions(recorders: Any, *, assets: tuple[str, ...] = ("robot",), joint_names=()) -> Any:
    """``recorders`` plus ``obs/joint_pos``, for an embodiment whose observations do not record it."""
    from isaaclab.managers.recorder_manager import RecorderManagerBaseCfg  # noqa: PLC0415
    from isaaclab_arena.utils.configclass import combine_configclass_instances  # noqa: PLC0415

    terms = _JointPositionTermsCfg()
    terms.record_joint_pos.assets = tuple(assets)
    terms.record_joint_pos.joint_names = tuple(joint_names)
    return combine_configclass_instances("RecorderCfg", recorders, terms, bases=(RecorderManagerBaseCfg,))


class PhysicsBackendRecorder(RecorderTerm):
    """``physics_preset`` and ``physics_backend`` in the dataset's ``data.attrs["env_args"]``.

    Isaac Lab creates each dataset file anew, so these file-level values hold for every demo in it.
    """

    def record_post_reset(self, env_ids) -> tuple[None, None]:
        handlers = [
            handler
            for name in ("_dataset_file_handler", "_failed_episode_dataset_file_handler")
            if (handler := getattr(self._env.recorder_manager, name, None)) is not None
        ]
        for handler in handlers:
            handler.add_env_args({"physics_preset": self.cfg.preset, "physics_backend": self.cfg.backend})
        return None, None


@configclass
class PhysicsBackendRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = PhysicsBackendRecorder
    #: The ``--presets`` value the runner was started with; None for the scene's default.
    preset: str | None = None
    #: ``"newton"`` or ``"physx"``: the backend the environment was built with.
    backend: str | None = None


class CameraImageRecorder(RecorderTerm):
    """``obs/<name>``: one camera's RGB frame, read from the env's ``camera_images`` observation group.

    Isaac Lab's flat policy-observation recorder keeps only the ``policy`` group, so an embodiment
    whose cameras sit in their own group stores no frames unless it records them here. Each frame is
    the uint8 ``(H, W, 3)`` image of that step, so a demo's dataset is ``(T, H, W, 3)``.
    """

    def record_pre_step(self) -> tuple[str, torch.Tensor]:
        return f"obs/{self.cfg.name}", self._env.obs_buf["camera_images"][self.cfg.term].clone()


@configclass
class CameraImageRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = CameraImageRecorder
    name: str = ""
    """The dataset name under ``obs/``."""
    term: str = ""
    """The observation term of the ``camera_images`` group that holds the camera's image."""


def with_camera_images(recorders: Any, cameras: dict[str, str]) -> Any:
    """``recorders`` plus ``obs/<name>`` for each ``{name: observation term}`` in ``cameras``."""
    if not cameras:
        return recorders
    from isaaclab.managers.recorder_manager import RecorderManagerBaseCfg  # noqa: PLC0415
    from isaaclab_arena.utils.configclass import combine_configclass_instances, make_configclass  # noqa: PLC0415

    terms = make_configclass(
        "_CameraImageTermsCfg",
        [
            (f"record_{name}", CameraImageRecorderCfg, CameraImageRecorderCfg(name=name, term=term))
            for name, term in cameras.items()
        ],
    )()
    return combine_configclass_instances("RecorderCfg", recorders, terms, bases=(RecorderManagerBaseCfg,))
