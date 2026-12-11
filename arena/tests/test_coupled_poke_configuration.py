# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned Arena builder/recorder integration; run inside the Kit environment."""

import os
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("I4H_COUPLED_POKE_KIT_TESTS") != "1",
    reason="Run arena/scripts/check_coupled_poke_configuration.py to start Kit before these integration checks",
)


@pytest.mark.parametrize("profile", ["block", "chole"])
@pytest.mark.parametrize("cameras", [False, True])
def test_final_arena_config_preserves_camera_and_action_state_recorders(profile, cameras, tmp_path):
    import gymnasium as gym
    import torch
    from isaaclab.envs.mdp.recorders.recorders import InitialStateRecorder, PreStepActionsRecorder
    from isaaclab.managers.recorder_manager import RecorderTermCfg
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.video.camera_observation_video_recorder import CameraObsVideoRecorder

    from i4h_arena.envcfg.coupled_poke import CoupledPokeBuilder, PokeDisplaySync, make_environment

    environment = make_environment("coupled_poke", profile, enable_cameras=cameras)
    builder = CoupledPokeBuilder(
        environment,
        ArenaEnvBuilderCfg(
            num_envs=2,
            solve_relations=False,
            presets="newton",
            record_trajectories=False,
            recorder_dataset_filename="requested",
            recorder_dataset_export_dir_path=str(tmp_path),
        ),
    )
    cfg, _ = builder.build_env_cfg()
    assert cfg.profile == profile
    assert cfg.recorders.dataset_filename == "requested"
    assert cfg.recorders.dataset_export_dir_path == str(tmp_path)
    terms = [term for term in vars(cfg.recorders).values() if isinstance(term, RecorderTermCfg)]
    names = {
        term.class_type.rsplit(":", 1)[-1] if isinstance(term.class_type, str) else term.class_type.__name__
        for term in terms
    }
    assert {"InitialStateRecorder", "PreStepActionsRecorder", PokeDisplaySync.__name__} <= names

    action = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    state = torch.arange(16).reshape(2, 8)
    env = SimpleNamespace(
        action_manager=SimpleNamespace(action=action),
        scene=SimpleNamespace(get_state=lambda **kwargs: {"robot": {"joint_pos": state}}),
    )
    action_term = next(term for term in terms if "PreStepActionsRecorder" in str(term.class_type))
    state_term = next(term for term in terms if "InitialStateRecorder" in str(term.class_type))
    key, values = PreStepActionsRecorder(action_term, env).record_pre_step()
    assert key == "actions"
    torch.testing.assert_close(values, action)
    key, values = InitialStateRecorder(state_term, env).record_post_reset([1])
    assert key == "initial_state"
    torch.testing.assert_close(values["robot"]["joint_pos"], state[[1]])

    if cameras:

        class CameraEnv(gym.Env):
            metadata = {"render_fps": 30}

        camera_env = CameraEnv()
        camera_env.cfg = cfg
        wrapper = CameraObsVideoRecorder(camera_env, str(tmp_path / "video"))
        assert wrapper._rgb_camera_observation_names
        wrapper.close()
