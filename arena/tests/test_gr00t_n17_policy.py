# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the GR00T N1.7 remote policy's requests and chunk replay."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from i4h_arena.policies import gr00t_n17
from i4h_common.config import get_robot_config
from i4h_common.joint_utils import isaaclab_rad_to_lerobot


class _Server:
    """Answers like GR00T 1.7's server: the home pose, in LeRobot units, for 16 steps."""

    def __init__(self, home_lerobot: np.ndarray) -> None:
        self.home = home_lerobot
        self.requests: list[dict] = []

    def __call__(self, host: str, port: int) -> _Server:
        return self

    def get_modality_config(self) -> dict:
        return {"language": SimpleNamespace(modality_keys=["annotation.human.task_description"])}

    def get_action(self, observation: dict) -> tuple[dict, dict]:
        self.requests.append(observation)
        arm = np.broadcast_to(self.home[:5], (1, 16, 5)).copy()
        return {"single_arm": arm, "gripper": np.full((1, 16, 1), self.home[5])}, {}


def test_so101_requests_are_nested_in_lerobot_units_and_actions_come_back_in_radians(monkeypatch) -> None:
    robot = get_robot_config("so101")
    home = np.asarray(robot.home_joint_pos_rad)
    server = _Server(
        isaaclab_rad_to_lerobot(home, robot.isaaclab_joint_pos_limit_range, robot.lerobot_joint_pos_limit_range)
    )
    monkeypatch.setattr(gr00t_n17, "PolicyClient", server)
    policy = gr00t_n17.Gr00tN17RemotePolicy(gr00t_n17.Gr00tN17RemotePolicyCfg())
    policy.set_task_description("Grip the scissors and put it into the tray")
    observation = {
        "policy": {
            "joint_pos": torch.from_numpy(home).float().unsqueeze(0),
            "room": torch.zeros(1, 480, 640, 3, dtype=torch.uint8),
            "wrist": torch.zeros(1, 480, 640, 3, dtype=torch.uint8),
        }
    }
    env = SimpleNamespace(
        unwrapped=SimpleNamespace(num_envs=1, action_manager=SimpleNamespace(total_action_dim=6), device="cpu")
    )

    actions = [policy.get_action(env, observation) for _ in range(17)]

    first = server.requests[0]
    assert first["video"]["room"].shape == (1, 1, 480, 640, 3)
    assert first["state"]["single_arm"].shape == (1, 1, 5)
    assert first["state"]["gripper"].dtype == np.float32
    assert first["language"] == {"annotation.human.task_description": [["Grip the scissors and put it into the tray"]]}
    # One request per 16 executed actions, each back in Isaac Lab radians.
    assert len(server.requests) == 2
    assert torch.allclose(actions[0][0], torch.from_numpy(home).float(), atol=1e-5)


def test_catheter_requests_carry_the_drive_target_and_route_groups(monkeypatch) -> None:
    requests: list[dict] = []

    class Server:
        def __init__(self, host: str, port: int) -> None:
            pass

        def get_modality_config(self) -> dict:
            return {"language": SimpleNamespace(modality_keys=["annotation.human.task_description"])}

        def get_action(self, observation: dict) -> tuple[dict, dict]:
            requests.append(observation)
            return {"catheter": np.full((1, 16, 3), 0.01), "carm": np.full((1, 16, 1), -0.2)}, {}

    monkeypatch.setattr(gr00t_n17, "PolicyClient", Server)
    policy = gr00t_n17.Gr00tN17RemotePolicy(gr00t_n17.Gr00tN17RemotePolicyCfg(embodiment="catheter"))
    policy.set_task_description("Steer the catheter along the vessel and stop at the target branch")
    observation = {
        "policy": {
            "drive_state": torch.tensor([[0.1, 0.2, 0.3, 0.4]]),
            "target_offset": torch.tensor([[0.5, 0.6, 0.7]]),
            "route_state": torch.tensor([[0.8, 0.9]]),
            "fluoroscopy_rgb": torch.zeros(1, 1024, 1024, 3, dtype=torch.uint8),
        }
    }
    env = SimpleNamespace(
        unwrapped=SimpleNamespace(num_envs=1, action_manager=SimpleNamespace(total_action_dim=4), device="cpu")
    )

    action = policy.get_action(env, observation)

    state = requests[0]["state"]
    assert state["catheter"].flatten().tolist() == pytest.approx([0.1, 0.2, 0.3])
    assert state["carm"].flatten().tolist() == pytest.approx([0.4])
    assert state["target"].flatten().tolist() == pytest.approx([0.5, 0.6, 0.7])
    assert state["route"].flatten().tolist() == pytest.approx([0.8, 0.9])
    # Box-averaged to the 256 px the recordings, and so the checkpoint, were made at.
    assert requests[0]["video"]["fluoroscopy"].shape == (1, 1, 256, 256, 3)
    assert torch.allclose(action, torch.tensor([[0.01, 0.01, 0.01, -0.2]]))


# A served chunk of another width is refused before it reaches the robot (NVBug 7048344).


def _replying(actions: dict):
    class Server:
        def __init__(self, host: str, port: int) -> None:
            pass

        def get_modality_config(self) -> dict:
            return {"language": SimpleNamespace(modality_keys=["annotation.human.task_description"])}

        def get_action(self, observation: dict) -> tuple[dict, dict]:
            return actions, {}

    return Server


def _catheter_observation() -> dict:
    return {
        "policy": {
            "drive_state": torch.zeros(1, 4),
            "target_offset": torch.zeros(1, 3),
            "route_state": torch.zeros(1, 2),
            "fluoroscopy_rgb": torch.zeros(1, 1024, 1024, 3, dtype=torch.uint8),
        }
    }


def _env(action_dim: int) -> SimpleNamespace:
    return SimpleNamespace(
        unwrapped=SimpleNamespace(num_envs=1, action_manager=SimpleNamespace(total_action_dim=action_dim), device="cpu")
    )


def _catheter_policy(monkeypatch) -> gr00t_n17.Gr00tN17RemotePolicy:
    monkeypatch.setattr(
        gr00t_n17, "PolicyClient", _replying({"catheter": np.zeros((1, 16, 3)), "carm": np.zeros((1, 16, 1))})
    )
    policy = gr00t_n17.Gr00tN17RemotePolicy(gr00t_n17.Gr00tN17RemotePolicyCfg(embodiment="catheter"))
    policy.set_task_description("Steer the catheter")
    return policy


@pytest.mark.parametrize("edge", [256, 512, 768])
def test_a_detector_at_a_multiple_of_256_reaches_the_checkpoint_at_256(monkeypatch, edge: int) -> None:
    observation = _catheter_observation()
    observation["policy"]["fluoroscopy_rgb"] = torch.zeros(1, edge, edge, 3, dtype=torch.uint8)
    action = _catheter_policy(monkeypatch).get_action(_env(4), observation)
    assert action.shape == (1, 4)


@pytest.mark.parametrize("shape", [(300, 300), (128, 128), (512, 384), (512, 1024)])
def test_a_detector_that_does_not_reduce_to_256_is_refused(monkeypatch, shape: tuple[int, int]) -> None:
    observation = _catheter_observation()
    observation["policy"]["fluoroscopy_rgb"] = torch.zeros(1, *shape, 3, dtype=torch.uint8)
    with pytest.raises(ValueError, match="does not box-average to the 256x256"):
        _catheter_policy(monkeypatch).get_action(_env(4), observation)


def test_a_narrower_catheter_chunk_is_refused_instead_of_zero_padded(monkeypatch) -> None:
    monkeypatch.setattr(
        gr00t_n17, "PolicyClient", _replying({"catheter": np.zeros((1, 16, 2)), "carm": np.zeros((1, 16, 1))})
    )
    policy = gr00t_n17.Gr00tN17RemotePolicy(gr00t_n17.Gr00tN17RemotePolicyCfg(embodiment="catheter", remote_port=5601))
    policy.set_task_description("Steer the catheter")

    with pytest.raises(RuntimeError) as raised:
        policy.get_action(_env(4), _catheter_observation())

    message = str(raised.value)
    assert "GR00T N1.7 [catheter] from the server at localhost:5601" in message
    assert "returned 3 action values per step (catheter 2, carm 1) but this scene applies 4" in message
    assert "does not match this scene; no action was applied" in message


def test_a_narrower_so101_chunk_is_refused_before_joint_conversion(monkeypatch) -> None:
    monkeypatch.setattr(
        gr00t_n17, "PolicyClient", _replying({"single_arm": np.zeros((1, 16, 4)), "gripper": np.zeros((1, 16, 1))})
    )
    policy = gr00t_n17.Gr00tN17RemotePolicy(gr00t_n17.Gr00tN17RemotePolicyCfg())
    policy.set_task_description("Grip the scissors and put it into the tray")
    observation = {
        "policy": {
            "joint_pos": torch.zeros(1, 6),
            "room": torch.zeros(1, 480, 640, 3, dtype=torch.uint8),
            "wrist": torch.zeros(1, 480, 640, 3, dtype=torch.uint8),
        }
    }

    with pytest.raises(
        RuntimeError, match=r"returned 5 action values per step \(single_arm 4, gripper 1\) but this scene applies 6"
    ):
        policy.get_action(_env(6), observation)
