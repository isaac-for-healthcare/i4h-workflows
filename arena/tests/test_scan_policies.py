# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the liver-scan policies: the rule-based sweep and the PI0 request."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from i4h_arena.policies import scan
from i4h_arena.policies.pi0 import FrankaProbeAdapter

IDENTITY = torch.tensor([[0.0, 0.0, 0.0, 1.0]])


class _ProbeEnv:
    """A one-env phantom scene at 50 Hz whose probe follows each relative command exactly."""

    num_envs = 1
    device = "cpu"
    step_dt = 0.02

    def __init__(self) -> None:
        self.unwrapped = self
        self.tcp_pos = torch.tensor([[0.33, -0.01, 0.30]])
        self.tcp_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        root = SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.zeros(1, 3), root_quat_w=IDENTITY))
        phantom = SimpleNamespace(
            data=SimpleNamespace(root_pos_w=torch.tensor([[0.45, 0.05, 0.02]]), root_quat_w=IDENTITY)
        )
        self.scene = {"robot": root, "organs": phantom}
        self.action_manager = SimpleNamespace(total_action_dim=6)

    def apply(self, action: torch.Tensor) -> None:
        self.tcp_pos = self.tcp_pos + action[:, :3]
        angle = action[:, 3:].norm(dim=-1, keepdim=True)
        axis = action[:, 3:] / angle.clamp_min(1e-12)
        delta = torch.cat([axis * torch.sin(angle / 2), torch.cos(angle / 2)], -1)
        self.tcp_quat = scan.quat_mul(delta, self.tcp_quat)


def test_sweep_moves_through_the_phantom_waypoints_on_the_task_graph_schedule(monkeypatch) -> None:
    env = _ProbeEnv()
    monkeypatch.setattr(scan, "tcp_pose_in_root", lambda _env, _frame, _robot: (env.tcp_pos, env.tcp_quat))
    policy = scan.ProbeSweepPolicy(scan.ProbeSweepPolicyCfg())

    positions = []
    for _ in range(200):
        action = policy.get_action(env, None)
        env.apply(action)
        positions.append(env.tcp_pos[0].clone())

    # locate 0, approach 1-30, contact 31-60, sweep_0 61-110, sweep_1 111-160, then hold
    phantom = torch.tensor([0.45, 0.05, 0.02])
    for step, waypoint in ((30, 0), (60, 1), (110, 2), (160, 3)):
        # The phantom frame is the identity, so each waypoint is an offset from its origin.
        assert torch.allclose(positions[step], phantom + torch.tensor(scan.WAYPOINTS[waypoint]), atol=1e-5)
    assert torch.allclose(positions[199], positions[160], atol=1e-6)
    # The probe points down: its z axis along the phantom's -z.
    assert torch.allclose(env.tcp_quat.abs(), torch.tensor([[1.0, 0.0, 0.0, 0.0]]), atol=1e-5)

    policy.reset(torch.tensor([0]))
    assert torch.equal(policy.get_action(env, None), torch.zeros(1, 6))


def test_a_move_waits_for_the_probe_to_arrive_until_its_settle_budget(monkeypatch) -> None:
    env = _ProbeEnv()
    monkeypatch.setattr(scan, "tcp_pose_in_root", lambda _env, _frame, _robot: (env.tcp_pos, env.tcp_quat))
    policy = scan.ProbeSweepPolicy(scan.ProbeSweepPolicyCfg())

    # The probe never moves. Locate takes one step, the approach eases for 30 and settles for 20.
    phases = []
    for _ in range(1 + 30 + 20):
        policy.get_action(env, None)
        phases.append(int(policy._phase[0]))

    assert phases[-2] == scan.FIRST_MOVE
    assert phases[-1] == scan.FIRST_MOVE + 1


class _SurfaceProbeEnv(_ProbeEnv):
    """A probe that cannot go below the phantom surface, 6 cm above the contact and sweep targets."""

    surface_z = 0.02 + 0.0863 + 0.06

    def apply(self, action: torch.Tensor) -> None:
        super().apply(action)
        self.tcp_pos[:, 2] = self.tcp_pos[:, 2].clamp_min(self.surface_z)


def test_a_probe_stalled_on_the_surface_still_sweeps_before_the_scan_gate(monkeypatch) -> None:
    env = _SurfaceProbeEnv()
    monkeypatch.setattr(scan, "tcp_pose_in_root", lambda _env, _frame, _robot: (env.tcp_pos, env.tcp_quat))
    policy = scan.ProbeSweepPolicy(scan.ProbeSweepPolicyCfg())

    phases = []
    for _ in range(245):
        env.apply(policy.get_action(env, None))
        phases.append(int(policy._phase[0]))

    # Each move on the phantom stops 6 cm from its target, past the 5 cm arrival, so each
    # intermediate one uses its settle budget: contact 30 + 20 steps, the first sweep 50 + 20.
    last = scan.HOLD - 1
    assert phases.index(last) == 1 + 30 + (30 + 20) + (50 + 20) - 1
    # The last move keeps commanding its goal rather than holding short of it.
    assert phases[-1] == last
    phantom = torch.tensor([0.45, 0.05, 0.02])
    final, contact = phantom + torch.tensor(scan.WAYPOINTS[-1]), phantom + torch.tensor(scan.WAYPOINTS[1])
    torch.testing.assert_close(env.tcp_pos[0, :2], final[:2])
    # The scene's success term needs 10 cm of sweep in the phantom's plane.
    assert (env.tcp_pos[0, :2] - contact[:2]).norm() > 0.10


class _StuckProbeEnv(_ProbeEnv):
    """A probe that friction holds in place on the phantom once the first sweep starts, until it is lifted."""

    def __init__(self) -> None:
        super().__init__()
        self.held_at: torch.Tensor | None = None

    def apply(self, action: torch.Tensor) -> None:
        super().apply(action)
        if self.held_at is not None:
            self.tcp_pos[:, :2] = self.held_at[:, :2]


def test_a_probe_held_by_friction_has_its_press_eased_until_it_slides(monkeypatch) -> None:
    env = _StuckProbeEnv()
    monkeypatch.setattr(scan, "tcp_pose_in_root", lambda _env, _frame, _robot: (env.tcp_pos, env.tcp_quat))
    cfg = scan.ProbeSweepPolicyCfg()
    policy = scan.ProbeSweepPolicy(cfg)

    for _ in range(1 + 30 + 30):
        env.apply(policy.get_action(env, None))
    assert int(policy._phase[0]) == scan.FIRST_MOVE + 2
    env.held_at = env.tcp_pos.clone()
    contact_z = float(env.tcp_pos[0, 2])

    lifts = []
    for _ in range(50):
        env.apply(policy.get_action(env, None))
        lifts.append(float(env.tcp_pos[0, 2]) - contact_z)

    # The first sweep's target drops 6 mm; it is raised by the lag beyond 4 cm, at most 4 cm.
    assert lifts[0] < 0.0
    assert max(lifts) > 0.0
    assert max(lifts) <= cfg.max_lift
    # Released, the probe follows the sweep and the press returns.
    env.held_at = None
    for _ in range(1 + 50 + 10):
        env.apply(policy.get_action(env, None))
    phantom = torch.tensor([0.45, 0.05, 0.02])
    torch.testing.assert_close(env.tcp_pos[0], phantom + torch.tensor(scan.WAYPOINTS[-1]), atol=1e-5, rtol=0)


@pytest.mark.parametrize(
    ("quat", "vector"),
    [
        ((0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)), (0.0, 0.0, math.pi / 2)),
        # A negative w keeps the long way round, as the relative command was given it.
        ((0.0, 0.0, -math.sin(math.pi / 4), -math.cos(math.pi / 4)), (0.0, 0.0, -3 * math.pi / 2)),
        ((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0)),
    ],
)
def test_rotation_vectors_keep_the_quaternions_arc(quat, vector) -> None:
    result = scan._rotation_vector(torch.tensor([quat]))
    assert torch.allclose(result, torch.tensor([vector]), atol=1e-6)


def test_pi0_requests_carry_the_arm_joints_and_both_views_at_the_trained_size() -> None:
    observation = {
        "policy": {
            "joint_pos": torch.arange(9.0).reshape(1, 9),
            "room": torch.full((1, 480, 640, 3), 200, dtype=torch.uint8),
            "wrist": torch.full((1, 240, 320, 3), 100, dtype=torch.uint8),
        }
    }
    adapter = FrankaProbeAdapter()

    request = adapter.pack_request(adapter.extract(observation, 0), "Perform a liver ultrasound.")

    assert request["observation/state"].tolist() == list(range(7))
    assert request["observation/state"].dtype == np.float64
    assert request["observation/image"].shape == (224, 224, 3)
    assert request["observation/wrist_image"].dtype == np.uint8
    assert request["prompt"] == "Perform a liver ultrasound."


class _SoArmEnv:
    """A one-env SO-ARM scene at 60 Hz whose joints land exactly on each command."""

    num_envs = 1
    device = "cpu"
    step_dt = 1 / 60

    def __init__(self, scissors_xy: tuple[float, float]) -> None:
        self.unwrapped = self
        home = torch.tensor([[0.0, -1.6, 1.4, 1.5, -1.8, 0.0]])
        self.robot = SimpleNamespace(data=SimpleNamespace(joint_pos=home.clone(), default_joint_pos=home))
        self.scissors = SimpleNamespace(
            data=SimpleNamespace(root_pos_w=torch.tensor([[*scissors_xy, 0.0]]), root_lin_vel_w=torch.zeros(1, 3))
        )
        self.scene = _Scene({"robot": self.robot, "scissors": self.scissors})


class _Scene(dict):
    env_origins = torch.zeros(1, 3)


def test_scissor_keyframes_follow_the_task_graph_schedule_and_corrections() -> None:
    from i4h_arena.policies import scissors

    env = _SoArmEnv((0.12, -0.0267))
    policy = scissors.ScissorPickPlacePolicy(scissors.ScissorPickPlacePolicyCfg())
    home = env.robot.data.default_joint_pos
    commands = []
    for _ in range(1 + 495):
        command = policy.get_action(env, None)
        env.robot.data.joint_pos = command.clone()
        commands.append(command)

    # Locate holds home; the eight keyframe stages take 495 steps at 60 Hz.
    assert torch.equal(commands[0], home)
    leave_home_end = home + torch.tensor(scissors.STAGES[0][0][-1][0])
    assert torch.allclose(commands[96], leave_home_end)
    retreat_end = home + torch.tensor(scissors.STAGES[-1][0][-1][0])
    assert torch.allclose(commands[495], retreat_end)
    assert int(policy._phase[0]) == scissors.SETTLE

    # At the reference pose the corrections vanish; displaced scissors shift the grasp.
    displaced = _SoArmEnv((0.13, -0.0167))
    policy = scissors.ScissorPickPlacePolicy(scissors.ScissorPickPlacePolicyCfg())
    for step in range(1 + 96 + 40 + 80):
        command = policy.get_action(displaced, None)
        displaced.robot.data.joint_pos = command.clone()
    descend_end = home + torch.tensor(scissors.STAGES[2][0][-1][0])
    pan = 0.01 * 4.51
    reach = 0.01 * torch.tensor(scissors._REACH.gains)
    assert torch.allclose(command[0], (descend_end[0] + reach + torch.tensor([pan, 0, 0, 0, 0, 0])).float(), atol=1e-6)
