# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the i4h Arena environments, surgical success terms and rule-based policies."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from isaaclab_arena.cli.dataclass_cli import add_dataclass_cli_args, dataclass_from_cli

from i4h_arena import environments
from i4h_arena.envcfg._surgical import object_above_root, tcps_reached_commands
from i4h_arena.policies import _cartesian, lift
from i4h_arena.policies._cartesian import Arm, ease_pose, nlerp, smoothstep
from i4h_arena.scenes.base import load_scene

IDENTITY = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
WORKFLOWS = Path(__file__).parents[2] / "workflows"


def _flags(environment: type) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    environment.add_cli_args(parser)
    return parser.parse_args([])


def test_every_scene_is_an_arena_environment_named_after_it() -> None:
    assert environments.PsmReach.name == "psm_reach"
    assert environments.DualPsmReach.name == "dual_psm_reach"
    assert environments.UltrasoundProbeReach.name == "ultrasound_probe_reach"


def test_scene_flags_reach_the_arena_builder_by_name() -> None:
    surgical = _flags(environments.PsmNeedle)
    assert surgical.action_device == "ik_abs"
    assert surgical.recorder_dataset_export_dir_path is None
    assert surgical.recorder_dataset_filename is None
    assert not hasattr(_flags(environments.SoarmScissors), "action_device")
    assert _flags(environments.UltrasoundProbeReach).rl_observations is False


def test_eased_motion_ends_exactly_on_the_goal() -> None:
    assert smoothstep(torch.tensor([0.0, 0.5, 1.0, 2.0])).tolist() == [0.0, 0.5, 1.0, 1.0]
    goal_quat = torch.tensor([[0.0, 0.0, -0.7071068, -0.7071068]])
    pos, quat = ease_pose(torch.zeros(1, 3), IDENTITY, torch.ones(1, 3), goal_quat, torch.tensor([1.0]))
    assert torch.equal(pos, torch.ones(1, 3))
    assert torch.equal(quat, goal_quat)


def test_quaternion_interpolation_takes_the_short_way() -> None:
    halfway = nlerp(IDENTITY, -IDENTITY, torch.tensor([[0.5]]))
    assert torch.allclose(halfway.abs(), IDENTITY)


def _scene_entity(**data: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(data=SimpleNamespace(**data))


def _surgical_env(tcp_z: float, object_z: float, command_z: float) -> SimpleNamespace:
    robot = _scene_entity(root_state_w=torch.tensor([[0.0, 0.0, 0.15, 0.0, 0.0, 0.0, 1.0, *([0.0] * 6)]]))
    frame = _scene_entity(
        target_pos_w=torch.tensor([[[0.0, 0.0, 0.15 + tcp_z]]]), target_quat_w=IDENTITY.reshape(1, 1, 4)
    )
    obj = _scene_entity(root_pos_w=torch.tensor([[0.0, 0.0, 0.15 + object_z]]))
    command = torch.tensor([[0.0, 0.0, command_z, 0.0, 0.0, 0.0, 1.0]])
    return SimpleNamespace(
        num_envs=1,
        device="cpu",
        scene={"robot": robot, "ee_frame": frame, "object": obj},
        command_manager=SimpleNamespace(get_command=lambda _name: command),
    )


def test_reach_succeeds_within_the_radius_of_the_command_in_the_root_frame() -> None:
    arms = (("ee_pose", "ee_frame", "robot"),)
    assert tcps_reached_commands(_surgical_env(-0.105, 0.0, -0.1), arms, 0.01).all()
    assert not tcps_reached_commands(_surgical_env(-0.115, 0.0, -0.1), arms, 0.01).any()


def test_lift_succeeds_above_the_height_in_the_root_frame() -> None:
    assert object_above_root(_surgical_env(0.0, -0.08, 0.0), -0.085).all()
    assert not object_above_root(_surgical_env(0.0, -0.09, 0.0), -0.085).any()


class _TrackingEnv:
    """A one-env scene at 50 Hz whose tool tip lands exactly on each commanded pose."""

    num_envs = 1
    device = "cpu"
    step_dt = 0.02

    def __init__(self) -> None:
        self.unwrapped = self
        self.tcp = torch.tensor([[0.0, 0.0, -0.06, 0.0, 0.0, 0.0, 1.0]])
        root = _scene_entity(root_pos_w=torch.tensor([[0.0, 0.0, 0.15]]), root_quat_w=IDENTITY)
        obj = _scene_entity(
            root_pos_w=torch.tensor([[0.01, -0.01, 0.15 - 0.13]]),
            root_quat_w=IDENTITY,
            root_lin_vel_w=torch.zeros(1, 3),
        )
        self.scene = {"robot": root, "object": obj}
        self.action_manager = SimpleNamespace(total_action_dim=8)


def test_lift_phases_last_as_long_as_the_task_graph_nodes_did(monkeypatch) -> None:
    env = _TrackingEnv()
    monkeypatch.setattr(lift, "arms_of", lambda _env: (Arm("robot", "ee_frame", slice(0, 7), jaw=7),))
    monkeypatch.setattr(lift, "tcp_pose_in_root", lambda _env, _frame, _robot: (env.tcp[:, :3], env.tcp[:, 3:]))
    policy = lift.CartesianLiftPolicy(lift.CartesianLiftPolicyCfg())

    actions = []
    for _ in range(180):
        action = policy.get_action(env, None)
        actions.append(action.clone())
        env.tcp = action[:, :7].clone()
    jaw = torch.cat([action[:, 7] for action in actions])
    z = torch.cat([action[:, 2] for action in actions])

    # rest 0-24, locate 25, approach 26-75, descend 76-105, grasp 106-125, lift 126-175
    assert int(torch.nonzero(jaw < 0)[0]) == 106
    assert torch.isclose(z[75], torch.tensor(-0.13 + 0.05))
    assert torch.isclose(z[105], torch.tensor(-0.13))
    assert torch.equal(z[106:126], z[105].expand(20))
    assert torch.isclose(z[175], torch.tensor(-0.13 + 0.10))

    policy.reset(torch.tensor([0]))
    assert policy.get_action(env, None)[0, 7] == 1.0


def _lift_policy(monkeypatch, env: _TrackingEnv, **cfg) -> lift.CartesianLiftPolicy:
    monkeypatch.setattr(lift, "arms_of", lambda _env: (Arm("robot", "ee_frame", slice(0, 7), jaw=7),))
    monkeypatch.setattr(lift, "tcp_pose_in_root", lambda _env, _frame, _robot: (env.tcp[:, :3], env.tcp[:, 3:]))
    return lift.CartesianLiftPolicy(lift.CartesianLiftPolicyCfg(**cfg))


def _run_lift(policy, env: _TrackingEnv, steps: int, *, track: bool = True, script=None) -> torch.Tensor:
    """Step the policy; the tool tip lands on each command if ``track``; ``script(step, action)`` moves the object."""
    actions = []
    for step in range(steps):
        action = policy.get_action(env, None)
        actions.append(action.clone())
        if track:
            env.tcp = action[:, :7].clone()
        if script is not None:
            script(step, action)
    return torch.cat(actions)


def _lift_warnings(caplog, text: str) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == "i4h_arena.policies.lift" and r.levelname == "WARNING" and text in r.getMessage()
    ]


def test_lift_waits_for_an_object_that_is_still_moving_and_says_so(monkeypatch, caplog) -> None:
    env = _TrackingEnv()
    obj = env.scene["object"].data
    obj.root_lin_vel_w = torch.tensor([[0.1, 0.0, 0.0]])
    policy = _lift_policy(monkeypatch, env)

    def drift(_step, _action):
        obj.root_pos_w = obj.root_pos_w + torch.tensor([[0.002, 0.0, 0.0]])

    caplog.set_level("WARNING", logger="i4h_arena.policies.lift")
    actions = _run_lift(policy, env, 240, script=drift)

    # rest 0-24, locate times out at its 50th tick (25-74), approach 75-124, descend 125-154
    assert int(torch.nonzero(actions[:, 7] < 0)[0]) == 155
    [warning] = _lift_warnings(caplog, "did not settle")
    assert "within 1.0 s (speed 0.100 m/s, moved 0.0020 m in the last 0.02 s)" in warning


def _lift_workflows() -> list[tuple[str, str, list[str]]]:
    """(workflow, scene, policy args) for every workflow mode that runs the lift policy."""
    found = []
    for path in sorted(WORKFLOWS.glob("*/*.yaml")):
        spec = yaml.safe_load(path.read_text()) or {}
        for mode in (spec.get("modes") or {}).values():
            if (mode or {}).get("policy") == "i4h_arena.policies.lift.CartesianLiftPolicy":
                found.append((path.stem, spec["scene"], [str(arg) for arg in mode.get("args", [])]))
    return found


def test_the_lift_workflows_are_found() -> None:
    assert [name for name, _scene, _args in _lift_workflows()] == [
        "surgical_lift_block",
        "surgical_lift_needle",
        "surgical_lift_needle_organs",
    ]


@pytest.mark.parametrize(
    ("workflow", "scene", "args"), [pytest.param(*found, id=found[0]) for found in _lift_workflows()]
)
def test_lift_finishes_inside_the_time_out_when_the_object_never_settles(
    monkeypatch, workflow: str, scene: str, args: list[str]
) -> None:
    # NVBug 7192053: rest 0.5 + settle 2.0 + approach 1.0 + descend 0.6 + grasp 0.4 + lift 1.0 s
    # was 5.5 s, so a needle that never settled timed out at step 250 before it was lifted.
    parser = argparse.ArgumentParser()
    add_dataclass_cli_args(parser, lift.CartesianLiftPolicyCfg)
    cfg = dataclass_from_cli(lift.CartesianLiftPolicyCfg, parser.parse_known_args(args)[0])
    lift_scene = load_scene(scene, argparse.Namespace(), register_assets=False)
    max_steps = lift_scene.spec.max_steps
    env = _TrackingEnv()
    env.step_dt = lift_scene.sim_dt * lift_scene.sim_decimation
    obj = env.scene["object"].data
    obj.root_lin_vel_w = torch.tensor([[0.1, 0.0, 0.0]])
    policy = _lift_policy(monkeypatch, env, **dataclasses.asdict(cfg))

    def drift(_step, _action):
        obj.root_pos_w = obj.root_pos_w + torch.tensor([[0.002, 0.0, 0.0]])

    actions = _run_lift(policy, env, max_steps, script=drift)
    z = actions[:, 2]
    grasp = int(torch.nonzero(actions[:, 7] < 0)[0])
    lifted = torch.nonzero(z >= z[grasp] + cfg.lift_m - 1e-6)
    # rest 0-24, locate 25-74, approach 75-124, descend 125-154, grasp 155-174, lift 175-224.
    # Margin policy, not a derived limit: the lift must reach its goal at least 25 steps (0.5 s)
    # before the time-out, so that an approach or descent that arrives a little late still leaves
    # the lift time to raise the object above its success height. 1.0 s puts the goal at step 224;
    # a 1.5 s settle wait puts it at 249 and fails here, although it can still succeed on time.
    assert len(lifted) > 0 and int(lifted[0]) <= max_steps - 25, workflow
    assert max_steps * env.step_dt == pytest.approx(lift_scene.envcfg().get_episode_length_s())


def test_lift_counts_an_object_that_jitters_in_place_as_settled(monkeypatch, caplog) -> None:
    # Contact jitter keeps the measured speed at 2 cm/s, but the object stays within 0.4 mm.
    env = _TrackingEnv()
    obj = env.scene["object"].data
    base = obj.root_pos_w.clone()
    policy = _lift_policy(monkeypatch, env)

    def jitter(step, _action):
        sign = 1.0 if step % 2 else -1.0
        obj.root_pos_w = base + torch.tensor([[0.0004 * sign, 0.0, 0.0]])
        obj.root_lin_vel_w = torch.tensor([[0.02 * sign, 0.0, 0.0]])

    caplog.set_level("WARNING", logger="i4h_arena.policies.lift")
    actions = _run_lift(policy, env, 210, script=jitter)

    # As for an object at rest: rest 0-24, locate 25, approach 26-75, descend 76-105, grasp from 106.
    # With only the speed test, the settle wait times out and the jaw closes at step 155 (205 on main).
    assert (actions[:, 7] < 0).any()
    assert int(torch.nonzero(actions[:, 7] < 0)[0]) == 106
    assert _lift_warnings(caplog, "did not settle") == []


def test_lift_warns_once_per_episode_when_a_phase_cannot_arrive(monkeypatch, caplog) -> None:
    env = _TrackingEnv()
    env.tcp = torch.tensor([[0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0]])  # 13 cm above the standoff, and frozen
    policy = _lift_policy(monkeypatch, env)
    caplog.set_level("WARNING", logger="i4h_arena.policies.lift")

    actions = _run_lift(policy, env, 240, track=False)
    assert not (actions[:, 7] < 0).any()
    [warning] = _lift_warnings(caplog, "has not arrived")
    assert warning.startswith("lift: approach has not arrived 1.0 s after its schedule: error 0.131 m")
    assert "tolerance 0.040 m" in warning

    policy.reset(torch.tensor([0]))
    _run_lift(policy, env, 240, track=False)
    assert len(_lift_warnings(caplog, "has not arrived")) == 2


@pytest.mark.parametrize("follows", [False, True])
def test_lift_warns_when_the_object_does_not_follow_the_lift(monkeypatch, caplog, follows: bool) -> None:
    env = _TrackingEnv()
    obj = env.scene["object"].data
    base = obj.root_pos_w.clone()
    policy = _lift_policy(monkeypatch, env)
    grasp_z = []

    def carry(step, action):
        # From the lift on (step 126) a held object rises with the command.
        if step == 125:
            grasp_z.append(float(action[0, 2]))
        if follows and grasp_z:
            obj.root_pos_w = base + torch.tensor([[0.0, 0.0, float(action[0, 2]) - grasp_z[0]]])

    caplog.set_level("WARNING", logger="i4h_arena.policies.lift")
    lifted = []
    for step in range(180):
        before = len(_lift_warnings(caplog, "grasp is not holding"))
        _run_lift(policy, env, 1, script=lambda _s, a, step=step: carry(step, a))
        if len(_lift_warnings(caplog, "grasp is not holding")) > before:
            lifted.append(step)

    if follows:
        assert lifted == []
    else:
        # lift 126-175: its 25th tick is step 150
        assert lifted == [150]
        [warning] = _lift_warnings(caplog, "grasp is not holding")
        assert "the object rose 0.000 m" in warning
    assert _lift_warnings(caplog, "") == _lift_warnings(caplog, "grasp is not holding")


@pytest.mark.parametrize("width", [7, 14])
def test_arms_pair_ik_terms_with_their_frames(monkeypatch, width: int) -> None:
    class Ik:
        def __init__(self, asset: str) -> None:
            self.action_dim = 7
            self.cfg = SimpleNamespace(asset_name=asset, controller=SimpleNamespace(use_relative_mode=False))

    monkeypatch.setattr(_cartesian, "DifferentialInverseKinematicsAction", Ik)
    terms = {"arm_1": Ik("robot_1"), "arm_2": Ik("robot_2")} if width == 14 else {"arm": Ik("robot")}
    manager = SimpleNamespace(active_terms=list(terms), get_term=terms.__getitem__)
    arms = _cartesian.arms_of(SimpleNamespace(action_manager=manager))
    assert [arm.frame for arm in arms] == (["ee_frame", "ee_2_frame"] if width == 14 else ["ee_frame"])
    assert arms[-1].pose == slice(width - 7, width)


def test_environment_refuses_more_environments_than_its_scene_supports(monkeypatch) -> None:
    built = []
    scene = SimpleNamespace(
        spec=SimpleNamespace(max_steps=150, max_envs=1),
        arena_environment=lambda: built.append(1) or SimpleNamespace(env_cfg_callback=lambda cfg: cfg),
        configure_env_cfg=lambda _cfg: None,
    )
    monkeypatch.setattr(environments, "load_scene", lambda _name, _args: scene)
    with pytest.raises(ValueError, match="supports 1 environment\\(s\\) per session, not 2"):
        environments.PsmReach().get_env(argparse.Namespace(num_envs=2))
    assert built == []  # Refused before the scene is built.
    environments.PsmReach().get_env(argparse.Namespace(num_envs=1))
    assert built == [1]


@pytest.mark.parametrize(("episode_steps", "expected"), [(None, 150), (40, 40)])
def test_environment_times_out_after_the_validated_step_budget(monkeypatch, episode_steps, expected) -> None:
    configured = []
    scene = SimpleNamespace(
        spec=SimpleNamespace(max_steps=150),
        arena_environment=lambda: SimpleNamespace(env_cfg_callback=lambda cfg: cfg),
        configure_env_cfg=configured.append,
    )
    monkeypatch.setattr(environments, "load_scene", lambda _name, _args: scene)
    arena_env = environments.PsmReach().get_env(argparse.Namespace(episode_steps=episode_steps))
    env_cfg = SimpleNamespace(sim=SimpleNamespace(dt=1 / 60), decimation=2, episode_length_s=5.0)

    arena_env.env_cfg_callback(env_cfg)

    assert configured == [env_cfg]
    step_dt = env_cfg.sim.dt * env_cfg.decimation
    assert math.ceil(env_cfg.episode_length_s / step_dt) == expected


def _budgeted_env_cfg(monkeypatch, terminations) -> SimpleNamespace:
    scene = SimpleNamespace(
        spec=SimpleNamespace(max_steps=600),
        arena_environment=lambda: SimpleNamespace(env_cfg_callback=lambda cfg: cfg),
        configure_env_cfg=lambda _cfg: None,
    )
    monkeypatch.setattr(environments, "load_scene", lambda _name, _args: scene)
    arena_env = environments.PsmReach().get_env(argparse.Namespace())
    env_cfg = SimpleNamespace(
        sim=SimpleNamespace(dt=1 / 60), decimation=2, episode_length_s=5.0, terminations=terminations
    )
    return arena_env.env_cfg_callback(env_cfg)


def test_a_scene_with_no_task_still_ends_at_its_step_budget(monkeypatch) -> None:
    from isaaclab.envs import mdp

    # Arena's NoTask, which a new blank scene gets, builds terminations with no terms.
    env_cfg = _budgeted_env_cfg(monkeypatch, SimpleNamespace())

    term = env_cfg.terminations.time_out
    assert term.func is mdp.time_out
    assert term.time_out is True


def test_a_scene_whose_task_times_out_keeps_its_own_terms(monkeypatch) -> None:
    own = SimpleNamespace(func="task time-out", time_out=True)
    success = SimpleNamespace(func="success", time_out=False)

    env_cfg = _budgeted_env_cfg(monkeypatch, SimpleNamespace(timeout=own, success=success))

    assert vars(env_cfg.terminations) == {"timeout": own, "success": success}


def test_a_task_that_ends_episodes_itself_gets_no_time_out(monkeypatch) -> None:
    # liver_reach_retract passes timeout_s=None: its deadline is a task failure, not a truncation.
    success = SimpleNamespace(func="success", time_out=False)
    failure = SimpleNamespace(func="liver failure", time_out=False)

    env_cfg = _budgeted_env_cfg(monkeypatch, SimpleNamespace(success=success, liver_failure=failure))

    assert vars(env_cfg.terminations) == {"success": success, "liver_failure": failure}


def _configured_env_cfg(
    monkeypatch,
    *,
    physics=None,
    demo_recorder_config="arena demo recorder",
    camera_obs=None,
    extra_recorders=None,
    **flags,
) -> SimpleNamespace:
    scene = SimpleNamespace(
        spec=SimpleNamespace(max_steps=150),
        arena_environment=lambda: SimpleNamespace(env_cfg_callback=lambda cfg: cfg),
        configure_env_cfg=lambda _cfg: None,
    )
    monkeypatch.setattr(environments, "load_scene", lambda _name, _args: scene)
    arena_env = environments.SoarmScissors().get_env(argparse.Namespace(**flags))
    env_cfg = SimpleNamespace(
        sim=SimpleNamespace(dt=1 / 60, physics=physics),
        decimation=1,
        episode_length_s=5.0,
        num_rerenders_on_reset=0,
        recorders=SimpleNamespace(
            record_pre_step_actions="actions",
            record_pre_step_flat_policy_observations="observations",
            **(extra_recorders or {}),
        ),
        observations=SimpleNamespace(policy="policy", camera_obs=camera_obs),
        demo_recorder_config=demo_recorder_config,
    )
    return arena_env.env_cfg_callback(env_cfg)


def test_camera_runs_render_the_reset_scene_before_the_first_observation(monkeypatch) -> None:
    assert _configured_env_cfg(monkeypatch, enable_cameras=True).num_rerenders_on_reset == 3
    assert _configured_env_cfg(monkeypatch, enable_cameras=False).num_rerenders_on_reset == 0


def test_observations_are_recorded_only_into_a_requested_dataset(monkeypatch) -> None:
    evaluation = _configured_env_cfg(monkeypatch)
    assert evaluation.recorders.record_pre_step_flat_policy_observations is None
    assert evaluation.recorders.record_pre_step_actions == "actions"

    dataset = _configured_env_cfg(monkeypatch, recorder_dataset_export_dir_path="runs/scissors")
    assert dataset.recorders.record_pre_step_flat_policy_observations == "observations"


def test_demonstrations_record_what_a_requested_dataset_records(monkeypatch) -> None:
    demo = _configured_env_cfg(monkeypatch).demo_recorder_config
    assert demo.record_pre_step_flat_policy_observations == "observations"
    assert demo.record_pre_step_actions == "actions"


def test_camera_images_are_recorded_only_into_a_requested_dataset(monkeypatch) -> None:
    from i4h_arena.embodiments.recorders import CameraImageRecorderCfg

    def cameras():
        return {
            "record_front": CameraImageRecorderCfg(name="front", term="front_camera"),
            "record_left_wrist": CameraImageRecorderCfg(name="left_wrist", term="left_wrist_camera"),
        }

    evaluation = _configured_env_cfg(monkeypatch, extra_recorders=cameras())
    assert evaluation.recorders.record_front is None and evaluation.recorders.record_left_wrist is None
    assert evaluation.recorders.record_pre_step_actions == "actions"
    # The teleop demonstration recorder is copied before the filter and keeps every camera.
    assert evaluation.demo_recorder_config.record_front.term == "front_camera"
    assert evaluation.demo_recorder_config.record_left_wrist.term == "left_wrist_camera"

    dataset = _configured_env_cfg(
        monkeypatch, extra_recorders=cameras(), recorder_dataset_export_dir_path="runs/tablecloth"
    )
    assert dataset.recorders.record_front.term == "front_camera"


def test_catheter_diagnostics_are_recorded_only_into_a_requested_dataset(monkeypatch) -> None:
    def diagnostics():
        return {"record_catheter_diagnostics": "catheter diagnostics"}

    evaluation = _configured_env_cfg(monkeypatch, extra_recorders=diagnostics())
    assert evaluation.recorders.record_catheter_diagnostics is None
    assert evaluation.recorders.record_pre_step_actions == "actions"
    assert evaluation.demo_recorder_config.record_catheter_diagnostics == "catheter diagnostics"

    dataset = _configured_env_cfg(
        monkeypatch, extra_recorders=diagnostics(), recorder_dataset_export_dir_path="runs/navigation"
    )
    assert dataset.recorders.record_catheter_diagnostics == "catheter diagnostics"


def test_hold_keeps_pink_ik_wrists_and_fingers_where_they_are() -> None:
    from i4h_arena.policies import hold

    poses = torch.zeros(1, 3, 7)
    poses[:, 1] = torch.tensor([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0])
    poses[:, 2] = torch.tensor([4.0, 5.0, 6.0, 0.0, 0.0, 1.0, 0.0])
    data = SimpleNamespace(
        body_names=["pelvis", "left_wrist", "right_wrist"],
        body_link_pose_w=SimpleNamespace(torch=poses),
        joint_pos=SimpleNamespace(torch=torch.tensor([[0.1, 0.2, 0.3, 0.4]])),
    )
    tasks = [SimpleNamespace(frame="left_wrist"), SimpleNamespace(frame="right_wrist"), SimpleNamespace()]
    pink = SimpleNamespace(
        action_dim=16,
        _asset=SimpleNamespace(data=data),
        _ik_controllers=[SimpleNamespace(cfg=SimpleNamespace(variable_input_tasks=tasks))],
        _hand_joint_ids=[3, 1],
    )
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        scene=SimpleNamespace(env_origins=torch.tensor([[1.0, 1.0, 0.0]])),
        action_manager=SimpleNamespace(active_terms=["pink"], get_term=lambda _name: pink),
    )

    action = hold._reset_state_action(env)

    expected = [0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 1.0, 3.0, 4.0, 6.0, 0.0, 0.0, 1.0, 0.0, 0.4, 0.2]
    assert torch.allclose(action, torch.tensor([expected]))


def test_joint_positions_are_recorded_in_the_descriptor_order_across_arms() -> None:
    from i4h_arena.embodiments.recorders import JointPositionRecorder, JointPositionRecorderCfg

    def arm(names, values):
        return SimpleNamespace(data=SimpleNamespace(joint_names=names, joint_pos=torch.tensor([values])))

    env = SimpleNamespace(scene={"robot_1": arm(["a", "b"], [1.0, 2.0]), "robot_2": arm(["a", "b"], [3.0, 4.0])})
    both = JointPositionRecorder(JointPositionRecorderCfg(assets=("robot_1", "robot_2")), env)
    assert both.record_pre_step()[1].tolist() == [[1.0, 2.0, 3.0, 4.0]]

    reordered = JointPositionRecorder(JointPositionRecorderCfg(assets=("robot_1",), joint_names=("b", "a")), env)
    key, value = reordered.record_pre_step()
    assert key == "obs/joint_pos"
    assert value.tolist() == [[2.0, 1.0]]


def test_hold_holds_a_blank_scene_with_no_action_terms() -> None:
    from i4h_arena.policies.hold import HoldPolicy, HoldPolicyCfg

    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        action_manager=SimpleNamespace(total_action_dim=0, active_terms=[]),
    )
    env.unwrapped = env

    assert HoldPolicy(HoldPolicyCfg()).get_action(env, None).shape == (2, 0)


def test_metrics_and_simulator_logs_follow_the_reserved_run_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("I4H_RUN_DIR", str(tmp_path))
    evaluation = _configured_env_cfg(monkeypatch)
    assert evaluation.sim.log_dir == str(tmp_path / "simulator_logs")
    assert evaluation.recorders.dataset_export_dir_path == str(tmp_path / "metrics")
    assert evaluation.recorders.record_pre_step_flat_policy_observations is None
    dataset = _configured_env_cfg(monkeypatch, recorder_dataset_export_dir_path="/explicit/recording")
    assert not hasattr(dataset.recorders, "dataset_export_dir_path")


class NewtonCfg:
    """Stands in for isaaclab_newton's physics class, which the backend check matches by name."""


class SolverCfg:
    """A physics class the backend check does not know."""


def test_a_recording_run_records_the_physics_it_was_built_with(monkeypatch, tmp_path, capsys):
    from isaaclab_arena.utils.physics_backend import PhysicsBackend

    sidecar = tmp_path / "run.json"
    sidecar.write_text(json.dumps({"physics_preset": "newton"}))
    monkeypatch.setenv("I4H_RECORDING_METADATA", str(sidecar))
    env_cfg = _configured_env_cfg(
        monkeypatch, physics=NewtonCfg(), presets=PhysicsBackend.NEWTON, recorder_dataset_export_dir_path="runs/x"
    )

    assert json.loads(sidecar.read_text()) == {"physics_preset": "newton", "physics_backend": "newton"}
    term = env_cfg.recorders.record_physics_backend
    assert (term.preset, term.backend) == ("newton", "newton")
    assert type(term.preset) is str
    # record_demos.py records with the copy, which carries the term too.
    assert env_cfg.demo_recorder_config.record_physics_backend.backend == "newton"
    assert "[i4h] physics backend: newton" in capsys.readouterr().out


def test_an_unrecorded_run_keeps_the_physics_term_for_its_metrics(monkeypatch):
    monkeypatch.delenv("I4H_RECORDING_METADATA", raising=False)
    env_cfg = _configured_env_cfg(monkeypatch, physics=NewtonCfg())
    assert env_cfg.recorders.record_pre_step_flat_policy_observations is None
    assert env_cfg.recorders.record_physics_backend.preset is None
    assert env_cfg.recorders.record_physics_backend.backend == "newton"


def test_arena_camera_demo_recorder_gets_the_physics_term(monkeypatch):
    monkeypatch.delenv("I4H_RECORDING_METADATA", raising=False)
    # The fixture's string stands for a config this callback cannot extend; it is left alone.
    untouched = _configured_env_cfg(monkeypatch, physics=NewtonCfg(), camera_obs="cameras")
    assert untouched.demo_recorder_config == "arena demo recorder"

    demo = SimpleNamespace(dataset_export_dir_path="/tmp/demos")
    env_cfg = _configured_env_cfg(monkeypatch, physics=NewtonCfg(), camera_obs="cameras", demo_recorder_config=demo)
    assert env_cfg.demo_recorder_config is demo
    assert demo.record_physics_backend.backend == "newton"


@pytest.mark.parametrize("sidecar", [None, "missing"])
def test_a_run_without_launcher_metadata_writes_none(monkeypatch, tmp_path, sidecar):
    if sidecar is None:
        monkeypatch.delenv("I4H_RECORDING_METADATA", raising=False)
    else:
        monkeypatch.setenv("I4H_RECORDING_METADATA", str(tmp_path / sidecar / "run.json"))
    env_cfg = _configured_env_cfg(monkeypatch, physics=NewtonCfg())
    assert env_cfg.recorders.record_physics_backend.backend == "newton"
    assert list(tmp_path.iterdir()) == []


def test_an_unknown_physics_class_is_named_in_the_log(monkeypatch, capsys):
    monkeypatch.delenv("I4H_RECORDING_METADATA", raising=False)
    env_cfg = _configured_env_cfg(monkeypatch, physics=SolverCfg())
    assert env_cfg.recorders.record_physics_backend.backend is None
    assert "[i4h] physics backend: unknown (SolverCfg)" in capsys.readouterr().out


@pytest.mark.parametrize("damage", ["invalid", "unwritable"])
def test_unwritable_run_metadata_warns_and_still_builds(monkeypatch, tmp_path, capsys, damage):
    sidecar = tmp_path / "run.json"
    sidecar.write_text("{" if damage == "invalid" else "{}")
    if damage == "unwritable":
        # The lock file cannot be created beside it.
        (tmp_path / ".run-metadata.lock").mkdir()
    monkeypatch.setenv("I4H_RECORDING_METADATA", str(sidecar))
    env_cfg = _configured_env_cfg(monkeypatch, physics=NewtonCfg())
    assert env_cfg.recorders.record_physics_backend.backend == "newton"
    assert "[i4h] warning: could not record the physics backend in" in capsys.readouterr().out


def test_tablecloth_cameras_are_recorded_as_obs_datasets() -> None:
    from i4h_arena.embodiments.recorders import CameraImageRecorder
    from i4h_arena.envcfg.tablecloth.environment import TableclothEmbodiment

    embodiment = object.__new__(TableclothEmbodiment)
    embodiment.joint_names = ()
    embodiment.camera_names = ("front_camera", "left_wrist_camera", "right_wrist_camera")
    recorders = embodiment.get_recorder_term_cfg()

    cameras = {name: getattr(recorders, f"record_{name}") for name in ("front", "left_wrist", "right_wrist")}
    assert {name: cfg.term for name, cfg in cameras.items()} == {
        "front": "front_camera",
        "left_wrist": "left_wrist_camera",
        "right_wrist": "right_wrist_camera",
    }
    image = torch.zeros((1, 4, 6, 3), dtype=torch.uint8)
    env = SimpleNamespace(obs_buf={"camera_images": {"front_camera": image}})
    key, value = CameraImageRecorder(cameras["front"], env).record_pre_step()
    assert key == "obs/front"
    assert value.dtype == torch.uint8 and value.shape == (1, 4, 6, 3)

    # --no-cameras: the scene has no camera, so no camera is recorded
    embodiment.camera_names = ()
    assert not hasattr(embodiment.get_recorder_term_cfg(), "record_front")
