# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the i4h Arena environments, surgical success terms and rule-based policies."""

from __future__ import annotations

import argparse
import json
import math
from types import SimpleNamespace

import pytest
import torch

from i4h_arena import environments
from i4h_arena.policies import _cartesian
from i4h_arena.policies._cartesian import ease_pose, nlerp, smoothstep

IDENTITY = torch.tensor([[0.0, 0.0, 0.0, 1.0]])


def _flags(environment: type) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    environment.add_cli_args(parser)
    return parser.parse_args([])


def test_every_scene_is_an_arena_environment_named_after_it() -> None:
    assert environments.ThreePsmChole.name == "three_psm_chole"
    assert environments.UltrasoundProbeReach.name == "ultrasound_probe_reach"


def test_scene_flags_reach_the_arena_builder_by_name() -> None:
    surgical = _flags(environments.ThreePsmChole)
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
        environments.ThreePsmChole().get_env(argparse.Namespace(num_envs=2))
    assert built == []  # Refused before the scene is built.
    environments.ThreePsmChole().get_env(argparse.Namespace(num_envs=1))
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
    arena_env = environments.ThreePsmChole().get_env(argparse.Namespace(episode_steps=episode_steps))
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
    arena_env = environments.ThreePsmChole().get_env(argparse.Namespace())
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


@pytest.mark.parametrize("physics_term", [None, "already set"])
def test_arena_camera_demo_recorder_gets_the_embodiments_joint_positions(monkeypatch, physics_term):
    # The G1 observes its camera in Arena's camera group, so record_demos.py records with Arena's
    # recorder. Without this term a keyboard recording has no obs/joint_pos and cannot be converted.
    from i4h_arena.embodiments.recorders import JointPositionRecorderCfg

    joints = JointPositionRecorderCfg(assets=("robot",))
    demo = SimpleNamespace(
        dataset_export_dir_path="/tmp/demos",
        record_pre_step_flat_policy_observations="arena observations",
        record_physics_backend=physics_term,
    )
    env_cfg = _configured_env_cfg(
        monkeypatch, camera_obs="cameras", demo_recorder_config=demo, extra_recorders={"record_joint_pos": joints}
    )

    assert demo.record_joint_pos.assets == ("robot",)
    assert demo.record_joint_pos is not joints
    assert demo.record_pre_step_flat_policy_observations == "arena observations"
    # A run without a requested dataset still records no observations of its own.
    assert env_cfg.recorders.record_joint_pos is None


def test_a_demo_recorder_with_its_own_joint_positions_keeps_them(monkeypatch):
    demo = SimpleNamespace(dataset_export_dir_path="/tmp/demos", record_joint_pos="arena joints")
    _configured_env_cfg(
        monkeypatch, camera_obs="cameras", demo_recorder_config=demo, extra_recorders={"record_joint_pos": "i4h joints"}
    )
    assert demo.record_joint_pos == "arena joints"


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
