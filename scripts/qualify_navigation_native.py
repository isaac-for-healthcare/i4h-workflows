#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native navigation lifecycle and complete continuation checks, one simulator at a time."""

from __future__ import annotations

import argparse
import json
import os
from argparse import Namespace
from contextlib import suppress
from pathlib import Path

import numpy as np


def comparison_error(reference, observed, step, quantity):
    """Reject nonfinite operands and overflow before reducing a discrepancy."""
    reference, observed = np.asarray(reference), np.asarray(observed)
    if reference.shape != observed.shape or reference.dtype != observed.dtype:
        raise ValueError(f"{quantity}: shape/dtype mismatch at step={step}")
    with np.errstate(over="ignore", invalid="ignore"):
        difference = np.abs(observed - reference)
    bad = ~(np.isfinite(reference) & np.isfinite(observed) & np.isfinite(difference))
    if bad.any():
        index = tuple(np.argwhere(bad)[0])
        raise ValueError(
            f"{quantity}: nonfinite at step={step} environment={index[0]} index={index[1:]} "
            f"reference={reference[index]} observed={observed[index]} discrepancy={difference[index]}"
        )
    return float(np.max(difference))


def validate_references(archive, steps, catheter_shape, robot_shape=None, catheter_dtype=None, robot_dtype=None):
    for key, shape in (("trajectory", catheter_shape), ("robot_trajectory", robot_shape)):
        if shape is None:
            continue
        if key not in archive:
            raise ValueError(f"missing {key} reference")
        value = archive[key]
        expected_dtype = catheter_dtype if key == "trajectory" else robot_dtype
        if expected_dtype is not None and value.dtype != expected_dtype:
            raise ValueError(f"invalid {key} reference dtype: {value.dtype}; expected {expected_dtype}")
        if value.shape != (steps, *shape) or value.dtype.kind != "f" or steps < 1:
            raise ValueError(f"invalid {key} reference shape/dtype/length: {value.shape}, {value.dtype}")
        for step, row in enumerate(value):
            comparison_error(row, row, step, key)


def robot_commands(env):
    if "robot" not in env.scene.articulations:
        return {}
    robot = env.scene["robot"]
    command = robot.actuators.target_command
    result = {
        name: value.cpu().numpy().copy()
        for name, value in {
            "robot_velocity": robot.data.joint_vel.torch,
            "robot_position_target": command.position.torch,
            "robot_velocity_target": command.velocity.torch,
        }.items()
    }
    pending = env.i4h.capture_continuation().get("proxy_feedback_v1")
    if pending is not None:
        result["proxy_reactions"] = pending.copy()
    for index, system in enumerate(env.i4h.systems):
        if getattr(system, "contact_count", None) is not None:
            result[f"contact_count_{index}"] = system.contact_count.numpy().copy()
    return result


def validate_loaded_sample(sample, step):
    counts = [value for key, value in sample.items() if key.startswith("contact_count_")]
    if not counts or not np.all(sum(counts) > 0):
        raise ValueError(f"loaded qualification requires sustained vessel contact at step={step}")
    reactions = sample.get("proxy_reactions")
    if (
        reactions is None
        or not np.isfinite(reactions).all()
        or not np.all(np.any(reactions != 0, axis=tuple(range(1, reactions.ndim))))
    ):
        raise ValueError(f"loaded qualification requires finite nonzero proxy reactions at step={step}")


def equal(left, right, prefix=""):
    assert left.keys() == right.keys(), prefix
    for key, value in left.items():
        name = f"{prefix}/{key}"
        if isinstance(value, dict):
            equal(value, right[key], name)
        else:
            assert value.shape == right[key].shape and value.dtype == right[key].dtype, name
            assert value.tobytes() == right[key].tobytes(), name


def finalize_result(result):
    """Exact snapshots alone do not qualify subsequent continuation trajectories."""
    failures = [
        name
        for name in (
            "same_process_trajectory_exact",
            "fresh_trajectory_exact",
            "same_process_commands_exact",
            "fresh_commands_exact",
        )
        if name in result and not result[name]
    ]
    failures.extend(
        name
        for name in ("same_process_robot_max_abs_rad", "fresh_robot_max_abs_rad")
        if name in result and result[name] != 0.0
    )
    if failures:
        result.update(passed=False, continuation_failures=failures)
    return result


def close_qualification(app, result):
    """Isaac Sim fast shutdown exits inside close, so pass its status explicitly."""
    exit_code = 0 if result.get("passed", False) else 1
    with suppress(SystemExit):
        app.close(exit_code=exit_code)
    if exit_code:
        raise SystemExit(exit_code)


def source_revisions(driver_path):
    import hashlib
    import importlib.metadata
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    import i4h_physics

    numerical = Path(i4h_physics.__file__).resolve().parent
    import importlib.util

    package_paths = {}
    source_fingerprints = {}
    for name in ("i4h_physics", "i4h_endoluminal", "i4h_surgical", "i4h_assessment", "i4h_host", "i4h_isaaclab"):
        spec = importlib.util.find_spec(name)
        location = Path(spec.origin).resolve().parent
        package_paths[name] = str(location)
        digest = hashlib.sha256()
        for path in sorted(location.rglob("*.py")):
            digest.update(str(path.relative_to(location)).encode())
            digest.update(path.read_bytes())
        source_fingerprints[name] = digest.hexdigest()
    return dict(
        workflow_revision=subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        numerical_revision=subprocess.check_output(
            ["git", "-C", str(numerical), "rev-parse", "HEAD"], text=True
        ).strip(),
        tracked_changes=subprocess.check_output(
            ["git", "-C", str(root), "diff", "--name-only", "HEAD"], text=True
        ).splitlines(),
        numerical_tracked_changes=subprocess.check_output(
            ["git", "-C", str(numerical), "status", "--porcelain"], text=True
        ).splitlines(),
        workflow_status=subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain"], text=True
        ).splitlines(),
        imports=package_paths,
        source_fingerprints=source_fingerprints,
        dependencies={dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()},
        launch_arguments=sys.argv,
        gpu_configuration=subprocess.check_output(["nvidia-smi", "-q"], text=True),
        driver_sha256=hashlib.sha256(Path(driver_path).read_bytes()).hexdigest(),
    )


def read_initial_state(path, device):
    """Read the same initial-state payload used by numerical demo replay."""
    from isaaclab.utils.datasets import HDF5DatasetFileHandler

    handler = HDF5DatasetFileHandler()
    handler.open(str(path))
    try:
        return handler.load_episode("demo_0", device=device).get_initial_state()
    finally:
        handler.close()


def read_recording(path):
    from i4h_arena.medical.navigation_continuation import numpy_bundle

    return numpy_bundle(read_initial_state(path, "cpu")["navigation"])


def write_recording(snapshot, path, scene_state=None):
    """Persist one selected episode with Lab's normal HDF5 dataset schema."""
    import torch
    from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler

    def row(value):
        if isinstance(value, dict):
            return {key: row(item) for key, item in value.items()}
        if len(value) != 1:
            raise ValueError("persist exactly one selected episode")
        return torch.from_numpy(np.asarray(value[0]).copy())

    episode = EpisodeData()
    episode.add("initial_state", {**(scene_state or {}), "navigation": row(snapshot)})
    episode.pre_export()
    handler = HDF5DatasetFileHandler()
    handler.create(str(path), env_name="numerical_navigation_qualification")
    try:
        handler.write_episode(episode)
    finally:
        handler.close()
    return read_recording(path)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--workflow", default="endoluminal_navigation")
    parser.add_argument("--worlds", type=int, choices=(1, 2, 4, 8, 16), default=1)
    parser.add_argument("--patient-twin", action="append")
    parser.add_argument("--fluoro-device", choices=("auto", "cuda", "vulkan"), default="auto")
    parser.add_argument("--vessel-contrast", action="store_true")
    parser.add_argument("--visible", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--resume-world", type=int, help="restore the single recorded episode into this destination world"
    )
    parser.add_argument("--reconstruct", action="store_true")
    parser.add_argument("--moving-arm", action="store_true")
    parser.add_argument("--loaded-destination", action="store_true")
    parser.add_argument("--continuation-steps", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.continuation_steps < 1:
        parser.error("--continuation-steps must be positive")
    if args.resume_world is not None and (args.resume is None or not 0 <= args.resume_world < args.worlds):
        parser.error("--resume-world requires --resume and an index inside --worlds")
    if args.patient_twin and len(args.patient_twin) not in (1, args.worlds):
        parser.error("patient-twin must be given once or once per environment")
    if args.patient_twin and len(args.patient_twin) == 1:
        args.patient_twin = args.patient_twin[0]
    # A standalone replay must reconstruct the selected patient's padded
    # geometry, material parameters and mount, just like run_workflow.py.
    replay_file = None
    if args.resume and args.resume.suffix == ".hdf5" and args.worlds == 1:
        from i4h_common.navigation_replay import episode_configuration

        replay_file = str(args.resume.resolve())
        patient = episode_configuration(replay_file)["patient_twin_manifest"]
        if args.patient_twin and str(Path(args.patient_twin).resolve()) != patient:
            parser.error("--patient-twin differs from the recorded episode")
        args.patient_twin = patient
    fluoro_device = None
    if args.patient_twin:
        from native_fluoro_bootstrap import resolve_device

        fluoro_device = resolve_device(args.fluoro_device)
    os.environ["I4H_WORKFLOWS"] = str(Path(__file__).resolve().parents[1])
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaaclab.app import AppLauncher

    cli = Namespace(
        num_envs=args.worlds,
        seed=42,
        headless=not args.visible,
        visualizer="kit" if args.visible else "none",
        device="cuda:0",
        enable_cameras=True,
        presets="newton",
        no_cameras=False,
        solve_relations=False,
        catheter_backend="numerical",
        patient_twin=args.patient_twin,
        navigation_replay_file=replay_file,
        fluoro_backend=None,
        fluoro_device=fluoro_device,
        vessel_contrast=args.vessel_contrast,
        episode_steps=600,
    )
    app = AppLauncher(cli).app
    import gymnasium as gym
    import torch

    from i4h_arena.scenes.base import load_scene

    result = dict(
        workflow=args.workflow,
        worlds=args.worlds,
        patient=args.patient_twin,
        visible=args.visible,
        resume_world=args.resume_world,
        fluoro_device=fluoro_device,
        vessel_contrast=args.vessel_contrast,
        warmup_control_steps=0 if args.resume else args.warmup,
        **source_revisions(__file__),
    )
    try:
        scene = load_scene(args.workflow, cli, register_assets=False)

        def configure(cfg):
            cfg.recorders = None
            return cfg

        gym_id, cfg = scene.gym_spec(config_transform=configure)
        env = gym.make(gym_id, cfg=cfg).unwrapped
        try:
            with torch.inference_mode():
                env.reset(seed=42)
                result["active_visualizers"] = [type(item).__name__ for item in env.sim.visualizers]
                if args.visible:
                    assert (
                        "KitVisualizer" in result["active_visualizers"]
                    ), "visible check requires an active Kit viewport"
                action = torch.tensor([0.009, 0.2, 0.15, 0.12], device=env.device).repeat(args.worlds, 1)

                actions = action.unsqueeze(0).repeat(args.continuation_steps, 1, 1)
                if args.moving_arm:
                    drive = env.action_manager.get_term("catheter")
                    if not hasattr(drive, "_approach"):
                        raise ValueError("--moving-arm requires a mounted arm")
                    for index in range(args.continuation_steps):
                        actions[index, :, :3] *= 1.0 if (index // 15) % 2 == 0 else -1.0

                def observation_arrays(value, ids=None):
                    if isinstance(value, dict):
                        return {key: observation_arrays(item, ids) for key, item in value.items()}
                    array = value.detach().cpu().numpy().copy()
                    return array if ids is None else array[ids]

                if args.resume:
                    recorded = args.resume.suffix == ".hdf5"
                    archive = np.load(args.resume.with_suffix(".npz") if recorded else args.resume)
                    if "actions" in archive:
                        recorded_actions = archive["actions"]
                        if (
                            recorded_actions.shape != (args.continuation_steps, 1, action.shape[-1])
                            or not np.isfinite(recorded_actions).all()
                        ):
                            raise ValueError("incompatible recorded action sequence")
                        actions = torch.as_tensor(recorded_actions, device=env.device).repeat(1, args.worlds, 1)
                    catheter_shape = tuple(env.scene["catheter"].data.positions_world_m.shape)
                    robot_shape = None
                    if "robot" in env.scene.articulations:
                        robot_shape = tuple(env.scene["robot"].data.joint_pos.torch.shape)
                    if args.resume_world is not None:
                        catheter_shape = (1, *catheter_shape[1:])
                        if robot_shape is not None:
                            robot_shape = (1, *robot_shape[1:])
                    validate_references(
                        archive,
                        args.continuation_steps,
                        catheter_shape,
                        robot_shape,
                        env.scene["catheter"].data.positions_world_m.cpu().numpy().dtype,
                        None if robot_shape is None else env.scene["robot"].data.joint_pos.torch.cpu().numpy().dtype,
                    )
                    extra_references = robot_commands(env)
                    for key, value in extra_references.items():
                        shape = (1, *value.shape[1:]) if args.resume_world is not None else value.shape
                        if key not in archive or archive[key].shape != (args.continuation_steps, *shape):
                            raise ValueError(f"missing or incompatible {key} reference")
                        if archive[key].dtype != value.dtype:
                            raise ValueError(f"incompatible {key} reference dtype")
                        for step, row in enumerate(archive[key]):
                            comparison_error(row, row, step, key)
                    bundle = {
                        family: {
                            key.split("__", 1)[1]: archive[key]
                            for key in archive.files
                            if key.startswith(family + "__")
                        }
                        for family in ("numerical", "host")
                    }
                    bundle["identity"] = archive["identity"]
                    if recorded:
                        bundle = read_recording(args.resume)
                        result["persisted_recording_replay"] = True
                    ids = None if args.resume_world is None else [args.resume_world]
                    peers = np.setdiff1d(np.arange(args.worlds), ids) if ids is not None else []
                    if args.loaded_destination:
                        loading_action = action.clone()
                        loading_action[:, 2] = 0.8
                        for _ in range(max(args.warmup, 30)):
                            env.step(loading_action)
                        load = env.capture_complete_state()["numerical"].get("proxy_feedback_v1")
                        if load is None or not np.isfinite(load).all() or not np.any(load):
                            raise ValueError("loaded destination requires finite nonzero proxy reactions")
                        result["destination_force_norm_max_N"] = float(np.linalg.norm(load[..., :3], axis=-1).max())
                        result["destination_torque_norm_max_Nm"] = float(np.linalg.norm(load[..., 3:], axis=-1).max())
                    before_restore = env.capture_complete_state() if len(peers) else None
                    if replay_file:
                        initial = read_initial_state(replay_file, env.device)
                        env.reset_to(initial, torch.tensor([0], device=env.device), is_relative=True)
                        result["scene_reset_to"] = True
                    else:
                        env.restore_complete_state(bundle, ids)
                    equal(bundle, env.capture_complete_state(ids))
                    if before_restore is not None:
                        after_restore = env.capture_complete_state()
                        for family in ("numerical", "host"):
                            for key, value in before_restore[family].items():
                                assert value[peers].tobytes() == after_restore[family][key][peers].tobytes(), key
                        result["replay_peers_unchanged"] = True
                    result["fresh_state_roundtrip"] = True
                    expected = {}
                    for key in archive.files:
                        if key.startswith("observation__"):
                            parts = key.split("__")[1:]
                            target = expected
                            for part in parts[:-1]:
                                target = target.setdefault(part, {})
                            target[parts[-1]] = archive[key]
                    if expected:
                        equal(expected, observation_arrays(env.observation_manager.compute(update_history=False), ids))
                        result["fresh_observation_roundtrip"] = True
                    errors = []
                    robot_errors = []
                    robot_joint_errors = None
                    command_errors = {key: [] for key in extra_references}
                    for index, expected in enumerate(archive["trajectory"]):
                        env.step(actions[index])
                        actual = env.scene["catheter"].data.positions_world_m.cpu().numpy().copy()
                        if ids is not None:
                            actual = actual[ids]
                        errors.append(comparison_error(expected, actual, index, "catheter"))
                        sample = robot_commands(env)
                        if args.loaded_destination:
                            validate_loaded_sample(
                                {key: value if ids is None else value[ids] for key, value in sample.items()}, index
                            )
                        for key, value in sample.items():
                            observed = value if ids is None else value[ids]
                            command_errors[key].append(comparison_error(archive[key][index], observed, index, key))
                        if "robot_trajectory" in archive:
                            joints = env.scene["robot"].data.joint_pos.torch.cpu().numpy()
                            if ids is not None:
                                joints = joints[ids]
                            difference = np.abs(joints - archive["robot_trajectory"][index])
                            robot_errors.append(
                                comparison_error(archive["robot_trajectory"][index], joints, index, "robot")
                            )
                            per_joint = np.max(difference, axis=0)
                            robot_joint_errors = (
                                per_joint if robot_joint_errors is None else np.maximum(robot_joint_errors, per_joint)
                            )
                    result["fresh_command_errors_by_step"] = command_errors
                    result["fresh_commands_exact"] = all(
                        error == 0 for values in command_errors.values() for error in values
                    )
                    result["fresh_first_divergence_step"] = next(
                        (
                            index
                            for index in range(len(errors))
                            if errors[index] != 0
                            or any(values[index] != 0 for values in command_errors.values())
                            or (robot_errors and robot_errors[index] != 0)
                        ),
                        None,
                    )
                    result["fresh_trajectory_errors_by_step_m"] = errors
                    if robot_errors:
                        result["fresh_robot_max_abs_rad"] = max(robot_errors)
                        result["fresh_robot_errors_by_step"] = robot_errors
                        names = env.scene["robot"].joint_names
                        result["fresh_robot_joint_errors"] = dict(
                            zip(names, map(float, robot_joint_errors), strict=True)
                        )
                    result.update(
                        fresh_trajectory_exact=max(errors) == 0, fresh_trajectory_max_abs_m=max(errors), passed=True
                    )
                    return
                for _ in range(args.warmup):
                    env.step(action)
                if args.loaded_destination:
                    loading_action = action.clone()
                    loading_action[:, 2] = 0.8
                    for _ in range(30):
                        env.step(loading_action)

                if args.moving_arm:
                    drive = env.action_manager.get_term("catheter")
                    pos, quat = drive._flange_pose_world()
                    frame = drive._proximal_frame()
                    if frame is None:
                        raise ValueError("moving fixture requires the patient's insertion frame")
                    tangent = frame[2]
                    tangent = tangent / torch.linalg.vector_norm(tangent, dim=-1, keepdim=True)
                    drive._approach.reset()
                    drive._approach.latch(pos, quat, pos + 0.002 * tangent, quat)
                    initial_flange = pos.clone()
                    initial_joints = env.scene["robot"].data.joint_pos.torch.clone()
                    env.step(action)
                    assert not drive._approach.parked.any(), "checkpoint must be during arm motion"

                drive = env.action_manager.get_term("catheter")
                if hasattr(drive, "_approach"):
                    result["approach_parked_after_warmup"] = bool(drive._approach.parked.all())
                expected_observation = observation_arrays(env.observation_manager.compute(update_history=False))
                before = env.capture_complete_state()
                saved = env.capture_complete_state([args.worlds // 2])
                pending = saved["numerical"].get("proxy_feedback_v1")
                if pending is not None:
                    assert np.isfinite(pending).all() and np.any(
                        pending
                    ), "proxy checkpoint must carry a finite nonzero load"
                    result["proxy_pending_force_norm_max"] = float(np.linalg.norm(pending[..., :3], axis=-1).max())
                    result["proxy_pending_torque_norm_max"] = float(np.linalg.norm(pending[..., 3:], axis=-1).max())

                def selected_row(value):
                    if isinstance(value, dict):
                        return {key: selected_row(item) for key, item in value.items()}
                    return value[args.worlds // 2].detach().cpu().clone()

                scene_state = selected_row(env.scene.get_state(is_relative=True))
                equal(saved, write_recording(saved, args.output.with_suffix(".hdf5"), scene_state))
                result["persisted_recording_roundtrip"] = True
                sensor_cfg = env.scene["fluoroscopy"].cfg
                gamma = sensor_cfg.dsa_gamma
                sensor_cfg.dsa_gamma = gamma + 0.1
                try:
                    env.restore_complete_state(before)
                except ValueError as error:
                    assert "configuration" in str(error)
                    result["configuration_mismatch_rejected"] = True
                else:
                    raise AssertionError("changed fluoroscopy configuration was accepted")
                finally:
                    sensor_cfg.dsa_gamma = gamma
                equal(before, env.capture_complete_state())
                trajectory = []
                robot_trajectory = []
                command_trajectory = {key: [] for key in robot_commands(env)}
                for index in range(args.continuation_steps):
                    env.step(actions[index])
                    for key, value in robot_commands(env).items():
                        command_trajectory[key].append(value)
                    trajectory.append(env.scene["catheter"].data.positions_world_m.cpu().numpy().copy())
                    if "robot" in env.scene.articulations:
                        robot_trajectory.append(env.scene["robot"].data.joint_pos.torch.cpu().numpy().copy())
                # A one-episode snapshot is serialized independently of batch size.
                flat = {
                    f"{family}__{key}": value
                    for family in ("numerical", "host")
                    for key, value in saved[family].items()
                }
                flat["identity"] = saved["identity"]
                selected = args.worlds // 2

                def add_observations(value, prefix="observation"):
                    for key, item in value.items():
                        name = f"{prefix}__{key}"
                        if isinstance(item, dict):
                            add_observations(item, name)
                        else:
                            flat[name] = item[selected : selected + 1]

                add_observations(expected_observation)
                flat["trajectory"] = np.stack([value[selected : selected + 1] for value in trajectory])
                for key, values in command_trajectory.items():
                    flat[key] = np.stack([value[selected : selected + 1] for value in values])
                flat["actions"] = actions.cpu().numpy()[:, selected : selected + 1]
                if robot_trajectory:
                    flat["robot_trajectory"] = np.stack([value[selected : selected + 1] for value in robot_trajectory])
                np.savez_compressed(args.output.with_suffix(".npz"), **flat)
                if args.moving_arm:
                    displacement = torch.linalg.vector_norm(drive._flange_pose_world()[0] - initial_flange, dim=-1)
                    excursion = (env.scene["robot"].data.joint_pos.torch - initial_joints).abs().amax(dim=-1)
                    result["flange_displacement_m"] = displacement.cpu().tolist()
                    result["joint_excursion_rad"] = excursion.cpu().tolist()
                    assert torch.all(displacement >= 0.0001), "insufficient flange motion"
                    assert torch.all(excursion > 1e-4), "insufficient joint excursion"
                    assert np.any(
                        before["host"]["robot_target_pos"] != before["host"]["robot_joint_pos"]
                    ), "checkpoint must be in motion"
                if args.loaded_destination:
                    counts = [
                        np.stack(values)
                        for key, values in command_trajectory.items()
                        if key.startswith("contact_count_")
                    ]
                    assert counts and np.all(sum(counts) > 0), "sustained vessel contact is required"
                    result["contact_counts_by_step"] = sum(counts).tolist()
                    if "proxy_reactions" in command_trajectory:
                        reactions = np.stack(command_trajectory["proxy_reactions"])
                        assert np.isfinite(reactions).all() and np.all(
                            np.any(reactions != 0, axis=tuple(range(2, reactions.ndim)))
                        ), "nonzero proxy reactions required"
                        result["proxy_force_norm_by_step_N"] = np.linalg.norm(reactions[..., :3], axis=-1).tolist()
                    result["proxy_torque_norm_by_step_Nm"] = np.linalg.norm(reactions[..., 3:], axis=-1).tolist()
                env.restore_complete_state(before)
                equal(before, env.capture_complete_state())
                result["exact_state_roundtrip"] = True
                restored_observation = observation_arrays(env.observation_manager.compute(update_history=False))
                equal(expected_observation, restored_observation)
                result["exact_observation_roundtrip"] = True
                trajectory_errors = []
                robot_errors = []
                command_errors = {key: [] for key in command_trajectory}
                for index, expected in enumerate(trajectory):
                    env.step(actions[index])
                    actual = env.scene["catheter"].data.positions_world_m.cpu().numpy().copy()
                    for key, value in robot_commands(env).items():
                        command_errors[key].append(comparison_error(command_trajectory[key][index], value, index, key))
                    assert np.isfinite(actual).all()
                    trajectory_errors.append(comparison_error(expected, actual, index, "catheter"))
                    if robot_trajectory:
                        joints = env.scene["robot"].data.joint_pos.torch.cpu().numpy()
                        robot_errors.append(comparison_error(robot_trajectory[index], joints, index, "robot"))
                result["same_process_first_divergence_step"] = next(
                    (
                        index
                        for index in range(len(trajectory_errors))
                        if trajectory_errors[index] != 0
                        or any(values[index] != 0 for values in command_errors.values())
                        or (robot_errors and robot_errors[index] != 0)
                    ),
                    None,
                )
                result["same_process_command_errors_by_step"] = command_errors
                result["same_process_commands_exact"] = all(
                    error == 0 for values in command_errors.values() for error in values
                )
                result["same_process_trajectory_exact"] = max(trajectory_errors) == 0.0
                result["same_process_trajectory_max_abs_m"] = max(trajectory_errors)
                if robot_errors:
                    result["same_process_robot_max_abs_rad"] = max(robot_errors)
                ids = torch.tensor([args.worlds // 2], device=env.device)
                peer_before = env.capture_complete_state()
                env._reset_idx(ids)
                peer_after = env.capture_complete_state()
                for family in ("numerical", "host"):
                    for key, value in peer_before[family].items():
                        peers = np.arange(args.worlds) != args.worlds // 2
                        assert value[peers].tobytes() == peer_after[family][key][peers].tobytes(), f"reset peer {key}"
                env.restore_complete_state(saved, ids)
                equal(saved, env.capture_complete_state(ids))
                result["selected_reset_restore"] = True
                limit_state = env.capture_complete_state()
                drive = env.action_manager.get_term("catheter")
                limit = float(drive.cfg.max_tip_bend_rad)
                for sign in (1.0, -1.0):
                    drive._tip_bend_angle.fill_(sign * (limit - 1e-4))
                    env.step(torch.full_like(action, sign * 1000.0))
                    assert torch.all(drive._processed_actions[:, 0].abs() <= drive.cfg.max_insertion_velocity_mps)
                    assert torch.allclose(drive._tip_bend_angle, torch.full_like(drive._tip_bend_angle, sign * limit))
                result["native_rate_and_bend_limits"] = True
                env.restore_complete_state(limit_state)
                pre_terminal = env.capture_complete_state()
                env.episode_length_buf[ids] = env.max_episode_length - 1
                # Force a timeout fixture without violating the tracker's
                # consecutive-step invariant for patient tasks.
                if env.progress_tracker is not None:
                    env.progress_tracker._last_processed_step[ids] = env.max_episode_length - 1
                env.step(action)
                terminal = env.extras["navigation_terminal"]
                assert torch.any(terminal["env_ids"] == ids[0])
                assert torch.all(terminal["episode_length"] == env.max_episode_length)
                assert env.episode_length_buf[ids[0]] == 0
                assert not torch.equal(terminal["points"][0], env.scene["catheter"].data.positions_world_m[ids[0]])
                result["terminal_before_reset"] = True
                env.restore_complete_state(pre_terminal)

                if args.reconstruct:
                    complete = env.capture_complete_state()
                    env.sim.reset(soft=False)
                    env.restore_complete_state(complete)
                    equal(complete, env.capture_complete_state())
                    env.step(action)
                    result["reconstruction_roundtrip"] = True
                from PIL import Image

                from i4h_arena.medical.fluoroscopy_sources import bind_fluoroscopy_sources

                bind_fluoroscopy_sources(env)
                sensor = env.scene["fluoroscopy"]
                sensor.update(0.0, force_recompute=True)
                Image.fromarray(sensor.data.output["rgb"][0].cpu().numpy()).save(args.output.with_suffix(".png"))
                if args.visible:
                    env.sim.set_camera_view(eye=(2.45, -1.65, 1.65), target=(-0.25, 0.12, 0.78))
                    import carb

                    from i4h_arena.devices.catheter import CatheterKeyboard, CatheterKeyboardCfg

                    keyboard = CatheterKeyboard(CatheterKeyboardCfg(sim_device=env.device))
                    # Exercise Kit's event fallback explicitly; physical key polling
                    # requires an operator and is reported separately.
                    keyboard._buttons.clear()
                    for key, channel in (("W", 0), ("D", 1), ("C", 2), ("Q", 3)):
                        event = Namespace(
                            input=getattr(carb.input.KeyboardInput, key), type=carb.input.KeyboardEventType.KEY_PRESS
                        )
                        keyboard._on_keyboard_event(event)
                        command = keyboard.advance()
                        assert command[channel] > 0
                        env.step(command.repeat(args.worlds, 1))
                        event.type = carb.input.KeyboardEventType.KEY_RELEASE
                        keyboard._on_keyboard_event(event)
                        assert not torch.any(keyboard.advance())
                    result["keyboard_event_path"] = True
                    result["keyboard_hardware_input_tested"] = False
                    del keyboard
                    from omni.kit.viewport.utility import get_active_viewport
                    from omni.kit.widget.viewport.capture import FileCapture

                    for _ in range(8):
                        app.update()
                    # Give evidence capture an explicit camera. The active Kit
                    # perspective camera can retain an unrelated default pose
                    # after the host reconstructs its Fabric bindings.
                    from pxr import Gf, UsdGeom

                    camera = UsdGeom.Camera.Define(env.sim.stage, "/QualificationCamera")
                    camera.GetFocalLengthAttr().Set(35.0)
                    transform = UsdGeom.Xformable(camera.GetPrim())
                    transform.ClearXformOpOrder()
                    transform.AddTransformOp().Set(
                        Gf.Matrix4d()
                        .SetLookAt(Gf.Vec3d(2.45, -1.65, 1.65), Gf.Vec3d(-0.25, 0.12, 0.78), Gf.Vec3d(0, 0, 1))
                        .GetInverse()
                    )
                    viewport = get_active_viewport()
                    viewport.camera_path = camera.GetPath().pathString
                    for _ in range(8):
                        app.update()
                    viewport.schedule_capture(FileCapture(str(args.output.with_suffix(".viewport.png"))))
                    for _ in range(8):
                        app.update()
                result["passed"] = True
        finally:
            env.close()
    except BaseException as error:
        import traceback

        traceback.print_exc()
        result.update(passed=False, error=repr(error))
    finally:
        finalize_result(result)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        # Keep this inside finally: the fresh-process branch returns from try.
        close_qualification(app, result)


if __name__ == "__main__":
    main()
