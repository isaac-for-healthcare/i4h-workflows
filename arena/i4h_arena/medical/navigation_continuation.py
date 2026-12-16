# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Portable, selected-episode continuation for native navigation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import warp as wp
from isaaclab.managers import RecorderTerm

from i4h_common.catheter_backend import CONTINUATION_SCHEMA

from .navigation_settling import CONTROL_FIELDS, STATE_FIELDS, resolve_fields


def tensor_bundle(bundle):
    return {
        key: tensor_bundle(value) if isinstance(value, dict) else torch.from_numpy(value.copy())
        for key, value in bundle.items()
    }


def numpy_bundle(bundle):
    return {
        key: numpy_bundle(value) if isinstance(value, dict) else value.detach().cpu().numpy().copy()
        for key, value in bundle.items()
    }


class NavigationInitialStateRecorder(RecorderTerm):
    def record_post_reset(self, env_ids):
        return "initial_state/navigation", tensor_bundle(self._env.capture_complete_state(env_ids))


def _source_identity(env):
    if hasattr(env, "_navigation_source_identity"):
        return env._navigation_source_identity
    digest = hashlib.sha256()
    from importlib import import_module

    for name in ("i4h_physics", "i4h_endoluminal", "i4h_isaaclab", "i4h_host", "i4h_common"):
        root = Path(import_module(name).__file__).parent
        for file in sorted(root.rglob("*.py")):
            digest.update(str(file.relative_to(root)).encode())
            digest.update(file.read_bytes())
    arena = Path(__file__).resolve().parents[1]
    for name in (
        "medical/catheter.py",
        "medical/catheter_spec.py",
        "medical/catheter_asset.py",
        "medical/carm.py",
        "medical/catheter_drive.py",
        "medical/numerical_catheter.py",
        "medical/mounted_catheter.py",
        "embodiments/catheter.py",
        "embodiments/franka_catheter.py",
        "envcfg/endoluminal_navigation/numerical.py",
        "medical/navigation_continuation.py",
        "medical/navigation_parameters.py",
        "medical/navigation_settling.py",
        "medical/navigation_reward.py",
        "medical/navigation_goal.py",
        "medical/navigation_observation.py",
        "sensors/fluoroscopy.py",
        "medical/slang_fluoroscopy.py",
        "medical/fluoroscopy_display.py",
        "medical/fluoroscopy_sources.py",
        "medical/fluoroscopy_continuation.py",
        "medical/vessel_motion.py",
        "medical/numerical_vessel_motion.py",
        "medical/vessel_twin.py",
        "medical/patient_assignment.py",
        "envcfg/endoluminal_navigation/terms.py",
        "envcfg/endoluminal_navigation/task.py",
    ):
        digest.update(name.encode())
        digest.update((arena / name).read_bytes())
    env._navigation_source_identity = np.frombuffer(
        f"numerical:{CONTINUATION_SCHEMA}:{digest.hexdigest()}".encode(), np.uint8
    ).copy()
    return env._navigation_source_identity


EPISODE_CONFIG_BYTES = 1024 * 1024


def episode_configuration(env, world):
    """One independent episode's physics configuration and padded world layout."""
    spec = env.cfg.navigation_rod_spec
    values = asdict(spec)
    if spec.env_anatomies is not None:
        anatomy = asdict(spec.env_anatomies[world])
        values.update(anatomy)
    values.update(env_anatomies=None, num_envs=1)
    values.pop("device", None)
    # The spec precedes environment overrides and live solver controls. Save
    # the active launch counts so replay reconstructs the mechanics actually used.
    values["contact_coupling_iterations"] = int(env.i4h.physics.iterations)
    for system in env.i4h.systems:
        if type(system).__name__ == "RodPbd" and system.body.name == "lumen":
            values.update(vessel_sweeps=int(system.sweeps), vessel_pre_sweeps=int(system.pre_sweeps))
        elif type(system).__name__ == "GraphContainment" and system.body.name == "catheter":
            values["containment_passes"] = int(system.iterations)
    manifest = values["patient_twin_manifest"]
    values["patient_twin_sha256"] = hashlib.sha256(Path(manifest).read_bytes()).hexdigest() if manifest else None
    # A mixed batch resolves one common distal edge window. Preserve that
    # resolved window when reconstructing one episode without its batch peers.
    from .catheter_spec import rod_solver_cfg

    values["solver_overrides"] = {**values["solver_overrides"], "tip_num_edges": rod_solver_cfg(spec).tip_num_edges}
    if spec.wants_vessel:
        body = env.i4h.scene.body("lumen")
        values["lumen_padding"] = [body.count, body.tree.edges.shape[1], body.tree.bend_pairs.shape[1]]
    provider = getattr(env.scene["fluoroscopy"], "_vessel_provider", None)
    if provider is not None and hasattr(provider, "node_capacity"):
        values["contrast_padding"] = provider.node_capacity
    solver = env.cfg.sim.physics.solver_cfg
    # These are resolved when the component is configured, including launch
    # overrides. The authored rod spec may still carry different defaults.
    for name in ("coupling_solver", "coupling_iterations", "coupling_relaxation"):
        values[name] = getattr(solver, name, values[name])
    if getattr(solver, "mounts", None):
        offset = solver.mounts["catheter"]["offset"]
        values["mount_offset_override"] = offset["per_env"][world] if isinstance(offset, dict) else offset
    from .navigation_parameters import capture as capture_parameters

    values["model_parameters"] = capture_parameters(env.i4h.scene, world)
    from .fluoroscopy_continuation import configuration as sensor_configuration

    values["fluoroscopy_settings"] = sensor_configuration(env.scene["fluoroscopy"].cfg)
    return values


def configuration_rows(env):
    out = np.zeros((env.num_envs, EPISODE_CONFIG_BYTES), np.uint8)
    for world in range(env.num_envs):
        encoded = json.dumps(episode_configuration(env, world), sort_keys=True).encode()
        if len(encoded) >= EPISODE_CONFIG_BYTES:
            raise ValueError("navigation episode configuration exceeds continuation capacity")
        out[world, : len(encoded)] = np.frombuffer(encoded, np.uint8)
    return out


def configuration_identity(env):
    sensor_settings = dict(env.scene["fluoroscopy"].cfg.to_dict())
    sensor_settings.pop("slang_device_type", None)
    sensor_settings.pop("patient_twin_manifest", None)
    solver = getattr(getattr(getattr(env.cfg, "sim", None), "physics", None), "solver_cfg", None)
    coupling = {
        name: getattr(solver, name, None)
        for name in (
            "mounts",
            "coupling_mode",
            "coupling_solver",
            "coupling_iterations",
            "coupling_relaxation",
            "proxy_mode",
        )
    }
    result = []
    from .patient_twin import PatientTwin

    artifact_ids = getattr(env, "_navigation_artifact_ids", {})
    env._navigation_artifact_ids = artifact_ids
    for world in range(getattr(env, "num_envs", 1)):
        episode = episode_configuration(env, world) if hasattr(env.cfg, "navigation_rod_spec") else {}
        own_coupling = dict(coupling)
        if coupling["mounts"]:
            own_coupling["mounts"] = {}
            for name, mount in coupling["mounts"].items():
                offset = mount.get("offset")
                own_coupling["mounts"][name] = {
                    **mount,
                    "offset": offset["per_env"][world] if isinstance(offset, dict) else offset,
                }
        settings = json.dumps(
            {"sensor": sensor_settings, "coupling": own_coupling, "episode": episode}, sort_keys=True, default=str
        ).encode()
        digest = hashlib.sha256(_source_identity(env).tobytes() + settings)
        manifest = episode.get("patient_twin_manifest")
        if manifest:
            if manifest not in artifact_ids:
                artifact = hashlib.sha256(Path(manifest).read_bytes())
                for file in PatientTwin.load(manifest).artifacts.values():
                    if isinstance(file, Path) and file.is_file():
                        artifact.update(file.read_bytes())
                artifact_ids[manifest] = artifact.digest()
            digest.update(artifact_ids[manifest])
        result.append(np.frombuffer(f"numerical:{CONTINUATION_SCHEMA}:{digest.hexdigest()}".encode(), np.uint8).copy())
    return np.stack(result)


def selected_identities(env, ids):
    identities = configuration_identity(env)
    return identities[ids] if identities.ndim == 2 else np.repeat(identities[None], len(ids), axis=0)


def host_arrays(env):
    from .navigation_goal import hold_counter
    from .navigation_reward import REMAINING_ARC_ATTR

    catheter = env.scene["catheter"]
    drive = env.action_manager.get_term("catheter")
    carm = env.action_manager.get_term("carm_orbit")
    result = {
        "episode_length": env.episode_length_buf,
        "action": env.action_manager.action,
        "previous_action": env.action_manager.prev_action,
        # Capture the current tensor: arrival replaces this env attribute each evaluation.
        "arrival_hold": hold_counter(env),
    }
    if hasattr(getattr(env, "cfg", None), "navigation_rod_spec"):
        result["episode_configuration"] = configuration_rows(env)
    if not hasattr(env, "reward_buf"):
        env.reward_buf = torch.zeros(env.num_envs, device=env.device)
    if not hasattr(env, "reset_terminated"):
        env.reset_terminated = env.termination_manager.terminated
    if not hasattr(env, "reset_time_outs"):
        env.reset_time_outs = env.termination_manager.time_outs
    for name in ("reward_buf", "reset_buf", "reset_terminated", "reset_time_outs"):
        if hasattr(env, name):
            result[name] = getattr(env, name)
    for name in ("_episode_sum_buf", "_reward_buf", "_step_reward"):
        result[f"reward{name}"] = getattr(env.reward_manager, name)
    for name in ("_term_dones", "_last_episode_dones", "_truncated_buf", "_terminated_buf"):
        result[f"termination{name}"] = getattr(env.termination_manager, name)
    if not hasattr(env, REMAINING_ARC_ATTR):
        setattr(env, REMAINING_ARC_ATTR, torch.full((env.num_envs,), float("nan"), device=env.device))
    result["remaining_arc"] = getattr(env, REMAINING_ARC_ATTR)
    for label, owner, names in (
        ("ik", getattr(drive, "_ik", None), ("ee_pos_des", "ee_quat_des", "_command")),
        ("drive", drive, ("_raw_actions", "_processed_actions", "_tip_bend_angle")),
        ("carm", carm, ("_raw_actions", "_processed_actions", "_angle_rad", "_root_position", "_root_orientation")),
        ("catheter", catheter._data, ("insertion_m", "rotation_rad", "command")),
        ("rail", getattr(drive, "_rail", None), ("_arc_m", "_twist_rad", "_seed", "_seeded", "_orientation")),
        ("introducer", getattr(drive, "_introducer", None), ("_depth_m", "_prev_flange_pos", "_primed")),
        (
            "approach",
            getattr(drive, "_approach", None),
            (
                "_latched",
                "_elapsed_s",
                "_start_pos",
                "_start_quat",
                "_target_pos",
                "_target_quat",
                "_command_pos",
                "_command_quat",
            ),
        ),
    ):
        if owner is not None:
            for name in names:
                result[f"{label}{name}"] = getattr(owner, name)
    coupled = env.i4h.physics.coupled
    if coupled is not None:
        # Physics portable continuation owns proxy loads and remaps their body
        # and per-world Aitken mapping identities. Raw arrays remain only in
        # same-allocation settling snapshots (navigation_settling.py).
        rigid = coupled.rigid
        for name in ("qacc_warmstart", "qfrc_applied", "xfrc_applied", "ctrl", "act", "time"):
            result[f"mj_{name}"] = wp.to_torch(getattr(rigid.mjw_data, name))
        for family, container, groups in (
            ("rigid_state", env.i4h.physics.state, STATE_FIELDS),
            ("rigid_control", env.i4h.physics.control, CONTROL_FIELDS),
        ):
            for name, value in resolve_fields(container, groups):
                result[f"{family}_{name}"] = wp.to_torch(value).view(env.num_envs, -1, *value.numpy().shape[1:])
        robot = env.scene["robot"]
        # Lab reset_to seeds commands from measured joints. The next scene
        # write submits these buffers over Newton's restored controls.
        command = robot.actuators.target_command
        result["robot_target_pos"] = command.position.torch
        result["robot_target_vel"] = command.velocity.torch
        result["robot_joint_pos"] = robot.data.joint_pos.torch
        result["robot_joint_vel"] = robot.data.joint_vel.torch
    tracker = env.progress_tracker
    if tracker is not None:
        result["progress_success"] = tracker._task_success
        result["progress_last_step"] = tracker._last_processed_step
        for index, runner in enumerate(tracker.runners):
            for family in ("current_predicate_index", "sequence_score", "sequence_complete"):
                for name, value in getattr(runner, family).items():
                    result[f"progress_{index}_{family}_{name}"] = value
        # This workflow has only the arrival predicate; reject unseen stateful
        # wrappers rather than silently omitting their counters.
        if any(runner._consecutive_step_requirements for runner in tracker.runners) or tracker._tracked_event_runners:
            raise ValueError("navigation continuation does not support additional temporal progress predicates")
    from .fluoroscopy_sources import bind_fluoroscopy_sources

    bind_fluoroscopy_sources(env)
    sensor = env.scene["fluoroscopy"]
    for name in ("_is_outdated", "_timestamp", "_timestamp_last_update", "_elapsed_since_update"):
        result[f"fluoroscopy{name}"] = wp.to_torch(getattr(sensor, name))
    result["fluoroscopy_frame_id"] = sensor._data.frame_id
    for name, value in sensor._data.output.items():
        result[f"fluoroscopy_output_{name}"] = value
    if sensor.cfg.backend == "slang":
        from .fluoroscopy_continuation import arrays

        result.update(arrays(sensor, env.num_envs))
    else:
        provider = sensor._carm_provider
        if hasattr(provider, "_pan_m"):
            if provider._pan_m is None:
                provider._pan_m = np.zeros(env.num_envs, np.float64)
            result["carm_pan"] = provider._pan_m
    provider = getattr(sensor, "_vessel_provider", None)
    if provider is not None and hasattr(provider, "continuation_arrays"):
        result.update(provider.continuation_arrays())
    return result


def ids_array(env, env_ids):
    if env_ids is None:
        return np.arange(env.num_envs)
    if isinstance(env_ids, slice):
        return np.arange(env.num_envs)[env_ids]
    return env_ids.detach().cpu().numpy() if isinstance(env_ids, torch.Tensor) else np.asarray(env_ids)


def capture(env, env_ids):
    env.i4h.sync_views()
    ids = ids_array(env, env_ids)
    host = {
        key: (value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value)[ids].copy()
        for key, value in host_arrays(env).items()
    }
    events = np.zeros((len(ids), 65536), np.uint8)
    if env.progress_tracker is not None:
        for row, world in enumerate(ids):
            encoded = json.dumps(
                [dict(asdict(event), env_idx=0) for event in env.progress_tracker._events[world]], sort_keys=True
            ).encode()
            if len(encoded) >= events.shape[1]:
                raise ValueError("navigation progress history exceeds continuation schema capacity")
            events[row, : len(encoded)] = np.frombuffer(encoded, np.uint8)
    host["progress_events"] = events
    return dict(
        identity=selected_identities(env, ids),
        numerical=env.i4h.capture_continuation(ids),
        host=host,
    )


def validate(env, bundle, env_ids=None):
    ids = ids_array(env, env_ids)
    if set(bundle) != {"identity", "numerical", "host"}:
        raise ValueError("navigation continuation schema mismatch")
    expected = selected_identities(env, ids)
    actual = np.asarray(bundle["identity"])
    if actual.dtype != expected.dtype or actual.shape != expected.shape or actual.tobytes() != expected.tobytes():
        raise ValueError(
            "navigation continuation backend/schema/source/configuration/anatomy mismatch: requested numerical replay "
            "must use the recording's numerical backend, original anatomy and matching Workflows/Numerical Sim checkout; "
            "restore the recorded revisions and configuration before replaying"
        )
    env.i4h.validate_continuation(bundle["numerical"], ids)
    destinations = host_arrays(env)
    if set(destinations) | {"progress_events"} != set(bundle["host"]):
        raise ValueError(
            f"navigation host continuation layout mismatch: "
            f"missing={set(destinations)-set(bundle['host'])}, "
            f"extra={set(bundle['host'])-set(destinations)-{'progress_events'}}"
        )
    for key, destination in destinations.items():
        like = destination.detach().cpu().numpy() if isinstance(destination, torch.Tensor) else destination
        source = np.asarray(bundle["host"][key])
        if key in {"robot_target_pos", "robot_target_vel"} and not np.isfinite(source).all():
            raise ValueError(f"navigation host nonfinite actuator command: {key}")
        if source.dtype != like.dtype or source.shape != (len(ids), *like.shape[1:]):
            raise ValueError(f"navigation host shape/dtype mismatch: {key}")
    display = bundle["host"].get("fluoroscopy_renderer_display")
    if display is not None:
        renderer = env.scene["fluoroscopy"]._renderer
        for row in display:
            renderer._decode_display(row)
    events = np.asarray(bundle["host"]["progress_events"])
    if events.dtype != np.uint8 or events.shape != (len(ids), 65536):
        raise ValueError("navigation progress event shape/dtype mismatch")
    from isaaclab_arena.progress_tracking.progress_tracker import PredicateEvent

    for row in events:
        data = row.tobytes().split(b"\0", 1)[0]
        for event in json.loads(data or b"[]"):
            PredicateEvent(**event)
    return ids, destinations


def restore(env, bundle, env_ids=None):
    ids, destinations = validate(env, bundle, env_ids)
    from .navigation_goal import invalidate_arrival_readout

    invalidate_arrival_readout(env)
    # Host scene assets are restored by reset_to before this boundary. Flush the
    # host's deferred solver cache reset before writing numerical history.
    device_ids = torch.as_tensor(ids, device=env.device)
    if env.i4h.physics.coupled is not None:
        robot = env.scene["robot"]
        robot.write_joint_state_to_sim(
            torch.as_tensor(bundle["host"]["robot_joint_pos"], device=env.device),
            torch.as_tensor(bundle["host"]["robot_joint_vel"], device=env.device),
            env_ids=device_ids,
        )
    env.sim.forward()
    for key, destination in destinations.items():
        if isinstance(destination, torch.Tensor):
            destination[device_ids] = torch.as_tensor(bundle["host"][key], device=destination.device)
        else:
            destination[ids] = bundle["host"][key]
    sensor = env.scene["fluoroscopy"]
    if getattr(getattr(sensor, "cfg", None), "backend", None) == "slang":
        from .fluoroscopy_continuation import restore as restore_fluoroscopy

        restore_fluoroscopy(sensor, env.num_envs, bundle["host"], ids)
    rail = getattr(env.action_manager.get_term("catheter"), "_rail", None)
    if rail is not None:
        rail.request_seed()
    env.action_manager.get_term("carm_orbit")._write_pose()
    env.i4h.restore_continuation(bundle["numerical"], ids)
    env.i4h.order_inputs()
    env.i4h.sync_views()
    if env.progress_tracker is not None:
        from isaaclab_arena.progress_tracking.progress_tracker import PredicateEvent

        for row, world in enumerate(ids):
            encoded = bundle["host"]["progress_events"][row].tobytes().split(b"\0", 1)[0]
            env.progress_tracker._events[world] = [
                PredicateEvent(**dict(event, env_idx=int(world))) for event in json.loads(encoded or b"[]")
            ]
    sensor = env.scene["fluoroscopy"]
    # The batch-wide lazy gate is derived from per-world refresh masks, so a
    # selected reset never changes an unrelated episode's saved continuation.
    sensor._data_dirty = bool(wp.to_torch(sensor._is_outdated).any().item())
    sensor.display_revision[ids] += 1
    if hasattr(getattr(sensor, "_renderer", None), "sync_display_state"):
        sensor._renderer.sync_display_state()
    env._task_progress_step = env.common_step_counter
    catheter = env.scene["catheter"]
    catheter._tip_bend_rad = env.action_manager.get_term("catheter")._tip_bend_angle
    catheter._refresh_positions()
    from .navigation_reward import TIP_STATE_CACHE_ATTR

    if hasattr(env, TIP_STATE_CACHE_ATTR):
        delattr(env, TIP_STATE_CACHE_ATTR)
