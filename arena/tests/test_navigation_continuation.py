# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host restoration validates before mutation and flushes host caches before numerical history."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from i4h_arena.medical import navigation_continuation as continuation


def test_recording_reconstructs_effective_coupling_after_launch_overrides_are_removed(monkeypatch):
    from i4h_arena.medical import fluoroscopy_continuation, navigation_parameters
    from i4h_arena.medical.catheter_spec import CatheterRodSpec, numerical_coupling_settings

    spec = CatheterRodSpec()
    effective = numerical_coupling_settings(
        spec,
        {
            "I4H_CATHETER_COUPLING": "proxy",
            "I4H_CATHETER_COUPLING_ITERATIONS": "3",
            "I4H_CATHETER_COUPLING_RELAXATION": "aitken",
        },
    )
    for variable in ("I4H_CATHETER_COUPLING", "I4H_CATHETER_COUPLING_ITERATIONS", "I4H_CATHETER_COUPLING_RELAXATION"):
        monkeypatch.delenv(variable, raising=False)
    env = SimpleNamespace(
        cfg=SimpleNamespace(
            navigation_rod_spec=spec,
            sim=SimpleNamespace(physics=SimpleNamespace(solver_cfg=SimpleNamespace(mounts=None, **effective))),
        ),
        i4h=SimpleNamespace(physics=SimpleNamespace(iterations=1), systems=[], scene=object()),
        scene={"fluoroscopy": SimpleNamespace(cfg=object())},
    )
    monkeypatch.setattr(navigation_parameters, "capture", lambda *args: {})
    monkeypatch.setattr(fluoroscopy_continuation, "configuration", lambda *args: {})
    values = continuation.episode_configuration(env, 0)
    values.pop("patient_twin_sha256")
    replay_spec = CatheterRodSpec(**values)
    assert numerical_coupling_settings(replay_spec, {}) == effective


def test_invalid_snapshot_does_not_forward_or_mutate_host(monkeypatch):
    value = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    calls = []
    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        i4h=SimpleNamespace(validate_continuation=lambda payload, ids: None),
        sim=SimpleNamespace(forward=lambda: calls.append("forward")),
    )
    monkeypatch.setattr(continuation, "configuration_identity", lambda env: np.array([1, 2, 3], np.uint8))
    monkeypatch.setattr(continuation, "host_arrays", lambda env: {"value": value})
    bundle = dict(
        identity=np.array([[1, 2, 3]], np.uint8),
        numerical={},
        host=dict(
            value=np.array([[7.0, 8.0]], np.float64),
            progress_events=np.zeros((1, 65536), np.uint8),
        ),
    )
    with pytest.raises(ValueError, match="shape/dtype"):
        continuation.restore(env, bundle, [1])
    assert not calls
    torch.testing.assert_close(value, torch.tensor([[1.0, 2.0], [3.0, 4.0]]))


def test_host_caches_are_flushed_before_selected_numerical_restore(monkeypatch):
    import warp as wp

    value = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    calls = []
    sensor = SimpleNamespace(
        display_revision=np.array([3, 7]),
        _is_outdated=wp.array([False, False], dtype=wp.bool, device="cpu"),
        _data_dirty=True,
    )
    catheter = SimpleNamespace(_refresh_positions=lambda: calls.append("refresh"))
    drive = SimpleNamespace(_tip_bend_angle=torch.zeros(2), _write_pose=lambda: calls.append("pose"))

    def numerical_restore(bundle, ids):
        assert value[1].tolist() == [7.0, 8.0]
        calls.append("numerical")

    component = SimpleNamespace(
        physics=SimpleNamespace(coupled=None),
        validate_continuation=lambda payload, ids: None,
        restore_continuation=numerical_restore,
        order_inputs=lambda: None,
        sync_views=lambda: None,
    )
    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        i4h=component,
        progress_tracker=None,
        sim=SimpleNamespace(forward=lambda: calls.append("forward")),
        scene={"fluoroscopy": sensor, "catheter": catheter},
        action_manager=SimpleNamespace(get_term=lambda name: drive),
        common_step_counter=9,
    )
    monkeypatch.setattr(continuation, "configuration_identity", lambda env: np.array([1, 2, 3], np.uint8))
    monkeypatch.setattr(continuation, "host_arrays", lambda env: {"value": value})
    bundle = dict(
        identity=np.array([[1, 2, 3]], np.uint8),
        numerical={},
        host=dict(value=np.array([[7.0, 8.0]], np.float32), progress_events=np.zeros((1, 65536), np.uint8)),
    )
    continuation.restore(env, bundle, [1])
    assert calls == ["forward", "pose", "numerical", "refresh"]
    assert not sensor._data_dirty
    assert sensor.display_revision.tolist() == [3, 8]
    torch.testing.assert_close(value[0], torch.tensor([1.0, 2.0]))


def test_changed_sensor_configuration_is_checked_after_source_hash_is_cached(monkeypatch):
    settings = {"backend": "slang", "dsa_gamma": 1.0}
    env = SimpleNamespace(
        cfg=SimpleNamespace(), scene={"fluoroscopy": SimpleNamespace(cfg=SimpleNamespace(to_dict=lambda: settings))}
    )
    monkeypatch.setattr(continuation, "_source_identity", lambda env: np.array([1, 2, 3], np.uint8))
    initial = continuation.configuration_identity(env)
    settings["dsa_gamma"] = 1.5
    assert not np.array_equal(initial, continuation.configuration_identity(env))
    settings["dsa_gamma"] = 1.0
    np.testing.assert_array_equal(initial, continuation.configuration_identity(env))


def test_renderer_execution_device_can_be_overridden_without_ignoring_image_settings(monkeypatch):
    settings = {"backend": "slang", "slang_device_type": "cuda", "dsa_gamma": 1.0}
    env = SimpleNamespace(
        cfg=SimpleNamespace(), scene={"fluoroscopy": SimpleNamespace(cfg=SimpleNamespace(to_dict=lambda: settings))}
    )
    monkeypatch.setattr(continuation, "_source_identity", lambda env: np.array([1, 2, 3], np.uint8))
    initial = continuation.configuration_identity(env)
    assert settings["slang_device_type"] == "cuda"
    settings["slang_device_type"] = "vulkan"
    np.testing.assert_array_equal(initial, continuation.configuration_identity(env))
    settings["dsa_gamma"] = 1.5
    assert not np.array_equal(initial, continuation.configuration_identity(env))
    settings["dsa_gamma"] = 1.0
    monkeypatch.setattr(continuation, "_source_identity", lambda env: np.array([1, 2, 4], np.uint8))
    assert not np.array_equal(initial, continuation.configuration_identity(env))


def test_full_mount_transform_is_part_of_configuration_identity(monkeypatch):
    offset = [[0.0, 0.0, 0.2134], [0.0, 0.0, 0.0, 1.0]]
    solver = SimpleNamespace(mounts={"catheter": {"body": "panda_hand", "offset": offset}})
    env = SimpleNamespace(
        cfg=SimpleNamespace(sim=SimpleNamespace(physics=SimpleNamespace(solver_cfg=solver))),
        scene={"fluoroscopy": SimpleNamespace(cfg=SimpleNamespace(to_dict=lambda: {}))},
    )
    monkeypatch.setattr(continuation, "_source_identity", lambda env: np.array([1, 2, 3], np.uint8))
    original = continuation.configuration_identity(env)
    offset[0][2] += 0.01
    assert not np.array_equal(original, continuation.configuration_identity(env))
    offset[0][2] -= 0.01
    offset[1][:] = [0.1, 0.0, 0.0, np.sqrt(0.99)]
    assert not np.array_equal(original, continuation.configuration_identity(env))


@pytest.mark.parametrize(
    "name,value",
    [
        ("coupling_solver", "proxy"),
        ("coupling_iterations", 3),
        ("coupling_relaxation", "aitken"),
        ("proxy_mode", "staggered"),
    ],
)
def test_coupling_configuration_is_part_of_continuation_identity(monkeypatch, name, value):
    solver = SimpleNamespace(
        coupling_solver="sequential", coupling_iterations=2, coupling_relaxation="fixed", proxy_mode="lagged"
    )
    env = SimpleNamespace(
        cfg=SimpleNamespace(sim=SimpleNamespace(physics=SimpleNamespace(solver_cfg=solver))),
        scene={"fluoroscopy": SimpleNamespace(cfg=SimpleNamespace(to_dict=lambda: {}))},
    )
    monkeypatch.setattr(continuation, "_source_identity", lambda env: np.array([1, 2, 3], np.uint8))
    initial = continuation.configuration_identity(env)
    setattr(solver, name, value)
    assert not np.array_equal(initial, continuation.configuration_identity(env))


def test_portable_host_arrays_exclude_physics_owned_proxy_feedback(monkeypatch):
    import warp as wp

    from i4h_arena.medical import fluoroscopy_sources

    t = torch.zeros((2, 1))
    w = wp.zeros(2, dtype=float, device="cpu")
    drive = SimpleNamespace(_raw_actions=t, _processed_actions=t, _tip_bend_angle=t)
    carm = SimpleNamespace(**vars(drive), _angle_rad=t, _root_position=t, _root_orientation=t)
    data = SimpleNamespace(insertion_m=t, rotation_rad=t, command=t)
    sensor = SimpleNamespace(
        cfg=SimpleNamespace(backend="synthetic"),
        _carm_provider=None,
        _is_outdated=w,
        _timestamp=w,
        _timestamp_last_update=w,
        _elapsed_since_update=w,
        _data=SimpleNamespace(frame_id=t, output={}),
    )
    rigid = SimpleNamespace(
        mjw_data=SimpleNamespace(
            **{name: w for name in ("qacc_warmstart", "qfrc_applied", "xfrc_applied", "ctrl", "act", "time")}
        )
    )
    coupled = SimpleNamespace(rigid=rigid, feedback_state=lambda: {"action": wp.ones(2, device="cpu")})
    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        episode_length_buf=t,
        progress_tracker=None,
        reward_manager=SimpleNamespace(_episode_sum_buf=t, _reward_buf=t, _step_reward=t),
        termination_manager=SimpleNamespace(
            terminated=t, time_outs=t, _term_dones=t, _last_episode_dones=t, _truncated_buf=t, _terminated_buf=t
        ),
        action_manager=SimpleNamespace(
            action=t, prev_action=t, get_term=lambda name: drive if name == "catheter" else carm
        ),
        scene={
            "catheter": SimpleNamespace(_data=data),
            "fluoroscopy": sensor,
            "robot": SimpleNamespace(
                actuators=SimpleNamespace(
                    target_command=SimpleNamespace(
                        position=SimpleNamespace(torch=t + 1), velocity=SimpleNamespace(torch=t + 2)
                    )
                ),
                data=SimpleNamespace(joint_pos=SimpleNamespace(torch=t), joint_vel=SimpleNamespace(torch=t)),
            ),
        },
        i4h=SimpleNamespace(
            physics=SimpleNamespace(
                coupled=coupled,
                state=SimpleNamespace(body_q=None, body_qd=None, body_f=None, joint_q=None, joint_qd=None),
                control=SimpleNamespace(joint_target_q=None, joint_target_qd=None, joint_f=None),
            )
        ),
    )
    monkeypatch.setattr(fluoroscopy_sources, "bind_fluoroscopy_sources", lambda env: None)
    arrays = continuation.host_arrays(env)
    assert arrays["action"] is t
    torch.testing.assert_close(arrays["robot_target_pos"], t + 1)
    torch.testing.assert_close(arrays["robot_target_vel"], t + 2)
    assert not any(name.startswith("feedback_") for name in arrays)


@pytest.fixture
def driver():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[2] / "scripts/qualify_navigation_native.py"
    spec = importlib.util.spec_from_file_location("qualify_portable_navigation", path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    return driver


def test_persisted_numerical_recording_keeps_portable_feedback_and_host_state(tmp_path, driver):
    snapshot = {
        "identity": np.array([[1, 2, 3]], np.uint8),
        "numerical": {
            "proxy_feedback_v1": np.arange(12, dtype=np.float32).reshape(1, 2, 6),
            "proxy_feedback_layout_v1": np.array([[4, 5, 6]], np.uint8),
        },
        "host": {
            "episode_length": np.array([3], np.int64),
            "robot": np.arange(7, dtype=np.float32).reshape(1, 7),
            "controller": np.array([[0.2, 0.4]], np.float32),
        },
    }
    scene = {"articulation": {"robot": {"joint_velocity": torch.arange(7, dtype=torch.float32)}}}
    restored = driver.write_recording(snapshot, tmp_path / "recording.hdf5", scene)
    initial = driver.read_initial_state(tmp_path / "recording.hdf5", "cpu")
    torch.testing.assert_close(initial["articulation"]["robot"]["joint_velocity"], torch.arange(7.0)[None])
    driver.equal(snapshot, restored)
    driver.equal(snapshot, driver.read_recording(tmp_path / "recording.hdf5"))
    assert restored["numerical"]["proxy_feedback_v1"].dtype == np.float32
    assert restored["numerical"]["proxy_feedback_layout_v1"].dtype == np.uint8


def test_selected_proxy_recording_reconstructs_only_its_patient_and_mount(tmp_path, driver):
    from i4h_arena.medical.catheter_spec import CatheterEnvAnatomy, CatheterRodSpec
    from i4h_common.navigation_replay import episode_configuration

    patients = []
    for i, length in enumerate((0.3, 0.4)):
        manifest = tmp_path / f"patient_{i}.yaml"
        manifest.write_text(f"patient_id: patient_{i}")
        patients.append(
            CatheterEnvAnatomy(str(manifest), (i, 0, 0), (1, 0, 0), length, ((i, 0, 0), (i + length, 0, 0)))
        )
    offsets = [((x, 0, 0), (0, 0, 0, 1)) for x in (0.01, 0.03)]
    solver = SimpleNamespace(mounts={"catheter": {"offset": {"per_env": offsets}}}, coupling_solver="proxy")
    rod = CatheterRodSpec(num_envs=2, env_anatomies=tuple(patients), rigid_bodies_enabled=True, vessel_enabled=False)
    env = SimpleNamespace(
        num_envs=2,
        cfg=SimpleNamespace(navigation_rod_spec=rod, sim=SimpleNamespace(physics=SimpleNamespace(solver_cfg=solver))),
        i4h=SimpleNamespace(physics=SimpleNamespace(iterations=8), systems=[], scene=object()),
        scene={"fluoroscopy": SimpleNamespace(cfg=SimpleNamespace(to_dict=lambda: {"backend": "synthetic"}))},
    )
    recording = tmp_path / "selected.hdf5"
    driver.write_recording({"host": {"episode_configuration": continuation.configuration_rows(env)[1:]}}, recording)
    (tmp_path / "patient_0.yaml").unlink()
    selected = episode_configuration(recording)
    assert selected["length_m"] == 0.4
    assert selected["mount_offset_override"] == [list(row) for row in offsets[1]]
    assert selected["coupling_solver"] == "proxy"
    assert selected["patient_twin_manifest"] == patients[1].patient_twin_manifest


@pytest.mark.parametrize("key", ["robot_target_pos", "robot_target_vel"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_actuator_restore_rejected_before_any_write(monkeypatch, key, bad):
    value = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    before = value.clone()
    calls = []

    def forward():
        calls.append("forward")
        raise AssertionError("restore reached a mutating host boundary")

    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        i4h=SimpleNamespace(validate_continuation=lambda payload, ids: None, physics=SimpleNamespace(coupled=None)),
        sim=SimpleNamespace(forward=forward),
    )
    monkeypatch.setattr(continuation, "configuration_identity", lambda env: np.array([1, 2, 3], np.uint8))
    monkeypatch.setattr(continuation, "host_arrays", lambda env: {key: value})
    bundle = dict(
        identity=np.array([[1, 2, 3]], np.uint8),
        numerical={},
        host={key: np.array([[bad, 8.0]], np.float32), "progress_events": np.zeros((1, 65536), np.uint8)},
    )
    with pytest.raises(ValueError, match="nonfinite actuator"):
        continuation.restore(env, bundle, [1])
    assert not calls
    assert torch.equal(value, before)
