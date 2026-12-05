# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host restoration validates before mutation and flushes host caches before numerical history."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from i4h_arena.medical import navigation_continuation as continuation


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
