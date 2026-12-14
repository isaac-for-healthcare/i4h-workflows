# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the endoluminal Arena pieces: scripted sweeps, recorders and the live UI handle."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from i4h_arena.medical import catheter_recording
from i4h_arena.policies import catheter
from i4h_arena.ui import live


def _env(num_envs: int = 1, step_dt: float = 1 / 30) -> SimpleNamespace:
    env = SimpleNamespace(num_envs=num_envs, device="cpu", step_dt=step_dt)
    env.unwrapped = env
    return env


def test_the_demo_sweep_follows_the_task_graph_schedule_to_the_step() -> None:
    policy = catheter.CatheterSweepPolicy(catheter.CatheterSweepPolicyCfg())
    env = _env()
    commands = torch.cat([policy.get_action(env, None) for _ in range(192)])

    assert torch.equal(commands[29], torch.zeros(4))  # settling for 1 s
    assert commands[30, 0] == pytest.approx(0.012)  # advance
    # 111 steps of 1/30 s is just short of 3.7 s in double precision: still unbending.
    assert commands[111].tolist() == pytest.approx([0.0, 0.0, -0.5, 0.0])
    assert commands[112, 0] == pytest.approx(-0.012)  # retract
    assert commands[150, 3] == pytest.approx(0.45)  # orbit out
    assert commands[190, 3] == pytest.approx(-0.45)  # and back

    policy.reset()
    assert torch.equal(policy.get_action(env, None), torch.zeros(1, 4))


def test_a_scheduled_command_is_the_last_segment_that_holds_the_time() -> None:
    schedule = [(0.5, (1.0, 0.0, 0.0, 0.0)), (0.0, (9.0, 9.0, 9.0, 9.0)), (0.25, (0.0, 2.0, 0.0, 0.0))]
    schedule += [(0.1, (0.0, 0.0, 3.0, 0.0))]
    elapsed = torch.tensor([-0.1, 0.0, 0.25, 0.5, 0.6, 0.75, 0.8, 0.85, 2.0], dtype=torch.float64)

    expected = torch.zeros(elapsed.shape[0], 4)
    start = 0.0
    for duration, values in schedule:
        expected[(elapsed >= start) & (elapsed < start + duration)] = torch.tensor(values)
        start += duration
    assert torch.equal(catheter._command_at(elapsed, schedule), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA to observe a host synchronization")
def test_a_scheduled_command_does_not_synchronize_the_device() -> None:
    elapsed = torch.linspace(0.0, 4.0, 64, dtype=torch.float64, device="cuda")
    schedule = [(1.0, (0.0, 0.0, 0.0, 0.0)), (0.6, (0.012, 0.0, 0.0, 0.0)), (1.2, (0.0, 0.0, 0.0, 0.45))]
    catheter._command_at(elapsed, schedule)
    torch.cuda.set_sync_debug_mode("error")
    try:
        catheter._command_at(elapsed, schedule)
    finally:
        torch.cuda.set_sync_debug_mode(0)


def test_the_carm_sweep_reports_whether_the_image_followed(capsys) -> None:
    env = _env()
    frames = iter([np.zeros((1, 8, 8, 3), np.uint8), np.full((1, 8, 8, 3), 9, np.uint8)] * 2)
    env.scene = {"fluoroscopy": SimpleNamespace(data=SimpleNamespace(output={}))}
    policy = catheter.FluoroscopyCArmSweepPolicy(catheter.FluoroscopyCArmSweepPolicyCfg())
    for _ in range(2):
        env.scene["fluoroscopy"].data.output["rgb"] = torch.from_numpy(next(frames))
        assert policy.get_action(env, None)[0, 3] == pytest.approx(0.45)
    policy.reset()

    assert policy.verdicts == [True]
    assert "C-arm sweep PASS" in capsys.readouterr().out


def test_the_carm_sweep_reports_when_it_is_back_without_a_reset(capsys) -> None:
    env = _env(step_dt=0.5)
    env.scene = {"fluoroscopy": SimpleNamespace(data=SimpleNamespace(output={"rgb": torch.zeros(1, 8, 8, 3)}))}
    policy = catheter.FluoroscopyCArmSweepPolicy(catheter.FluoroscopyCArmSweepPolicyCfg(orbit_s=1.0))
    commands = [float(policy.get_action(env, None)[0, 3]) for _ in range(6)]

    assert commands == pytest.approx([0.45, 0.45, -0.45, -0.45, 0.0, 0.0])
    assert policy.verdicts == [False]  # once, at 2 s, though the episode runs on
    policy.reset()
    assert policy.verdicts == [False]
    assert capsys.readouterr().out.count("C-arm sweep FAIL") == 1


def test_frames_are_box_averaged_to_the_recorded_edge() -> None:
    frame = np.zeros((512, 512, 3), np.uint8)
    frame[0, 0] = 255
    small = catheter_recording.downsample_frame(frame)
    assert small.shape == (256, 256, 3)
    assert small[0, 0, 0] == 64  # one bright pixel in a 2x2 box, rounded
    odd = np.zeros((300, 300, 3), np.uint8)
    assert catheter_recording.downsample_frame(odd) is odd


def test_fluoroscopy_is_recorded_as_the_image_and_its_signal() -> None:
    rgb = torch.full((1, 512, 512, 4), 200, dtype=torch.uint8)
    attenuation = torch.full((1, 512, 512, 1), 0.25)
    env = SimpleNamespace(scene={"fluoroscopy": SimpleNamespace(data=SimpleNamespace(output={}))})
    env.scene["fluoroscopy"].data.output.update(rgb=rgb, attenuation=attenuation)
    term = catheter_recording.FluoroscopyFrameRecorder(catheter_recording.RecorderTermCfg(), env)

    key, values = term.record_pre_step()

    assert key == "obs"
    assert values["fluoroscopy"].shape == (1, 256, 256, 3) and values["fluoroscopy"].dtype == torch.uint8
    assert values["fluoroscopy_attenuation"].shape == (1, 256, 256, 1)
    assert values["fluoroscopy_attenuation"].dtype == torch.float32
    assert float(values["fluoroscopy_attenuation"].max()) == pytest.approx(0.25)


def test_joint_positions_are_recorded_from_the_device_when_the_provider_offers_them() -> None:
    positions = torch.arange(8, dtype=torch.float32).reshape(2, 4)

    class Provider:
        def joint_positions(self):
            return positions

        def joint_state(self):
            raise AssertionError("the host copy is not needed")

    term = object.__new__(catheter_recording.CatheterStateRecorder)
    term._env = SimpleNamespace(num_envs=2)
    term._provider = Provider()

    key, recorded = term.record_pre_step()
    assert key == "obs/joint_pos" and recorded.data_ptr() == positions.data_ptr()

    term._provider = SimpleNamespace(joint_state=lambda: SimpleNamespace(pos=positions.numpy()))
    key, recorded = term.record_pre_step()
    assert key == "obs/joint_pos"
    torch.testing.assert_close(recorded, positions)


@pytest.mark.parametrize("bend", [None, torch.tensor([0.3, -0.2])])
def test_the_rods_device_joint_positions_match_its_joint_state(bend) -> None:
    from i4h_arena.medical.xpbd_catheter import XpbdCatheterAsset

    rod = object.__new__(XpbdCatheterAsset)
    rod._num_envs, rod._device, rod._tip_bend_rad = 2, "cpu", bend
    rod._data = SimpleNamespace(insertion_m=None, rotation_rad=None, command=None)
    np.testing.assert_array_equal(rod.joint_positions().numpy(), rod.joint_state().pos)

    rod._data = SimpleNamespace(
        insertion_m=torch.tensor([0.1, 0.2]), rotation_rad=torch.tensor([1.0, -1.0]), command=torch.zeros(2, 2)
    )
    np.testing.assert_array_equal(rod.joint_positions().numpy(), rod.joint_state().pos)
    assert rod.joint_positions().dtype == torch.float32


def test_diagnostics_are_recorded_every_step_with_nan_until_measured(monkeypatch) -> None:
    measurements = [{}, {"tip_world_m": np.array([1.0, 2.0, 3.0]), "kinked_nodes": 2.0}]

    class Provider:
        def __init__(self, catheter, *, target_world_m=None) -> None:
            pass

        def diagnostics_batch(self, num_envs) -> list[dict]:
            return [measurements.pop(0) for _ in range(num_envs)]

    monkeypatch.setattr(catheter_recording, "CatheterEpisodeDiagnostics", Provider)
    env = SimpleNamespace(num_envs=1, scene={"catheter": None})
    term = catheter_recording.CatheterDiagnosticsRecorder(
        catheter_recording.CatheterDiagnosticsRecorderCfg(target_world_m=(0.0, 0.0, 0.0)), env
    )

    _key, first = term.record_pre_step()
    _key, second = term.record_pre_step()

    assert set(first) == set(second)
    assert torch.isnan(first["tip_world_m"]).all()
    assert second["tip_world_m"].tolist() == [[1.0, 2.0, 3.0]]
    assert second["kinked_nodes"].tolist() == [2.0]
    assert torch.isnan(second["tip_target_distance_m"]).all()


def test_attach_registers_the_env_without_a_window() -> None:
    class Env:
        sim = SimpleNamespace(has_gui=False)

    env = Env()
    live.attach(env, None, "endoluminal_navigation")
    assert live.current_env() is env


@pytest.mark.parametrize("backend,recording", [("legacy", True), ("legacy", False), ("numerical", False)])
def test_navigation_provenance_skips_unneeded_numerical_lookup(monkeypatch, backend, recording):
    import importlib.metadata

    def unavailable(name):
        raise AssertionError("unexpected Numerical Sim package lookup")

    monkeypatch.setattr(importlib.metadata, "distribution", unavailable)
    written = []
    handler = SimpleNamespace(_hdf5_data_group=SimpleNamespace(attrs={}), add_env_args=written.append)
    recorder = object.__new__(catheter_recording.NavigationProvenanceRecorder)
    recorder._env = SimpleNamespace(
        cfg=SimpleNamespace(navigation_backend=backend),
        scene={"fluoroscopy": SimpleNamespace(cfg=SimpleNamespace(slang_device_type="cuda", width=512))},
        recorder_manager=SimpleNamespace(_dataset_file_handler=handler if recording else None),
    )
    assert recorder.record_post_reset([0]) == (None, None)
    if recording:
        assert written[0]["catheter_backend"] == "legacy"
        assert written[0]["numerical_sim_revision"] is None
        assert written[0]["fluoro_resolution"] == 512
    else:
        assert not written


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("shape", [(3, 512, 512, 3), (2, 777, 1025, 3), (2, 768, 768, 1), (2, 128, 128, 3)])
@pytest.mark.parametrize("integer", [True, False])
def test_producer_device_downsampling_matches_numpy(device, shape, integer):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    rng = np.random.default_rng(37)
    frames = rng.integers(0, 256, shape, dtype=np.uint8) if integer else rng.random(shape, dtype=np.float32)
    expected = np.stack([catheter_recording.downsample_frame(frame) for frame in frames])
    actual = catheter_recording.downsample_frames(torch.from_numpy(frames).to(device))
    assert actual.device == torch.device(device)
    assert actual.cpu().numpy().dtype == expected.dtype
    if integer:
        np.testing.assert_array_equal(actual.cpu().numpy(), expected)
    else:
        np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=1e-6, atol=1e-7)


def test_native_recording_provenance_tracks_every_patient(tmp_path):
    import hashlib
    import json

    patients = (tmp_path / "first.yaml", tmp_path / "second.yaml")
    for index, path in enumerate(patients):
        path.write_text(f"patient {index}")
    written = []
    handler = SimpleNamespace(_hdf5_data_group=SimpleNamespace(attrs={}), add_env_args=written.append)
    recorder = object.__new__(catheter_recording.NavigationProvenanceRecorder)
    recorder._env = SimpleNamespace(
        cfg=SimpleNamespace(navigation_backend="legacy", navigation_patient_twin=tuple(map(str, patients))),
        scene={"fluoroscopy": SimpleNamespace(cfg=SimpleNamespace(slang_device_type="vulkan", width=1024))},
        recorder_manager=SimpleNamespace(_dataset_file_handler=handler),
    )
    recorder.record_post_reset([0, 1])
    assert written[0]["patient_twins"] == list(map(str, patients))
    assert written[0]["patient_twin_sha256s"] == [hashlib.sha256(path.read_bytes()).hexdigest() for path in patients]
    handler._hdf5_data_group.attrs["env_args"] = json.dumps(written[0])
    patients[1].write_text("different anatomy")
    with pytest.raises(ValueError, match="patient_twin_sha256s"):
        recorder.record_post_reset([1])


@pytest.mark.parametrize("hardware_sampling", [None, False, True])
def test_native_recording_provenance_records_the_fluoroscopy_sampling(hardware_sampling):
    """Hardware sampling changes the pixels, so a recording says which sampling made it (NVBug 7202940)."""
    import json

    written = []
    handler = SimpleNamespace(_hdf5_data_group=SimpleNamespace(attrs={}), add_env_args=written.append)
    fluoroscopy = SimpleNamespace(slang_device_type="cuda", width=1024)
    if hardware_sampling is not None:
        fluoroscopy.hardware_sampling = hardware_sampling
    recorder = object.__new__(catheter_recording.NavigationProvenanceRecorder)
    recorder._env = SimpleNamespace(
        cfg=SimpleNamespace(navigation_backend="legacy"),
        scene={"fluoroscopy": SimpleNamespace(cfg=fluoroscopy)},
        recorder_manager=SimpleNamespace(_dataset_file_handler=handler),
    )
    recorder.record_post_reset([0])
    assert written[0]["fluoro_hardware_sampling"] is bool(hardware_sampling)
    handler._hdf5_data_group.attrs["env_args"] = json.dumps(written[0])
    fluoroscopy.hardware_sampling = not hardware_sampling
    with pytest.raises(ValueError, match="fluoro_hardware_sampling"):
        recorder.record_post_reset([0])


@pytest.mark.parametrize("hardware_sampling", [False, True])
def test_appending_to_a_recording_from_before_the_sampling_key_treats_it_as_software(hardware_sampling):
    """A navigation recording without fluoro_hardware_sampling was software-sampled (NVBug 7202940)."""
    import json

    written = []
    old = {
        key: value for key, value in _provenance_of_a_software_recording().items() if key != "fluoro_hardware_sampling"
    }
    handler = SimpleNamespace(
        _hdf5_data_group=SimpleNamespace(attrs={"env_args": json.dumps(old)}), add_env_args=written.append
    )
    recorder = object.__new__(catheter_recording.NavigationProvenanceRecorder)
    recorder._env = SimpleNamespace(
        cfg=SimpleNamespace(navigation_backend="legacy"),
        scene={
            "fluoroscopy": SimpleNamespace(
                cfg=SimpleNamespace(slang_device_type="cuda", width=1024, hardware_sampling=hardware_sampling)
            )
        },
        recorder_manager=SimpleNamespace(_dataset_file_handler=handler),
    )
    if hardware_sampling:
        with pytest.raises(ValueError, match="fluoro_hardware_sampling"):
            recorder.record_post_reset([0])
        assert not written
    else:
        recorder.record_post_reset([0])
        assert written[0]["fluoro_hardware_sampling"] is False


def _provenance_of_a_software_recording():
    written = []
    handler = SimpleNamespace(_hdf5_data_group=SimpleNamespace(attrs={}), add_env_args=written.append)
    recorder = object.__new__(catheter_recording.NavigationProvenanceRecorder)
    recorder._env = SimpleNamespace(
        cfg=SimpleNamespace(navigation_backend="legacy"),
        scene={"fluoroscopy": SimpleNamespace(cfg=SimpleNamespace(slang_device_type="cuda", width=1024))},
        recorder_manager=SimpleNamespace(_dataset_file_handler=handler),
    )
    recorder.record_post_reset([0])
    return written[0]
