# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The solver's wall motion reaches the renderer on the solver's device (NVBug 7187506).

The deformation solver keeps the vessel on the GPU and the X-ray renderer composites it there.
Reading the wall as numpy every frame copied it to host memory and back, which the PRD's
GPU-resident hand-off rules out. These use a stand-in runtime that holds its nodes in a
different order from the twin's, so the node match is exercised, and that counts host reads.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from i4h_arena.medical.vessel_motion import CenterlineVesselMotion  # noqa: E402

_MM_TO_M = 0.001
_NODES = 6


def _devices():
    params = [pytest.param("cpu", id="cpu")]
    if torch.cuda.is_available():
        params.append(pytest.param("cuda:0", id="cuda", marks=pytest.mark.gpu))
    return params


class _Runtime:
    """What CenterlineVesselMotion reads from a CenterlineVesselRuntime, with host reads counted."""

    def __init__(self, rod_world_m: np.ndarray, device: str) -> None:
        self.wall = torch.as_tensor(rod_world_m, dtype=torch.float32, device=device)
        self.host_reads = 0

    @property
    def positions_per_env(self) -> np.ndarray:
        self.host_reads += 1
        return self.wall.cpu().numpy()

    @property
    def positions_per_env_torch(self) -> torch.Tensor:
        return self.wall.clone()


def _twin(tmp_path, points_mm: np.ndarray):
    path = tmp_path / "centerline_points.npy"
    np.save(path, points_mm)
    return SimpleNamespace(
        artifacts={"centerline_points": str(path)},
        patient_mm_to_world=lambda points: np.asarray(points, dtype=np.float64) * _MM_TO_M,
    )


def _setup(tmp_path, device: str, num_envs: int = 2):
    twin_mm = np.stack([np.arange(_NODES) * 10.0, np.zeros(_NODES), np.zeros(_NODES)], axis=1)
    # The solver's own node order: reversed, plus one extra node the twin does not have.
    rod_m = np.concatenate([twin_mm[::-1] * _MM_TO_M, [[0.2, 0.0, 0.0]]])
    runtime = _Runtime(np.repeat(rod_m[None], num_envs, axis=0), device)
    return twin_mm, rod_m, runtime, CenterlineVesselMotion(_twin(tmp_path, twin_mm), runtime)


@pytest.mark.parametrize("device", _devices())
def test_each_twin_node_moves_with_the_rod_node_matched_to_it(tmp_path, device) -> None:
    twin_mm, rod_m, runtime, motion = _setup(tmp_path, device)
    shift = torch.zeros_like(runtime.wall)
    shift[0, :, 1] = torch.arange(len(rod_m), dtype=torch.float32, device=device) * 0.001
    shift[1, :, 2] = -0.002
    runtime.wall += shift

    displacement = motion.snapshot(2).displacement_world_m

    assert isinstance(displacement, torch.Tensor) and displacement.device == torch.device(device)
    assert displacement.shape == (2, _NODES, 3)
    # Twin node k is rod node NODES - 1 - k (reversed), so env 0 moves by that index in y.
    expected = np.zeros((2, _NODES, 3), dtype=np.float32)
    expected[0, :, 1] = (_NODES - 1 - np.arange(_NODES)) * 0.001
    expected[1, :, 2] = -0.002
    np.testing.assert_allclose(displacement.cpu().numpy(), expected, atol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_a_frame_never_reads_the_wall_through_host_memory(tmp_path, device) -> None:
    _, _, runtime, motion = _setup(tmp_path, device)
    reads_at_setup = runtime.host_reads

    if device.startswith("cuda"):
        previous_debug_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
    try:
        for _ in range(3):
            motion.snapshot(2)
    finally:
        if device.startswith("cuda"):
            torch.cuda.set_sync_debug_mode(previous_debug_mode)

    assert reads_at_setup == 1  # the one-time node match
    assert runtime.host_reads == reads_at_setup


def test_a_solver_with_another_batch_size_is_refused(tmp_path) -> None:
    _, _, _, motion = _setup(tmp_path, "cpu")
    with pytest.raises(ValueError, match="2 environments; expected 3"):
        motion.snapshot(3)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_motion_waits_for_snapshots_on_the_warp_stream(tmp_path) -> None:
    """The real runtime exports on Warp's stream, independently of Torch's consumer stream."""
    wp = pytest.importorskip("warp")
    wp.init()

    class AsyncRuntime(_Runtime):
        delayed = False

        @property
        def positions_per_env_torch(self):
            consumer = torch.cuda.current_stream(self.wall.device)
            producer = wp.stream_to_torch(wp.get_stream(str(self.wall.device)))
            # Start with known stale data and delay the producer so a missing dependency
            # cannot pass because the copy happened to finish before the subtraction.
            result = torch.zeros_like(self.wall)
            producer.wait_stream(consumer)
            with torch.cuda.stream(producer):
                if self.delayed:
                    torch.cuda._sleep(1_000_000_000)
                result.copy_(self.wall)
            return result

    points_mm = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    runtime = AsyncRuntime(points_mm[None] * _MM_TO_M, "cuda:0")
    consumer = torch.cuda.Stream()
    consumer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(consumer):
        motion = CenterlineVesselMotion(_twin(tmp_path, points_mm), runtime)
        # Warm the subtraction/index kernels and allocator before introducing the delay.
        for _ in range(3):
            motion.snapshot(1)
        # Complete just the initial snapshot before changing the solver's wall.
        consumer.wait_stream(wp.stream_to_torch(wp.get_stream("cuda:0")))
        runtime.wall[..., 1] += 0.002
        runtime.delayed = True
        reads_at_setup = runtime.host_reads
        previous_debug_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            displacement = motion.snapshot(1).displacement_world_m
        finally:
            torch.cuda.set_sync_debug_mode(previous_debug_mode)
    consumer.synchronize()

    expected = np.zeros((1, 2, 3), dtype=np.float32)
    expected[..., 1] = 0.002
    np.testing.assert_allclose(displacement.cpu().numpy(), expected, atol=1e-6)
    assert runtime.host_reads == reads_at_setup == 1
