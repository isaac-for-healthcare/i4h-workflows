# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The batched torch display chain against the CPU references it replaced."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image, ImageFilter
from xray_simulator.config import DisplaySettings
from xray_simulator.display import apply_display

from i4h_arena.medical.fluoroscopy_display import (
    CinematicStyle,
    device_rows,
    display_frames,
    gaussian_blur,
    host_env_mask,
    percentile,
    vessel_overlay,
)


def _intensities(count: int = 3, size: int = 48) -> np.ndarray:
    rng = np.random.default_rng(7)
    ramp = np.linspace(0.01, 0.95, size * size, dtype=np.float32).reshape(size, size)
    return np.stack(
        [np.clip(ramp * (0.6 + 0.2 * index) + rng.normal(0.0, 0.02, ramp.shape), 0.0, 1.0) for index in range(count)]
    ).astype(np.float32)


def _grayscale(count: int = 2, size: int = 48) -> np.ndarray:
    rng = np.random.default_rng(3)
    return rng.integers(0, 256, (count, size, size), dtype=np.uint8)


@pytest.mark.parametrize(
    "settings",
    [
        DisplaySettings(scaling="log", log_window=(0.1, 2.5)),
        DisplaySettings(polarity="diagnostic", scaling="log", log_window=(0.0, 3.0)),
        DisplaySettings(scaling="log", log_window=(0.2, 1.5), gamma=2.2),
        DisplaySettings(scaling="transmission"),
        DisplaySettings(scaling="window", window=(0.2, 0.7)),
        DisplaySettings(scaling="per_frame"),
    ],
    ids=["log", "diagnostic", "gamma", "transmission", "window", "per_frame"],
)
def test_display_frames_matches_apply_display_frame_by_frame(settings) -> None:
    intensity = _intensities()

    batched = display_frames(torch.from_numpy(intensity), settings).numpy()

    for index, frame in enumerate(intensity):
        np.testing.assert_allclose(batched[index], apply_display(frame, settings), atol=2e-6)


@pytest.mark.parametrize("q", [0.0, 1.0, 50.0, 99.0, 99.5, 100.0])
def test_percentile_matches_numpy_per_frame(q) -> None:
    frames = _intensities()

    np.testing.assert_allclose(
        percentile(torch.from_numpy(frames), q).numpy(), np.percentile(frames.reshape(3, -1), q, axis=1), rtol=1e-6
    )


@pytest.mark.parametrize("radius", [0.9, 2.2])
def test_gaussian_blur_lands_on_pillows_grey_levels(radius) -> None:
    images = _grayscale()
    images[1] = np.linspace(0, 255, images[1].size).reshape(images[1].shape).astype(np.uint8)

    blurred = gaussian_blur(torch.from_numpy(images), radius).numpy()

    for index, image in enumerate(images):
        expected = np.asarray(Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32)
        assert np.abs(blurred[index] - expected).max() <= 1.0


def _reference_cinematic(frames: list[np.ndarray]) -> list[np.ndarray]:
    """The removed per-image numpy implementation, without its noise."""
    persisted = None
    styled_frames = []
    for grayscale in frames:
        source = Image.fromarray(grayscale)
        base = np.asarray(source.filter(ImageFilter.GaussianBlur(radius=0.9)), dtype=np.float32) / 255.0
        bloom = np.asarray(source.filter(ImageFilter.GaussianBlur(radius=2.2)), dtype=np.float32) / 255.0
        frame = np.clip(0.85 * base + 0.15 * bloom, 0.0, 1.0)
        persisted = frame.copy() if persisted is None else 0.76 * persisted + 0.24 * frame
        height, width = frame.shape
        yy, xx = np.ogrid[:height, :width]
        radius = np.sqrt(((xx - 0.5 * width) / width) ** 2 + ((yy - 0.5 * height) / height) ** 2)
        vignette = np.clip(1.0 - 0.9 * radius, 0.78, 1.0).astype(np.float32)
        styled = np.clip(np.power(np.clip(persisted, 0.0, 1.0) * vignette, 1.06), 0.0, 1.0)
        styled_frames.append(np.rint(255.0 * styled))
    return styled_frames


def test_the_cinematic_look_matches_the_numpy_reference_across_frames(monkeypatch) -> None:
    monkeypatch.setattr(torch, "randn", lambda shape, **kwargs: torch.zeros(shape, dtype=kwargs.get("dtype")))
    first, second = _grayscale(count=2)
    style = CinematicStyle(height=48, width=48, device=torch.device("cpu"))

    styled = [
        style(torch.from_numpy(frame[None].astype(np.float32)), key="drr")[0].numpy() for frame in (first, second)
    ]

    for actual, expected in zip(styled, _reference_cinematic([first, second]), strict=True):
        assert np.abs(actual - expected).max() <= 1.0


def test_cinematic_persistence_is_kept_per_environment_and_per_stream() -> None:
    style = CinematicStyle(height=48, width=48, device=torch.device("cpu"))
    dark = torch.zeros((2, 48, 48))
    bright = torch.full((2, 48, 48), 255.0)
    style(dark, key="drr")
    style(bright, key="dsa")

    lit = torch.stack((bright[0], dark[1]))
    after = style(lit, key="drr")

    # Persistence drags the newly lit environment toward its own dark past and nothing else.
    assert 40.0 < float(after[0].mean()) < 100.0
    assert float(after[1].mean()) < 5.0


def test_a_reset_environment_starts_without_the_last_episodes_afterglow(monkeypatch) -> None:
    monkeypatch.setattr(torch, "randn", lambda shape, **kwargs: torch.zeros(shape, dtype=kwargs.get("dtype")))
    style = CinematicStyle(height=48, width=48, device=torch.device("cpu"))
    bright = torch.full((2, 48, 48), 255.0)
    dark = torch.zeros((2, 48, 48))
    history = style.continuation_arrays(2)["valid_drr"]
    style(bright, key="drr")

    style.forget(torch.tensor([True, False]))
    assert history.tolist() == [False, True]
    after = style(dark, key="drr")

    # Cleared in place: continuation saves and restores these same tensors.
    assert history.tolist() == [True, True]
    assert float(after[0].max()) == 0.0
    assert float(after[1].mean()) > 100.0


def test_cinematic_noise_is_seeded() -> None:
    frames = torch.full((1, 48, 48), 128.0)

    first = CinematicStyle(height=48, width=48, device=torch.device("cpu"))(frames, key="drr")
    again = CinematicStyle(height=48, width=48, device=torch.device("cpu"))(frames, key="drr")

    torch.testing.assert_close(first, again)
    assert float(first.std()) > 0.0


def test_vessel_overlay_matches_the_numpy_tint() -> None:
    rgb = np.repeat(_grayscale(count=2)[..., None], 3, axis=-1)
    alpha = np.random.default_rng(5).uniform(0.0, 0.82, rgb.shape[:-1]).astype(np.float32)

    tinted = vessel_overlay(torch.from_numpy(rgb), torch.from_numpy(alpha)).numpy()

    expected = rgb.astype(np.float32)
    expected[..., 0] *= 1.0 - alpha
    expected[..., 1] = expected[..., 1] * (1.0 - alpha) + 255.0 * alpha
    expected[..., 2] = expected[..., 2] * (1.0 - alpha) + 255.0 * alpha
    np.testing.assert_array_equal(tinted, np.clip(expected, 0.0, 255.0).astype(np.uint8))


def test_cinematic_worlds_have_distinct_noise_streams():
    frames = torch.full((2, 48, 48), 128.0)
    style = CinematicStyle(height=48, width=48, device=torch.device("cpu"))
    output = style(frames, key="drr")
    assert not torch.equal(output[0], output[1])


def _cine_run(mask_form: str) -> tuple[list[torch.Tensor], dict]:
    style = CinematicStyle(height=48, width=48, device=torch.device("cpu"))
    frames = torch.from_numpy(_grayscale(count=3).astype(np.float32))
    selections = ([True, True, True], [False, True, False], [True, False, True], [False, False, False])
    outputs = []
    for selection in selections:
        if mask_form == "tensor":
            mask = torch.tensor(selection)
        elif mask_form == "numpy":
            mask = np.asarray(selection)
        else:
            mask = None if all(selection) else torch.tensor(selection)
        outputs.append(style(frames, key="drr", env_mask=mask))
        frames = 255.0 - frames
    state = {
        key: value.copy() if isinstance(value, np.ndarray) else value.clone()
        for key, value in style.continuation_arrays(3).items()
    }
    return outputs, state


def test_cinematic_takes_a_host_mask_with_the_same_result_as_a_device_one() -> None:
    """The cine reads a host mask without a device sync and advances the same worlds (NVBug 7202940)."""
    reference_outputs, reference_state = _cine_run("tensor")
    for form in ("numpy", "none-when-all"):
        outputs, state = _cine_run(form)
        for actual, expected in zip(outputs, reference_outputs, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for key, expected in reference_state.items():
            np.testing.assert_array_equal(np.asarray(state[key]), np.asarray(expected))


def test_host_env_mask_is_none_for_every_environment_and_checks_its_length() -> None:
    assert host_env_mask(None, 3) is None
    assert host_env_mask(torch.ones(3, dtype=torch.bool), 3) is None
    np.testing.assert_array_equal(host_env_mask(np.array([1, 0, 1]), 3), [True, False, True])
    with pytest.raises(ValueError, match="2 entries; expected 3"):
        host_env_mask(np.array([True, False]), 3)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_device_rows_index_like_the_boolean_mask(device) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    mask = np.array([True, False, True, True, False])
    rows = device_rows(np.flatnonzero(mask), device)
    assert rows.dtype == torch.int64 and rows.device.type == device
    values = torch.arange(5, device=device) * 10
    torch.testing.assert_close(values[rows], values[torch.as_tensor(mask, device=device)], rtol=0, atol=0)
    assert device_rows([], device).tolist() == []
    assert device_rows([4, 1], device).tolist() == [4, 1]


def test_box_kernels_are_built_once_per_radius_and_device() -> None:
    from i4h_arena.medical import fluoroscopy_display

    kernel = fluoroscopy_display._box_kernel(1.25, device=torch.device("cpu"))
    assert fluoroscopy_display._box_kernel(1.25, device="cpu") is kernel
    torch.testing.assert_close(kernel, torch.tensor([0.25, 1.0, 1.0, 1.0, 0.25]) / 3.5, rtol=0, atol=0)


def test_the_cine_does_not_wait_for_the_gpu_after_its_first_frame() -> None:
    """No blocking host copy in the CUDA cine once its blur kernels exist, all or some worlds (NVBug 7202940)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    style = CinematicStyle(height=48, width=48, device=torch.device("cuda"))
    frames = torch.full((3, 48, 48), 128.0, device="cuda")
    partial = np.array([True, False, True])
    # The second frame captures the filter graph, which synchronizes once.
    style(frames, key="drr")
    style(frames, key="drr")
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for mask in (None, partial, partial):
            for key in ("drr", "dsa"):
                style(frames, key=key, env_mask=mask)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    torch.cuda.synchronize()


def test_the_graphed_cine_filters_match_the_eager_ones_bit_for_bit() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from i4h_arena.medical.fluoroscopy_display import _cine_filters

    style = CinematicStyle(height=96, width=64, device=torch.device("cuda"))
    generator = torch.Generator(device="cuda").manual_seed(3)
    held = []
    for count in (2, 2, 2, 2, 5, 5, 5):
        frames = torch.randint(0, 256, (count, 96, 64), generator=generator, device="cuda").float()
        held.append((style._filters(frames), _cine_filters(frames)))
    for graphed, eager in held:
        assert torch.equal(graphed, eager)
    assert all(entry is not None for entry in style._filter_graphs.values())
    assert len(style._filter_graphs) == 2


def _kthvalue_percentile(frames: torch.Tensor, q: float) -> torch.Tensor:
    """``percentile`` as it was before it took one ``topk``: two ``kthvalue`` selections."""
    import math

    flat = frames.flatten(1)
    count = flat.shape[1]
    position = (float(q) / 100.0) * (count - 1)
    lower = int(math.floor(position))
    fraction = position - lower
    low = flat.kthvalue(lower + 1, dim=1).values
    if fraction == 0.0 or lower + 1 >= count:
        return low
    high = flat.kthvalue(lower + 2, dim=1).values
    return low + fraction * (high - low)


@pytest.mark.parametrize("q", [0.0, 0.01, 1.0, 37.3, 50.0, 62.7, 99.0, 99.5, 99.99, 100.0])
@pytest.mark.parametrize("pixels", [1, 2, 3, 7, 4096, 1024 * 1024])
def test_percentile_is_bit_identical_to_the_two_kthvalue_selections(q, pixels) -> None:
    """One ``topk`` picks the same order statistics, ties and repeated zeros included (NVBug 7202940)."""
    rng = np.random.default_rng(pixels)
    frames = rng.random((2, pixels), dtype=np.float32)
    # The vessel signal is clamped at zero, so most of a frame ties at exactly 0.
    frames[0, rng.random(pixels) < 0.7] = 0.0
    frames[1] = np.round(frames[1] * 16.0) / 16.0
    tensor = torch.from_numpy(frames)
    torch.testing.assert_close(percentile(tensor, q), _kthvalue_percentile(tensor, q), rtol=0, atol=0)
