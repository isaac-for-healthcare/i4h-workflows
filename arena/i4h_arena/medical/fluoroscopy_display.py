# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fluoroscopy display mapping and cine look as batched torch operations.

Every frame of every environment goes through these on the simulation's device, so a rendered
detector image never has to visit the host before a policy reads it. Each function reproduces a
CPU reference that tests hold it to: ``display_frames`` is ``xray_simulator.display.apply_display``,
``gaussian_blur`` is Pillow's ``GaussianBlur``, and ``CinematicStyle`` is the reference viewport's
blur, persistence, noise and vignette.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import warp as wp
import torch.nn.functional as F
from xray_simulator.config import DisplaySettings

_EPS = 1e-8
# Pillow approximates a Gaussian with this many box passes along each axis.
_BOX_PASSES = 3
# Box kernels by (radius, device), built on first use; see ``_box_kernel``.
_BOX_KERNELS: dict[tuple[float, str], torch.Tensor] = {}


def display_frames(intensity: torch.Tensor, settings: DisplaySettings, i0: float = 1.0) -> torch.Tensor:
    """Map rendered intensity ``(N, H, W)`` to display values in ``[0, 1]``, frame by frame."""
    if intensity.ndim != 3:
        raise ValueError(f"expected (N, H, W) frames, got shape {tuple(intensity.shape)}")
    if i0 <= 0.0:
        raise ValueError(f"i0 must be positive, got {i0}")
    values = (intensity.to(torch.float32) / float(i0)).clamp(0.0, 1.0)
    if settings.scaling == "log":
        low, high = settings.log_window
        line_integral = -torch.log(values.clamp(_EPS, 1.0))
        scaled = 1.0 - ((line_integral - low) / (high - low)).clamp(0.0, 1.0)
    elif settings.scaling == "transmission":
        scaled = values
    elif settings.scaling == "window":
        low, high = settings.window
        scaled = ((values - low) / (high - low)).clamp(0.0, 1.0)
    else:
        flat = values.flatten(1)
        minimum = flat.amin(dim=1)[:, None, None]
        maximum = flat.amax(dim=1)[:, None, None]
        scaled = (values - minimum) / (maximum - minimum + _EPS)
    if settings.polarity == "diagnostic":
        scaled = 1.0 - scaled
    if settings.gamma != 1.0:
        scaled = scaled.clamp(0.0, 1.0).pow(1.0 / settings.gamma)
    return scaled.clamp(0.0, 1.0)


def host_env_mask(env_mask, count: int) -> np.ndarray | None:
    """``env_mask`` as a host bool array, or ``None`` when it selects all ``count`` environments.

    A host mask is used as it is. A tensor is read to the host here, which on a GPU waits for
    every kernel queued before it, so callers read it once per frame and pass the result on.
    """
    if env_mask is None:
        return None
    mask = env_mask.cpu().numpy() if isinstance(env_mask, torch.Tensor) else np.asarray(env_mask)
    mask = mask.astype(bool, copy=False).reshape(-1)
    if len(mask) != count:
        raise ValueError(f"environment mask has {len(mask)} entries; expected {count}")
    return None if mask.all() else mask


def device_rows(rows, device) -> torch.Tensor:
    """Row indices ``rows`` as an int64 tensor on ``device``, for indexing without a boolean mask.

    On CUDA the indices are staged in pinned memory and copied asynchronously; a copy from
    pageable memory may wait for the GPU, and a boolean mask always does, since the device has to
    count its rows (NVBug 7202940).
    """
    host = torch.from_numpy(np.asarray(rows, dtype=np.int64).reshape(-1))
    device = torch.device(device)
    if device.type == "cuda":
        return host.pin_memory().to(device, non_blocking=True)
    return host.to(device)


def percentile(frames: torch.Tensor, q: float) -> torch.Tensor:
    """Per-frame ``numpy.percentile`` with linear interpolation, shape ``(N,)``.

    ``torch.quantile`` refuses inputs past 16M elements, which a batch of megapixel frames passes.
    The two order statistics come from one ``topk`` from the nearer end, not two ``kthvalue``
    selections over the whole frame: the same values, in one pass (NVBug 7202940).
    """
    flat = frames.flatten(1)
    count = flat.shape[1]
    position = (float(q) / 100.0) * (count - 1)
    lower = int(math.floor(position))
    fraction = position - lower
    interpolate = fraction != 0.0 and lower + 1 < count
    # The (lower + 1)-th and (lower + 2)-th smallest values, as the last two of the smallest
    # lower + 2 or of the largest count - lower, whichever selection is shorter.
    if lower + 2 <= count - lower:
        values = flat.topk(min(lower + 2, count), dim=1, largest=False, sorted=True).values
        low, high = values[:, lower], values[:, min(lower + 1, count - 1)]
    else:
        values = flat.topk(count - lower, dim=1, largest=True, sorted=True).values
        low, high = values[:, -1], values[:, max(-2, -(count - lower))]
    if not interpolate:
        return low
    return low + fraction * (high - low)


def _box_radius(radius: float) -> float:
    """Pillow's box radius for one of ``_BOX_PASSES`` passes approximating a Gaussian of ``radius``."""
    sigma2 = radius * radius / _BOX_PASSES
    extent = math.sqrt(12.0 * sigma2 + 1.0)
    whole = math.floor((extent - 1.0) / 2.0)
    fraction = (2 * whole + 1) * (whole * (whole + 1) - 3 * sigma2)
    fraction /= 6 * (sigma2 - (whole + 1) * (whole + 1))
    return whole + fraction


def _box_kernel(radius: float, *, device: torch.device) -> torch.Tensor:
    """A box of ``2 * radius + 1`` pixels whose fractional ends get partial weight.

    Built once per radius and device and shared, so callers must not write to it. Setting its two
    ends from Python floats copies each from host memory, which on CUDA waits for the GPU: the
    cine did that eight times per frame before the kernels were kept (NVBug 7202940).
    """
    key = (radius, str(torch.device(device)))
    kernel = _BOX_KERNELS.get(key)
    if kernel is None:
        whole = int(radius)
        kernel = torch.ones(2 * whole + 3, dtype=torch.float32, device=device)
        kernel[0] = kernel[-1] = radius - whole
        kernel = kernel / (2.0 * radius + 1.0)
        _BOX_KERNELS[key] = kernel
    return kernel


@wp.kernel
def _box_pass(
    src: wp.array3d(dtype=float),
    weights: wp.array(dtype=float),
    pad: int,
    along_x: int,
    dst: wp.array3d(dtype=float),
):
    """One of :func:`gaussian_blur`'s box passes in one launch: replicated edges, the taps, then the 8-bit rounding."""
    n, r, c = wp.tid()
    acc = float(0.0)
    for k in range(weights.shape[0]):
        rr = r
        cc = c
        if along_x != 0:
            cc = wp.clamp(c + k - pad, 0, src.shape[2] - 1)
        else:
            rr = wp.clamp(r + k - pad, 0, src.shape[1] - 1)
        acc = acc + weights[k] * src[n, rr, cc]
    dst[n, r, c] = wp.floor(acc + 0.5)


def _gaussian_blur_cuda(images: torch.Tensor, kernel: torch.Tensor, pad: int) -> torch.Tensor:
    """The passes of :func:`gaussian_blur` as one kernel each, on torch's stream: the pad, convolution and
    rounding were three launches and two full-frame copies per pass. Grey levels match it exactly."""
    wp.init()  # a no-op once Warp is up, as it is under Isaac Lab
    current = images.contiguous()
    # The passes alternate between two scratch frames; the caller's frames are only read.
    scratch = (torch.empty_like(current), torch.empty_like(current))
    weights = wp.from_torch(kernel)
    # Torch's current stream, entered without the event sync Warp adds by default: under a torch graph
    # capture that event comes from an uncaptured stream and the replayed graph would not run the passes.
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(images.device)), sync_enter=False):
        step = 0
        for along_x in (1, 0):
            for _ in range(_BOX_PASSES):
                target = scratch[step % 2]
                wp.launch(
                    _box_pass,
                    dim=tuple(current.shape),
                    inputs=[wp.from_torch(current), weights, pad, along_x],
                    outputs=[wp.from_torch(target)],
                )
                current = target
                step += 1
    return current


def gaussian_blur(grayscale: torch.Tensor, radius: float) -> torch.Tensor:
    """Pillow's ``GaussianBlur`` over ``(N, H, W)`` grey levels, rounded like its 8-bit passes.

    Pillow runs three box passes along x, then three along y, replicating edge pixels and storing
    each pass as 8 bits; the rounding is kept so the result lands on the same grey levels.
    """
    kernel = _box_kernel(_box_radius(float(radius)), device=grayscale.device)
    pad = (kernel.numel() - 1) // 2
    if grayscale.device.type == "cuda":
        return _gaussian_blur_cuda(grayscale.to(torch.float32), kernel, pad)
    images = grayscale.to(torch.float32)[:, None]
    for weights, padding in (
        (kernel.view(1, 1, 1, -1), (pad, pad, 0, 0)),
        (kernel.view(1, 1, -1, 1), (0, 0, pad, pad)),
    ):
        for _ in range(_BOX_PASSES):
            images = torch.floor(F.conv2d(F.pad(images, padding, mode="replicate"), weights) + 0.5)
    return images[:, 0]


def _cine_filters(grayscale: torch.Tensor) -> torch.Tensor:
    base = gaussian_blur(grayscale, 0.9) / 255.0
    bloom = gaussian_blur(grayscale, 2.2) / 255.0
    return (0.85 * base + 0.15 * bloom).clamp(0.0, 1.0)


@dataclass(frozen=True)
class _FiltersGraph:
    graph: torch.cuda.CUDAGraph
    grayscale: torch.Tensor
    frame: torch.Tensor


class CinematicStyle:
    """The reference viewport's cine blur, persistence, noise and vignette, per environment.

    Persistence blends each frame into the previous one, so the state is kept per stream (plain and
    contrast run) and per environment, which is the leading axis of the stored frame.
    """

    def __init__(self, *, height: int, width: int, device: torch.device, seed: int = 42) -> None:
        rows = torch.arange(height, dtype=torch.float32, device=device)[:, None]
        columns = torch.arange(width, dtype=torch.float32, device=device)[None, :]
        radius = torch.sqrt(((columns - 0.5 * width) / width) ** 2 + ((rows - 0.5 * height) / height) ** 2)
        self._vignette = (1.0 - 0.9 * radius).clamp(0.78, 1.0)
        self._persistence: dict[str, torch.Tensor] = {}
        self._valid: dict[str, torch.Tensor] = {}
        self._generators = []
        self._rng_states = None
        #: Philox offset one CUDA ``randn`` of a frame shape and dtype advances a generator by, learned from a draw.
        self._draw_offset: dict[tuple, int] = {}
        self._seed, self._device = seed, device
        # None marks a shape seen once: its eager call has let cuDNN pick algorithms to capture.
        self._filter_graphs: dict[tuple, _FiltersGraph | None] = {}

    def _filters(self, grayscale: torch.Tensor) -> torch.Tensor:
        """The blur pair, replayed as one CUDA graph per input shape on CUDA.

        At one environment its twelve convolutions and pads take twice as long to launch as to
        run, so replaying them halves the filter time and frees the host.
        """
        if grayscale.device.type != "cuda" or torch.cuda.is_current_stream_capturing():
            return _cine_filters(grayscale)
        key = (tuple(grayscale.shape), grayscale.dtype, grayscale.device)
        if key not in self._filter_graphs:
            self._filter_graphs[key] = None
            return _cine_filters(grayscale)
        entry = self._filter_graphs[key]
        if entry is None:
            static = grayscale.clone()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                frame = _cine_filters(static)
            entry = self._filter_graphs[key] = _FiltersGraph(graph, static, frame)
        entry.grayscale.copy_(grayscale)
        entry.graph.replay()
        # The next replay overwrites the graph's output, so the caller gets its own copy.
        return entry.frame.clone()

    def continuation_arrays(self, num_envs: int) -> dict:
        """Mutable per-world history and RNG bytes, including the pre-first-frame state."""
        if self._rng_states is None or len(self._rng_states) != num_envs:
            self._generators = [
                torch.Generator(device=self._device).manual_seed(self._seed + world) for world in range(num_envs)
            ]
            self._rng_states = np.stack([generator.get_state().numpy() for generator in self._generators])
            self._persistence.clear()
            self._valid.clear()
        for key in ("drr", "dsa"):
            if key not in self._persistence:
                self._persistence[key] = torch.zeros((num_envs, *self._vignette.shape), device=self._device)
                self._valid[key] = torch.zeros(num_envs, dtype=torch.bool, device=self._device)
        return {
            "rng": self._rng_states,
            **{f"history_{key}": value for key, value in self._persistence.items()},
            **{f"valid_{key}": value for key, value in self._valid.items()},
        }

    def forget(self, env_mask: torch.Tensor) -> None:
        """Start the masked environments' next frame without persistence from the last one.

        Called on episode reset, so a new episode does not open on the previous one's afterglow.
        The history is cleared in place because continuation holds these same tensors.
        """
        for valid in self._valid.values():
            if len(valid) == len(env_mask):
                valid[env_mask.to(valid.device)] = False

    def __call__(self, grayscale: torch.Tensor, *, key: str, env_mask=None) -> torch.Tensor:
        """Style ``(N, H, W)`` grey levels and return grey levels on the same 0-255 scale."""
        frame = self._filters(grayscale)
        self.continuation_arrays(len(frame))
        previous = self._persistence[key]
        persisted = torch.where(self._valid[key][:, None, None], 0.76 * previous + 0.24 * frame, frame)
        # The mask is read on the host and the selected rows indexed on the device, so neither
        # the history update nor the noise loop synchronizes on a device mask (NVBug 7202940).
        selected = host_env_mask(env_mask, len(frame))
        if selected is None:
            previous.copy_(persisted)
            self._valid[key].fill_(True)
        else:
            rows = device_rows(np.flatnonzero(selected), frame.device)
            previous[rows] = persisted[rows]
            # index_fill_ takes the value as a kernel argument; ``valid[rows] = True`` would copy
            # it from host memory and wait for the GPU.
            self._valid[key].index_fill_(0, rows, True)
        noise = torch.zeros_like(frame)
        for world, generator in enumerate(self._generators):
            if selected is not None and not selected[world]:
                continue
            # RNG state belongs to an episode, so restoring one world cannot rewind a peer.
            generator.set_state(torch.from_numpy(self._rng_states[world].copy()))
            # Drawn straight into the row: the same values as assigning a drawn frame, one copy fewer.
            on_cuda = frame.device.type == "cuda"
            before = generator.get_offset() if on_cuda else 0
            torch.randn(frame.shape[1:], generator=generator, device=frame.device, dtype=frame.dtype, out=noise[world])
            if on_cuda:
                self._draw_offset[(tuple(frame.shape[1:]), frame.dtype)] = generator.get_offset() - before
            self._rng_states[world] = generator.get_state().numpy()
        styled = ((persisted + 0.012 * noise).clamp(0.0, 1.0) * self._vignette).pow(1.06).clamp(0.0, 1.0)
        return torch.round(255.0 * styled)


    def skip_draw(self, shape: tuple[int, ...], *, dtype: torch.dtype = torch.float32, env_mask=None) -> None:
        """Advance the selected worlds' RNG exactly as one ``__call__`` of a ``shape`` frame would.

        For a stream whose frame nobody reads: every later draw stays the one it would have been.
        On CUDA the Philox offset moves by what a draw of that shape took, learned from the stream
        drawn just before it in the same frame; a CPU generator has no offset, so it draws and drops.
        """
        shape = tuple(int(size) for size in shape)
        increment = self._draw_offset.get((shape, dtype)) if self._device.type == "cuda" else None
        selected = host_env_mask(env_mask, len(self._generators))
        scratch = None
        for world, generator in enumerate(self._generators):
            if selected is not None and not selected[world]:
                continue
            generator.set_state(torch.from_numpy(self._rng_states[world].copy()))
            if increment is not None:
                generator.set_offset(generator.get_offset() + increment)
            else:
                if scratch is None:
                    scratch = torch.empty(shape, device=self._device, dtype=dtype)
                torch.randn(shape, generator=generator, device=self._device, dtype=dtype, out=scratch)
            self._rng_states[world] = generator.get_state().numpy()


def vessel_overlay(rgb: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Tint ``(N, H, W, 3)`` uint8 frames cyan where the contrast run shows vessel."""
    result = rgb.to(torch.float32)
    keep = 1.0 - alpha
    tinted = torch.stack(
        (result[..., 0] * keep, result[..., 1] * keep + 255.0 * alpha, result[..., 2] * keep + 255.0 * alpha),
        dim=-1,
    )
    return tinted.clamp(0.0, 255.0).to(torch.uint8)
