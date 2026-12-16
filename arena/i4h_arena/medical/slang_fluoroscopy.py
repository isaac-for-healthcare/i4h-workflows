# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Patient-backed Slang DRR adapter for the Arena fluoroscopy sensor."""

from __future__ import annotations

import contextlib
import json
import logging
import time
import weakref
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch
from xray_simulator.absorbers import CatheterAttenuation, CatheterMaterial, DetectorRays
from xray_simulator.config import DisplaySettings
from xray_simulator.display import calibrate_display
from xray_simulator.vessel import VesselContrast, VesselState, subtract

from i4h_arena.profiling import phase as nvtx_range

from .carm import CArmState
from .catheter import CatheterState
from .centerline import ordered_centerline_path
from .fluoroscopy_display import CinematicStyle, device_rows, display_frames, host_env_mask, percentile, vessel_overlay
from .fluoroscopy_guidance import OVERLAY_PALETTE, draw_catheter_annotation_layer, draw_catheter_guidance_layer
from .patient_volume import PatientVolume
from .slang_cuda import DEVICE_FAILURE, cuda_device_error
from .vessel_motion import VesselMotion
from .vessel_twin import vessel_contrast as build_vessel_contrast

logger = logging.getLogger("i4h_arena.fluoroscopy")

# Window adjustments are expressed against the window fitted from the first frame rather than
# in absolute line-integral units, because the useful range depends on patient size and on the
# μ scaling baked into the twin. A slider in absolute units would need different bounds per
# patient; a multiple of the fitted width behaves the same way on every twin.
_DISPLAY_CONTROL_BOUNDS = {
    "window_level": (-1.0, 1.0),
    "window_width": (0.25, 4.0),
}


#: Frames left out of the frame-time summary: the first renders compile shaders and allocate.
FRAME_TIME_WARMUP_FRAMES = 10
#: Timed frames between two frame-time summary lines; one more is logged when the renderer closes.
FRAME_TIME_LOG_EVERY = 500


def _print_frame_time(text: str) -> None:
    # Printed like the other run diagnostics: the launchers leave Python logging at its WARNING default.
    print(f"[fluoroscopy] {text}", flush=True)


class FrameTimeLog:
    """Wall time of each rendered frame, summarised in the run's output without a profiler.

    One frame is one ``render`` call, which images every environment of the batch. The first
    ``warmup`` frames are counted but not timed, because they include shader compilation and
    first-use allocation. A summary line is logged every ``every`` timed frames and once more
    by :meth:`close`; between lines the cost is two clock reads and a few additions per frame.
    """

    def __init__(
        self,
        label: str,
        *,
        warmup: int = FRAME_TIME_WARMUP_FRAMES,
        every: int = FRAME_TIME_LOG_EVERY,
        log: Callable[[str], None] = _print_frame_time,
    ) -> None:
        self.label = label
        self.warmup = max(0, int(warmup))
        self.every = max(0, int(every))
        self._log = log
        self.skipped = 0
        self.frames = 0
        self.total_s = 0.0
        self.max_s = 0.0
        self.num_envs = 0
        self._closed_at: int | None = None

    def add(self, seconds: float, num_envs: int) -> None:
        """Count one frame that took ``seconds`` of wall time for ``num_envs`` environments."""
        if self.skipped < self.warmup:
            self.skipped += 1
            return
        self.frames += 1
        self.total_s += float(seconds)
        self.max_s = max(self.max_s, float(seconds))
        self.num_envs = int(num_envs)
        if self.every and self.frames % self.every == 0:
            self._log(self.summary())

    @property
    def mean_ms(self) -> float | None:
        """Mean wall time of the timed frames in milliseconds, or ``None`` before the first one."""
        return 1000.0 * self.total_s / self.frames if self.frames else None

    def summary(self, *, final: bool = False) -> str:
        when = " at close" if final else ""
        if not self.frames:
            return (
                f"frame time on {self.label}{when}: no frame timed; "
                f"{self.skipped} frames rendered, all within the {self.warmup} warm-up frames"
            )
        envs = f"{self.num_envs} env" + ("" if self.num_envs == 1 else "s")
        return (
            f"frame time on {self.label}{when}: {self.mean_ms:.2f} ms per frame "
            f"(max {1000.0 * self.max_s:.2f} ms) over {self.frames} frames of {envs}, "
            f"after {self.skipped} warm-up frames"
        )

    def close(self) -> None:
        """Log the summary for the whole run, once per stretch of frames since the last close."""
        if self.frames + self.skipped == 0 or self._closed_at == self.frames + self.skipped:
            return
        self._closed_at = self.frames + self.skipped
        self._log(self.summary(final=True))


# What the pinned xray_simulator's SlangDiffDRRRenderer._init_slang creates before it uploads
# the volume; it takes no device argument, so a second renderer would open a second device.
_SHARED_SLANG_STATE = ("_device", "_module", "_forward_fn", "_forward_batch_fn", "_backward_fn", "_normalize_fn")


def _renderer_sharing_device(renderer_class: type, source: object) -> type:
    """Return a renderer class whose instances reuse ``source``'s Slang device and kernels.

    Only the volume and output textures are new. A second Slang device per process fails on a
    multi-GPU host when CUDA_VISIBLE_DEVICES hides GPU 0, which is where the RLinf simulator
    runs by default, and recompiling the same shader for it is wasted work.
    """

    class SharedDeviceRenderer(renderer_class):
        def _init_slang(self) -> None:
            for name in _SHARED_SLANG_STATE:
                setattr(self, name, getattr(source, name))
            # Batched pose/output buffers belong to each volume renderer.
            self._batch_cache = None
            self._create_resources()

    return SharedDeviceRenderer


def _simulation_cuda_context(device: torch.device):
    """Make the simulation GPU's CUDA context current for the block; a no-op off CUDA."""
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


def _cuda_context_handles(device: torch.device) -> list:
    """The native handles of ``device``'s CUDA context, the one PyTorch, Warp and Newton use."""
    import slangpy  # noqa: PLC0415 - only the CUDA fluoroscopy path needs it

    with torch.cuda.device(device):
        # Selecting the device does not create its context; the first allocation does.
        torch.zeros(1, device=device)
        return slangpy.get_cuda_current_context_native_handles()


def _renderer_on_cuda_context(renderer_class: type, handles: list) -> type:
    """Return a renderer class whose Slang CUDA device is built on an existing CUDA context.

    The pinned xray_simulator creates its device with ``slangpy.create_device(device_type)``
    and no device argument, so Slang opens its own context on the first GPU. When the
    simulation runs on another one (``--device cuda:1``), the frames it hands to PyTorch and
    the kernels it launches belong to a context that is not current, and the first dispatch
    aborts with CUDA_ERROR_INVALID_HANDLE. Built from the simulation's context instead, the
    device, its buffers and the torch tensors read from them share one GPU and one context.
    """

    class CudaContextRenderer(renderer_class):
        def _init_slang(self) -> None:
            import slangpy  # noqa: PLC0415

            create_device = slangpy.create_device

            def create_on_context(*args, **kwargs):
                kwargs.setdefault("existing_device_handles", handles)
                return create_device(*args, **kwargs)

            slangpy.create_device = create_on_context
            try:
                super()._init_slang()
            finally:
                slangpy.create_device = create_device

    return CudaContextRenderer


def _build_renderer(renderer_class: type, volume: np.ndarray, spacing_zyx_mm, cfg, device_type: str, **kwargs):
    try:
        return renderer_class(volume, spacing_zyx_mm, cfg=cfg, **kwargs)
    except RuntimeError as error:
        if device_type == "cuda" and DEVICE_FAILURE in str(error):
            raise RuntimeError(cuda_device_error(error)) from error
        raise


def _contrast_bolus_mask(patient: PatientVolume) -> np.ndarray:
    """Build the thin centerline-derived mask used by the reference DSA view."""
    centerline = patient.twin.centerline()
    if centerline is None:
        vessel_mask = patient.twin.vessel_mask_kji()
        if vessel_mask is None:
            raise ValueError("DSA fluoroscopy requires a centerline or vessel_mask in the patient twin")
        return vessel_mask

    from scipy.ndimage import binary_dilation, generate_binary_structure

    points_patient_mm = ordered_centerline_path(
        centerline.points_mm,
        centerline.edges,
        target_spacing_mm=0.65 * patient.twin.width_mm / 40.0,
        radii_mm=centerline.radii_mm,
    )
    patient_to_voxel = np.linalg.inv(patient.voxel_to_volume_mm)
    indices_xyz = np.rint(points_patient_mm @ patient_to_voxel[:3, :3].T + patient_to_voxel[:3, 3]).astype(np.int64)
    shape_xyz = np.asarray(patient.shape_zyx[::-1], dtype=np.int64)
    valid = np.all((indices_xyz >= 0) & (indices_xyz < shape_xyz), axis=1)
    indices_xyz = indices_xyz[valid]
    mask = np.zeros(patient.shape_zyx, dtype=np.uint8)
    mask[indices_xyz[:, 2], indices_xyz[:, 1], indices_xyz[:, 0]] = 1

    # Match the reference's tight connected guide tube rather than boosting
    # the complete artery tree, which produces a dark projected blob.
    dilation_mm = 1.2
    iterations = max(1, int(round(dilation_mm / min(patient.spacing_xyz_mm))))
    return binary_dilation(
        mask,
        structure=generate_binary_structure(3, 1),
        iterations=iterations,
    ).astype(np.uint8)


def _broadcast_vessel(state: VesselState, num_envs: int) -> VesselState:
    """Repeat a single-environment vessel across a batch that shares one anatomy."""
    if isinstance(state.points_mm, torch.Tensor):
        return VesselState(
            points_mm=state.points_mm.expand(num_envs, -1, -1),
            edges=state.edges,
            radii_mm=state.radii_mm.expand(num_envs, -1),
            mu_per_mm=state.mu_per_mm.expand(num_envs, -1),
        )
    return VesselState(
        points_mm=np.repeat(state.points_mm, num_envs, axis=0),
        edges=state.edges,
        radii_mm=np.repeat(state.radii_mm, num_envs, axis=0),
        mu_per_mm=np.repeat(state.mu_per_mm, num_envs, axis=0),
    )


def _select_env(state: VesselState, env_index: int) -> VesselState:
    """One environment's vessel, kept as a batch of one so the kernel's launch shape is unchanged."""
    return VesselState(
        points_mm=state.points_mm[env_index : env_index + 1],
        edges=state.edges,
        radii_mm=state.radii_mm[env_index : env_index + 1],
        mu_per_mm=state.mu_per_mm[env_index : env_index + 1],
    )


@dataclass(frozen=True, slots=True)
class ProjectionGeometry:
    """Slang pose plus matrices needed to project the catheter consistently."""

    rotation_zxy_rad: tuple[float, float, float]
    translation_xyz_mm: tuple[float, float, float]
    source_to_detector_mm: float
    source_to_isocenter_mm: float
    pixel_spacing_mm: float
    local_to_volume: np.ndarray
    isocenter_volume_mm: np.ndarray

    def rays(self, *, width: int, height: int) -> DetectorRays:
        """The renderer's detector rays for this pose, in volume millimetres."""
        return DetectorRays.from_axes(
            self.local_to_volume,
            self.isocenter_volume_mm,
            source_to_detector_mm=self.source_to_detector_mm,
            source_to_isocenter_mm=self.source_to_isocenter_mm,
            width=width,
            height=height,
            pixel_spacing_mm=self.pixel_spacing_mm,
        )


def _matrix_to_zxy(matrix: np.ndarray) -> tuple[float, float, float]:
    """Invert the renderer's Rz * Rx * Ry Euler convention."""
    sx = float(np.clip(matrix[2, 1], -1.0, 1.0))
    rx = float(np.arcsin(sx))
    if abs(float(np.cos(rx))) < 1e-7:
        ry = 0.0
        rz = float(np.arctan2(matrix[1, 0], matrix[0, 0]))
    else:
        ry = float(np.arctan2(-matrix[2, 0], matrix[2, 2]))
        rz = float(np.arctan2(-matrix[0, 1], matrix[1, 1]))
    return rx, ry, rz


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``np.cross`` of two 3-vectors, without its axis handling; the same IEEE operations."""
    return np.array((a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]))


def _isclose(a: float, b: float, *, rtol: float, atol: float) -> bool:
    """``np.isclose`` for two finite scalars: ``|a - b| <= atol + rtol * |b|``."""
    return abs(a - b) <= atol + rtol * abs(b)


def _solved_projection(
    source: np.ndarray,
    detector: np.ndarray,
    axis_end: np.ndarray,
    center_xyz_mm: np.ndarray,
    pixel_spacing_mm: float,
) -> ProjectionGeometry:
    """One environment's projection from its source, detector centre and axis end in volume millimetres."""
    z_axis = detector - source
    sdd = float(np.linalg.norm(z_axis))
    if sdd < 1e-6:
        raise ValueError("C-arm source and detector center must be distinct")
    z_axis /= sdd
    x_axis = axis_end - detector
    x_axis -= z_axis * float(np.dot(x_axis, z_axis))
    if np.linalg.norm(x_axis) < 1e-8:
        candidate = np.eye(3)[int(np.argmin(np.abs(z_axis)))]
        x_axis = candidate - z_axis * float(np.dot(candidate, z_axis))
    x_axis /= np.linalg.norm(x_axis)
    y_axis = _cross3(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = _cross3(y_axis, z_axis)
    local_to_volume = np.column_stack((x_axis, y_axis, z_axis))

    sid = 0.5 * sdd
    isocenter = source + sid * z_axis
    translation = isocenter - center_xyz_mm
    return ProjectionGeometry(
        rotation_zxy_rad=_matrix_to_zxy(local_to_volume),
        translation_xyz_mm=tuple(float(value) for value in translation),
        source_to_detector_mm=sdd,
        source_to_isocenter_mm=sid,
        pixel_spacing_mm=pixel_spacing_mm,
        local_to_volume=local_to_volume,
        isocenter_volume_mm=isocenter,
    )


def _square_pixel_spacing_mm(carm: CArmState, *, width: int, height: int) -> float:
    pixel_spacing_x = 1000.0 * float(carm.detector_size_m[0]) / float(width)
    pixel_spacing_y = 1000.0 * float(carm.detector_size_m[1]) / float(height)
    if not _isclose(pixel_spacing_x, pixel_spacing_y, rtol=1e-3, atol=1e-6):
        raise ValueError("the upstream xray_simulator renderer currently requires square detector pixels")
    return 0.5 * (pixel_spacing_x + pixel_spacing_y)


def solve_projection_geometry(
    patient: PatientVolume,
    carm: CArmState,
    *,
    width: int,
    height: int,
    env_index: int = 0,
) -> ProjectionGeometry:
    """Convert Isaac C-arm prim poses into the renderer's centred volume coordinates."""
    return solve_projection_geometries(patient, carm, [env_index], width=width, height=height)[0]


def solve_projection_geometries(
    patient: PatientVolume,
    carm: CArmState,
    env_indices: Sequence[int],
    *,
    width: int,
    height: int,
) -> list[ProjectionGeometry]:
    """:func:`solve_projection_geometry` for several environments of one patient.

    The three world points of every environment are moved into volume millimetres in one
    transform each, and the per-environment frame is built by the same operations as for one
    environment, so each result equals the single-environment solve bit for bit.
    """
    rows = np.asarray(env_indices, dtype=np.int64)
    pixel_spacing_mm = _square_pixel_spacing_mm(carm, width=width, height=height)
    if not len(rows):
        return []
    detector_world = np.asarray(carm.detector_center_world_m)[rows]
    sources = patient.world_to_volume_mm(np.asarray(carm.source_world_m)[rows])
    detectors = patient.world_to_volume_mm(detector_world)
    axis_ends = patient.world_to_volume_mm(detector_world + np.asarray(carm.detector_x_axis_world)[rows])
    center = patient.center_xyz_mm
    return [
        _solved_projection(sources[i], detectors[i], axis_ends[i], center, pixel_spacing_mm) for i in range(len(rows))
    ]


_OVERLAY_PALETTES: dict[str, torch.Tensor] = {}


def _composite_overlay(frames: torch.Tensor, layer: torch.Tensor) -> torch.Tensor:
    """``(N, H, W, 3)`` uint8 frames with each nonzero index of ``layer`` painted its palette colour."""
    palette = _OVERLAY_PALETTES.get(str(frames.device))
    if palette is None:
        palette = torch.as_tensor(OVERLAY_PALETTE, device=frames.device)
        _OVERLAY_PALETTES[str(frames.device)] = palette
    # One pass over the frame: gather every pixel's palette colour, keep the frame where it is 0.
    return torch.where(layer[..., None] > 0, palette[layer.long()], frames)


class _PatientBatch:
    """Which patient's renderer owns each environment of a batch, and their marches stitched together."""

    def __init__(self, renderers: Sequence[SlangFluoroscopyRenderer], env_patient: np.ndarray, device: torch.device):
        self.renderers = list(renderers)
        self.env_patient = np.asarray(env_patient, dtype=np.int64)
        if self.env_patient.ndim != 1 or not len(self.env_patient):
            raise ValueError("env_patient must name one patient per environment")
        if self.env_patient.min() < 0 or self.env_patient.max() >= len(self.renderers):
            raise ValueError(f"env_patient must index the {len(self.renderers)} patient renderers")
        self.groups = [
            (renderer, np.flatnonzero(self.env_patient == index)) for index, renderer in enumerate(self.renderers)
        ]
        self.groups = [(renderer, envs) for renderer, envs in self.groups if len(envs)]
        self._rows = [device_rows(envs, device) for _, envs in self.groups]
        #: Per volume kind, the patient marches the last stitched frame was built from, and that frame.
        self._stitched: dict[bool, tuple[list[torch.Tensor], torch.Tensor]] = {}

    def owner(self, env_index: int) -> SlangFluoroscopyRenderer:
        return self.renderers[int(self.env_patient[env_index])]

    def march(self, projections: list[ProjectionGeometry], *, dsa: bool) -> torch.Tensor:
        """Transmission ``(N, H, W)``, each environment marched through its own patient's volume.

        Each patient's renderer keeps its own last march, so a static C-arm marches every volume
        once; the stitched frame is then reused as long as no patient marched again.
        """
        parts = []
        for renderer, envs in self.groups:
            volume = renderer._dsa_renderer if dsa else renderer._renderer
            parts.append(renderer._render_volume(volume, [projections[env] for env in envs]))
        last = self._stitched.get(dsa)
        if last is not None and len(last[0]) == len(parts) and all(a is b for a, b in zip(last[0], parts)):
            return last[1]
        first = parts[0]
        stitched = torch.empty((len(self.env_patient), *first.shape[1:]), dtype=first.dtype, device=first.device)
        for rows, part in zip(self._rows, parts):
            stitched[rows] = part
        self._stitched[dsa] = (parts, stitched)
        return stitched


class SlangFluoroscopyRenderer:
    """Render patient attenuation with upstream xray_simulator and composite catheter geometry."""

    _batch: _PatientBatch | None = None

    def __init__(
        self,
        patient: PatientVolume,
        carm: CArmState,
        *,
        width: int,
        height: int,
        step_mm: float,
        device_type: str,
        dsa: bool = False,
        dsa_boost: float = 6.0,
        dsa_gamma: float = 1.0,
        vessel_contrast: bool = False,
        carve_supersample: int = 1,
        dsa_reference_mg_per_ml: float = 60.0,
        visual_style: str = "default",
        display: DisplaySettings | None = None,
        catheter_attenuation: bool = True,
        catheter_material: CatheterMaterial | None = None,
        catheter_device: str | None = None,
        share_device_with: SlangFluoroscopyRenderer | None = None,
        label: str | None = None,
        hardware_sampling: bool = False,
        guidance: bool = True,
    ) -> None:
        """
        Args:
            hardware_sampling: March both volumes (the DRR and, without ``vessel_contrast``, the
                boosted DSA volume) with one hardware-filtered texture sample per step instead
                of eight blended in software. Faster, and different only by the texture unit's
                fixed-point filter weights; off by default because that changes pixels
                (NVBug 7202940).
            guidance: Draw the catheter guidance strokes onto the ``guidance`` and
                ``dsa_guidance`` frames. They are rasterized on the host, one environment at a
                time, so turning them off saves that work for a reader of only ``rgb`` and
                ``dsa``, whose pixels it leaves unchanged.
            share_device_with: Another patient's renderer whose Slang device and
                compiled kernels this one reuses, so several patients render in
                one process on one device.
            label: Names this renderer in its frame-time log lines, after the device, when
                one process renders several patients.
            vessel_contrast: Carve the contrast lumen out of the volume and
                composite it back per frame as moving, injectable geometry. Off
                by default, which keeps ``dsa_boost``'s static voxel multiply.
                Turning it on is what makes the vessel deform and the contrast
                wash in and out; it also makes DSA a true subtraction, so the
                second boosted volume and its per-frame render go away.
            carve_supersample: Sub-voxel samples per axis for the carve boundary.
                Build-time cost only, cubic in this value.
            dsa_reference_mg_per_ml: Iodine concentration that renders the subtracted channel
                saturated. The default is roughly what a power injection reaches intra-arterially
                once aortic flow has diluted the stock: 350 mg I/mL at 20 mL/s into about
                100 mL/s of blood comes out near 60.
        """
        self._patient = patient
        self._display = display if display is not None else DisplaySettings()
        self._display_states = None
        self._gamma: tuple[tuple[float, ...], torch.Tensor] | None = None
        self._display_calibrated = False
        self._base_log_window: tuple[float, float] | None = None
        self._window_level = 0.0
        self._window_width = 1.0
        self._catheter_attenuation = (
            CatheterAttenuation(catheter_material, device=catheter_device) if catheter_attenuation else None
        )
        self.width = int(width)
        self.height = int(height)
        self._dsa = bool(dsa)
        self._guidance = bool(guidance)
        self._dsa_gamma = float(np.clip(dsa_gamma, 0.3, 3.0))
        self._visual_style = str(visual_style)
        if self._visual_style not in {"default", "cinematic"}:
            raise ValueError("visual_style must be 'default' or 'cinematic'")
        # Frames stay on the device the catheter is composited on, the simulation's own.
        self._device = torch.device(catheter_device) if catheter_device is not None else torch.device("cpu")
        self._device_type = str(device_type)
        self.frame_time = FrameTimeLog(f"{self._device_type}" + (f" ({label})" if label else ""))
        # A run that never stops its simulation still gets the closing line, at interpreter exit.
        weakref.finalize(self, self.frame_time.close)
        self._cinematic = (
            CinematicStyle(height=self.height, width=self.width, device=self._device)
            if self._visual_style == "cinematic"
            else None
        )
        self._projection = solve_projection_geometry(patient, carm, width=width, height=height)
        logger.info(
            "initial projection rotation_zxy_deg=%s translation_mm=%s source_world_m=%s detector_world_m=%s",
            tuple(round(float(np.degrees(value)), 3) for value in self._projection.rotation_zxy_rad),
            tuple(round(float(value), 3) for value in self._projection.translation_xyz_mm),
            tuple(round(float(value), 6) for value in carm.source_world_m[0]),
            tuple(round(float(value), 6) for value in carm.detector_center_world_m[0]),
        )

        from xray_simulator.rendering.diffdrr_slang_renderer import SlangDiffDRRConfig, SlangDiffDRRRenderer

        projection = self._projection
        base_config = SlangDiffDRRConfig(
            det_height_px=self.height,
            det_width_px=self.width,
            pixel_spacing_mm=projection.pixel_spacing_mm,
            source_to_detector_mm=projection.source_to_detector_mm,
            source_to_isocenter_mm=projection.source_to_isocenter_mm,
            step_mm=float(step_mm),
            normalize=False,
            invert=False,
            device_type=device_type,
            hardware_sampling=bool(hardware_sampling),
        )
        # The renderer marches the native grid through its voxel-to-patient affine and poses
        # about the grid centre, the same centre solve_projection_geometry measures from.
        # A renderer shares another one's Slang device when asked; otherwise a CUDA renderer is put
        # on the simulation GPU's own context, where the frames it hands to PyTorch are composited.
        # On Vulkan or without a simulation GPU it is left as is.
        if share_device_with is not None:
            renderer_class = _renderer_sharing_device(SlangDiffDRRRenderer, share_device_with._renderer)
        elif device_type == "cuda" and self._device.type == "cuda":
            renderer_class = _renderer_on_cuda_context(SlangDiffDRRRenderer, _cuda_context_handles(self._device))
        else:
            renderer_class = SlangDiffDRRRenderer
        # With the lumen carved out, what the volume renderer produces is the contrast-free mask
        # frame, and every frame's contrast is composited on top of it. That is the whole reason
        # a bolus can wash in and a wall can move: neither is in the voxels any more.
        self._vessel: VesselContrast | None = None
        self._world_to_volume_linear_cache: dict[str, torch.Tensor] = {}
        self._dsa_display: DisplaySettings | None = None
        render_volume = patient.mu_volume
        if vessel_contrast:
            self._vessel = build_vessel_contrast(patient, supersample=int(carve_supersample), device=catheter_device)
            render_volume = self._vessel.mask_volume
            if self._dsa:
                window = self._vessel.subtracted_window(
                    self._projection.rays(width=self.width, height=self.height), dsa_reference_mg_per_ml
                )
                self._dsa_display = replace(self._display, scaling="log", log_window=window)
                logger.info(
                    "subtracted-channel window set to line integral %s, from %.0f mg I/mL",
                    tuple(round(value, 5) for value in window),
                    dsa_reference_mg_per_ml,
                )
            carve = self._vessel.carve
            logger.info(
                "carved %d voxels (%.1f mL) of contrast lumen; compositing it back at mu %.5f /mm",
                carve.carved_voxels,
                carve.carved_volume_ml,
                carve.contrast_mu_per_mm,
            )

        with self._slang_context():
            self._renderer = _build_renderer(
                renderer_class,
                render_volume,
                patient.spacing_zyx_mm,
                base_config,
                device_type,
                voxel_to_world_mm=patient.voxel_to_volume_mm,
            )
        self._dsa_renderer = None
        # The last march of each renderer, keyed by its id: (rotations, translations, transmission).
        self._marches: dict[int, tuple[np.ndarray, np.ndarray, torch.Tensor]] = {}
        # The last frame's projections: (detector size, (N, 9) C-arm poses, owners, projections).
        self._projections: tuple[tuple[float, float], np.ndarray, list, list[ProjectionGeometry]] | None = None
        #: Detector rays per projection, keyed by the projection object's id and holding the object
        #: itself so a reused id cannot match; an unchanged pose keeps its projection, and so its rays.
        self._rays_cache: dict[int, tuple[ProjectionGeometry, DetectorRays]] = {}
        if self._dsa and vessel_contrast:
            # Nothing to build: the mask is the carved volume this renderer already produces, so
            # subtraction needs no second pass over the anatomy.
            pass
        elif self._dsa:
            vessel_mask = _contrast_bolus_mask(patient)
            if vessel_mask.shape != patient.mu_volume.shape:
                raise ValueError(
                    f"contrast bolus mask shape {vessel_mask.shape} does not match attenuation volume "
                    f"{patient.mu_volume.shape}"
                )
            boosted_volume = patient.mu_volume.copy()
            boosted_volume[vessel_mask > 0] *= float(dsa_boost)
            with self._slang_context():
                self._dsa_renderer = _build_renderer(
                    _renderer_sharing_device(SlangDiffDRRRenderer, self._renderer),
                    boosted_volume,
                    patient.spacing_zyx_mm,
                    base_config,
                    device_type,
                    voxel_to_world_mm=patient.voxel_to_volume_mm,
                )

    @property
    def batches_patients(self) -> bool:
        """Whether each render images every environment through its own patient (:meth:`batch_patients`)."""
        return self._batch is not None

    def batch_patients(self, renderers: Sequence[SlangFluoroscopyRenderer], env_patient) -> None:
        """Render every environment from now on, each through ``renderers[env_patient[env]]``'s patient.

        This renderer keeps the per-environment display, cine, catheter and overlay work for the
        whole batch, and asks each patient's renderer only for what depends on its anatomy: the
        projection, the volume march and where the catheter sits in its volume. A frame is then one
        pass over the batch rather than one per patient, each with its own launches and its own
        wait for the GPU. The renderers must share this one's detector and display settings, as
        the sensor builds them.

        Raises:
            ValueError: If a renderer carves a vessel lumen (``vessel_contrast``), whose per-frame
                contrast is composited per patient, or ``env_patient`` does not index ``renderers``.
        """
        if any(renderer._vessel is not None for renderer in renderers):
            raise ValueError(
                "vessel_contrast renderers composite each patient's lumen separately; render them per patient"
            )
        self._batch = _PatientBatch(renderers, env_patient, self._device)

    def _owner(self, env_index: int) -> SlangFluoroscopyRenderer:
        """The renderer whose patient environment ``env_index`` holds."""
        return self if self._batch is None else self._batch.owner(env_index)

    def _march(self, projections: list[ProjectionGeometry], *, dsa: bool = False) -> torch.Tensor:
        if self._batch is not None:
            return self._batch.march(projections, dsa=dsa)
        return self._render_volume(self._dsa_renderer if dsa else self._renderer, projections)

    def _volume_points(self, positions_world_m: np.ndarray) -> np.ndarray:
        """``(N, M, 3)`` world positions in each environment's own patient volume, in millimetres."""
        if self._batch is None:
            return self._patient.world_to_volume_mm(positions_world_m.reshape(-1, 3)).reshape(positions_world_m.shape)
        points = np.empty(positions_world_m.shape, dtype=np.float64)
        for renderer, envs in self._batch.groups:
            group = positions_world_m[envs]
            points[envs] = renderer._patient.world_to_volume_mm(group.reshape(-1, 3)).reshape(group.shape)
        return points

    def _slang_context(self):
        """The CUDA context the Slang device lives on, current while it allocates or dispatches."""
        if self._device_type == "cuda":
            return _simulation_cuda_context(self._device)
        return contextlib.nullcontext()

    def _display_snapshot(self):
        return dict(
            display=asdict(self._display),
            calibrated=self._display_calibrated,
            base=self._base_log_window,
            level=self._window_level,
            width=self._window_width,
            gamma=self._dsa_gamma,
        )

    @staticmethod
    def _decode_display(row):
        state = json.loads(row.tobytes().split(b"\0", 1)[0])
        if set(state) != {"display", "calibrated", "base", "level", "width", "gamma"}:
            raise ValueError("fluoroscopy display continuation layout mismatch")
        for key in ("window", "log_window"):
            state["display"][key] = tuple(state["display"][key])
        state["display"] = DisplaySettings(**state["display"])
        return state

    def _load_display(self, state):
        self._display = state["display"]
        self._display_calibrated = state["calibrated"]
        self._base_log_window = tuple(state["base"]) if state["base"] is not None else None
        self._window_level, self._window_width, self._dsa_gamma = state["level"], state["width"], state["gamma"]

    def _store_display(self, world):
        data = json.dumps(self._display_snapshot(), allow_nan=False, sort_keys=True).encode()
        if len(data) >= self._display_states.shape[1]:
            raise ValueError("fluoroscopy display continuation exceeds capacity")
        self._display_states[world].fill(0)
        self._display_states[world, : len(data)] = np.frombuffer(data, np.uint8)

    def continuation_arrays(self, num_envs):
        """Per-world fitted display settings, cinematic history and random state."""
        if self._display_states is None or len(self._display_states) != num_envs:
            self._display_states = np.zeros((num_envs, 4096), np.uint8)
            for world in range(num_envs):
                self._store_display(world)
        state = {"display": self._display_states}
        if self._cinematic is not None:
            state.update(self._cinematic.continuation_arrays(num_envs))
        return state

    def forget_history(self, env_mask: np.ndarray) -> None:
        """Drop the cine persistence of the environments an episode reset selects."""
        if self._cinematic is not None:
            self._cinematic.forget(torch.as_tensor(env_mask, dtype=torch.bool, device=self._device))

    def sync_display_state(self):
        """Expose env 0's restored settings to the operator panel."""
        if self._display_states is not None:
            self._load_display(self._decode_display(self._display_states[0]))

    def _update_display_states(self, update):
        """Apply an operator control without replacing other worlds' fitted windows."""
        if self._display_states is None:
            update()
            return
        for world in range(len(self._display_states)):
            self._load_display(self._decode_display(self._display_states[world]))
            update()
            self._store_display(world)
        self.sync_display_state()

    def _map_display(self, transmission, boosted, env_mask):
        """Map each world through its own display settings, one batch per distinct setting.

        Worlds normally share one fitted window, so this is one ``display_frames`` call per
        stream rather than one per world. ``env_mask`` is best a host mask: a device one is read
        back here, which waits for the frame's queued renders.
        """
        num_envs = len(transmission)
        self.continuation_arrays(num_envs)
        selected = host_env_mask(env_mask, num_envs)
        states = [self._decode_display(row) for row in self._display_states]
        for world in range(num_envs) if selected is None else np.flatnonzero(selected):
            if not states[world]["calibrated"]:
                self._load_display(states[world])
                self._calibrate_display(transmission[world].cpu().numpy())
                self._store_display(world)
                states[world] = self._decode_display(self._display_states[world])
        worlds_by_display: dict[DisplaySettings, list[int]] = {}
        for world, state in enumerate(states):
            worlds_by_display.setdefault(state["display"], []).append(world)
        plain = torch.empty(transmission.shape, dtype=torch.float32, device=transmission.device)
        contrast = torch.empty(boosted.shape, dtype=torch.float32, device=boosted.device)
        # Without a DSA march the contrast run is the plain transmission: map it once.
        same = boosted is transmission
        for settings, worlds in worlds_by_display.items():
            if len(worlds) == num_envs:
                plain = display_frames(transmission, settings)
                contrast = plain if same else display_frames(boosted, settings)
                break
            rows = device_rows(worlds, transmission.device)
            plain[rows] = display_frames(transmission[rows], settings)
            if not same:
                contrast[rows] = display_frames(boosted[rows], settings)
        if same:
            contrast = plain
        self.sync_display_state()
        # Uploaded only when a world's gamma changes: a per-frame upload is a device sync.
        gammas = tuple(state["gamma"] for state in states)
        if self._gamma is None or self._gamma[0] != gammas:
            self._gamma = (gammas, torch.tensor(gammas, device=self._device)[:, None, None])
        return plain, contrast, self._gamma[1]

    def render(
        self,
        catheter: CatheterState,
        carm: CArmState | None = None,
        vessel: VesselState | None = None,
        *,
        env_mask=None,
    ) -> dict[str, torch.Tensor]:
        """Render one detector frame per environment, and time it for :attr:`frame_time`.

        The time runs until the frames are complete on the simulation GPU: the synchronize waits
        for the work the frame queued, which no host copy of a frame waits for any more.
        """
        start = time.perf_counter()
        frames = self._render(catheter, carm, vessel, env_mask=env_mask)
        if self._device.type == "cuda":
            # The frame's torch work makes no synchronizing call, so most of its GPU time shows
            # here on the host. A CUDA timeline shows no CUDA synchronize or blocking-copy call in
            # fluoroscopy.drr/dsa, but fluoroscopy.dsa still takes ~3 ms of unexplained host time,
            # possibly a wait inside the second Slang dispatch (NVBug 7202940).
            with nvtx_range("fluoroscopy.wait"):
                torch.cuda.synchronize(self._device)
        self.frame_time.add(time.perf_counter() - start, catheter.num_envs)
        return frames

    def _render(
        self,
        catheter: CatheterState,
        carm: CArmState | None,
        vessel: VesselState | None,
        *,
        env_mask,
    ) -> dict[str, torch.Tensor]:
        """Render one detector frame per environment, stacked along the leading axis.

        Every environment is posed in one batched dispatch and mapped to display values as a
        batch, on the renderer's torch device; only the guidance overlays are rasterized on the host.
        Every catheter embodiment pins ``env_spacing`` to zero, which puts each environment's
        catheter and C-arm in the patient's own world frame; no origin shift is applied here.

        Args:
            catheter: This frame's instrument state.
            carm: This frame's gantry pose, or ``None`` to hold the initial projection.
            vessel: Deformed centerline and per-node contrast attenuation, when the renderer was
                built with ``vessel_contrast``. Omitting it renders the vessel undeformed at the
                scan's own contrast, which reproduces the uncarved image and is the check the
                carve has to pass.
            env_mask: The environments whose display and cine state this frame advances, or
                ``None`` for all. A host (numpy) mask costs nothing; a device mask is read back
                once here, before any render is queued, rather than after (NVBug 7202940).
        """
        num_envs = catheter.num_envs
        if carm is not None and carm.num_envs != num_envs:
            raise ValueError(f"C-arm state has {carm.num_envs} environments; catheter has {num_envs}")
        env_mask = host_env_mask(env_mask, num_envs)
        projections = self._projections_for(carm, num_envs)
        # Carved anatomy with no contrast and no instrument: exactly the mask frame a DSA run
        # acquires before injecting, held here rather than recorded because it is deterministic.
        with nvtx_range("fluoroscopy.drr"):
            mask_transmission = self._march(projections)
        # The overlay strokes depend only on the projections, so they are rasterized on the host
        # and uploaded once the march is queued (a CUDA timeline shows this overlapping the DRR
        # march). They are composited at the end.
        with nvtx_range("fluoroscopy.overlays"):
            annotate = self._catheter_attenuation is None
            overlay_layers = self._overlay_layers(
                catheter, projections, annotate=annotate, shape=tuple(mask_transmission.shape), device=self._device
            )
        transmission = mask_transmission
        with nvtx_range("fluoroscopy.vessel"):
            vessel_transmission = self._vessel_transmission(vessel, projections, num_envs=num_envs)
        if vessel_transmission is not None:
            transmission = transmission * vessel_transmission
        with nvtx_range("fluoroscopy.catheter"):
            catheter_transmission = self._catheter_transmission(catheter, projections)
        if catheter_transmission is not None:
            transmission = transmission * catheter_transmission
        boosted_transmission = transmission
        vessel_alpha = None
        with nvtx_range("fluoroscopy.dsa"):
            if self._vessel is not None and self._dsa:
                dsa_image, vessel_alpha = self._subtracted(transmission, mask_transmission, vessel_transmission)
            elif self._dsa_renderer is not None:
                boosted_transmission = self._march(projections, dsa=True)
                if catheter_transmission is not None:
                    boosted_transmission = boosted_transmission * catheter_transmission
                vessel_signal = (transmission - boosted_transmission).clamp(min=0.0)
                scale = percentile(vessel_signal, 99.5)[:, None, None]
                # A frame with no vessel in view gets no tint rather than amplified noise.
                vessel_alpha = torch.where(
                    scale > 1e-8,
                    (vessel_signal / scale.clamp(min=1e-8)).clamp(0.0, 0.82),
                    torch.zeros_like(vessel_signal),
                )

        with nvtx_range("fluoroscopy.display"):
            drr_image, mapped_dsa_image, dsa_gamma = self._map_display(transmission, boosted_transmission, env_mask)
        if self._vessel is None or not self._dsa:
            dsa_image = mapped_dsa_image
        # No DSA march and no subtraction: the contrast run is the plain image, so its own cine
        # stream would only re-filter and re-noise a copy that no policy or recorder reads.
        dsa_is_plain = boosted_transmission is transmission and dsa_image is mapped_dsa_image
        grayscale = torch.round(255.0 * drr_image).clamp(0.0, 255.0)
        dsa_grayscale = None if dsa_is_plain else torch.round(255.0 * dsa_image).clamp(0.0, 255.0)
        if self._cinematic is not None:
            with nvtx_range("fluoroscopy.cine"):
                grayscale = self._cinematic(grayscale, key="drr", env_mask=env_mask)
                if dsa_is_plain:
                    # Advance its noise as if drawn, so every later plain frame is unchanged.
                    self._cinematic.skip_draw(tuple(grayscale.shape[1:]), dtype=grayscale.dtype, env_mask=env_mask)
                else:
                    dsa_grayscale = self._cinematic(dsa_grayscale, key="dsa", env_mask=env_mask)
        if dsa_grayscale is None:
            dsa_grayscale = grayscale
        dsa_grayscale = torch.round(255.0 * (dsa_grayscale / 255.0).pow(dsa_gamma))
        rgb = grayscale.to(torch.uint8)[..., None].expand(-1, -1, -1, 3).contiguous()
        dsa_rgb = dsa_grayscale.to(torch.uint8)[..., None].expand(-1, -1, -1, 3).contiguous()
        # The outputs are copied into the sensor's buffers, so the guidance frames need no copies.
        guidance = vessel_overlay(rgb, vessel_alpha) if vessel_alpha is not None else rgb
        dsa_guidance = dsa_rgb
        # No frame is read back for the overlays: the layers drawn above are composited here.
        with nvtx_range("fluoroscopy.composite"):
            rgb, guidance, dsa_rgb, dsa_guidance = self._composite_overlays(
                overlay_layers, annotate=annotate, frames=(rgb, guidance, dsa_rgb, dsa_guidance)
            )
        return {
            "rgb": rgb,
            "guidance": guidance,
            "dsa": dsa_rgb,
            "dsa_guidance": dsa_guidance,
            "attenuation": (1.0 - transmission)[..., None],
        }

    def _render_volume(self, renderer, projections: list[ProjectionGeometry]) -> torch.Tensor:
        """Transmission ``(N, H, W)`` for every pose, in one dispatch when the renderer batches.

        A renderer's volume is fixed when it is built, so its march depends only on the poses: a
        frame whose poses all equal that renderer's last ones returns the last march, and a static
        C-arm marches each volume once. The returned tensor is shared with later frames, so callers
        must not write into it.
        """
        rotations = np.asarray([projection.rotation_zxy_rad for projection in projections], dtype=np.float32)
        translations = np.asarray([projection.translation_xyz_mm for projection in projections], dtype=np.float32)
        last = self._marches.get(id(renderer))
        if last is not None and np.array_equal(last[0], rotations) and np.array_equal(last[1], translations):
            return last[2]
        render_batch = getattr(renderer, "render_batch", None)
        with self._slang_context():
            if render_batch is not None:
                images = render_batch(rotations, translations, as_torch=True)
            else:
                images = torch.from_numpy(
                    np.stack(
                        [
                            renderer.render(projection.rotation_zxy_rad, projection.translation_xyz_mm)
                            for projection in projections
                        ]
                    )
                )
        images = images.to(device=self._device, dtype=torch.float32)
        self._marches[id(renderer)] = (rotations, translations, images)
        return images

    def _draw_catheter_overlays(
        self,
        catheter: CatheterState,
        projections: list[ProjectionGeometry],
        *,
        annotate: bool,
        frames: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draw the guidance overlays, and the catheter itself when it is not in the beam.

        The strokes are vector drawings with no batched GPU equivalent, so they are rasterized on
        the host, but into uint8 palette-index layers rather than onto the frames: one small
        upload, composited on the frames' own device. Every stroke is an opaque fill, so this is
        pixel for pixel what drawing on host copies of the frames gave, without reading any frame
        back (NVBug 7202940). ``rgb`` and ``dsa`` change only when the catheter is an annotation.
        :meth:`_render` calls the two halves apart, so the rasterization overlaps the patient march.
        """
        rgb = frames[0]
        layers = self._overlay_layers(
            catheter, projections, annotate=annotate, shape=tuple(rgb.shape[:3]), device=rgb.device
        )
        return self._composite_overlays(layers, annotate=annotate, frames=frames)

    def _overlay_layers(
        self,
        catheter: CatheterState,
        projections: list[ProjectionGeometry],
        *,
        annotate: bool,
        shape: tuple[int, int, int],
        device: torch.device,
    ) -> torch.Tensor | None:
        """The ``(L, N, H, W)`` palette-index layers on ``device``, or ``None`` when nothing is drawn.

        Layer 0 carries the guidance, drawn over the annotation as it is on the guidance frames;
        layer 1, only when annotating, the annotation alone for rgb and dsa. Without guidance,
        layer 0 is the annotation alone. The upload goes through pinned memory on CUDA, so it
        is queued rather than waited for.
        """
        if not annotate and not self._guidance:
            return None
        drawn = [index for index in range(catheter.num_envs) if int(catheter.valid_nodes[index]) >= 2]
        if not drawn:
            return None
        host = torch.zeros((2 if annotate else 1, *shape), dtype=torch.uint8, pin_memory=device.type == "cuda")
        layers = host.numpy()
        for env_index in drawn:
            valid = int(catheter.valid_nodes[env_index])
            pixels, visible = self._owner(env_index)._project_catheter(
                catheter.positions_world_m[env_index, :valid], projections[env_index]
            )
            if annotate:
                draw_catheter_annotation_layer(layers[1, env_index], pixels, visible)
                layers[0, env_index] = layers[1, env_index]
            if self._guidance:
                draw_catheter_guidance_layer(layers[0, env_index], pixels, visible)
        return host.to(device, non_blocking=True)

    @staticmethod
    def _composite_overlays(
        layers: torch.Tensor | None,
        *,
        annotate: bool,
        frames: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Paint :meth:`_overlay_layers`' layers onto ``(rgb, guidance, dsa, dsa_guidance)``."""
        if layers is None:
            return frames
        rgb, guidance, dsa_rgb, dsa_guidance = frames
        return (
            _composite_overlay(rgb, layers[1]) if annotate else rgb,
            _composite_overlay(guidance, layers[0]),
            _composite_overlay(dsa_rgb, layers[1]) if annotate else dsa_rgb,
            _composite_overlay(dsa_guidance, layers[0]),
        )

    def _projections_for(self, carm: CArmState | None, num_envs: int) -> list[ProjectionGeometry]:
        """Every environment's projection, solving only those whose patient or C-arm pose changed.

        A projection depends only on the patient, the C-arm pose and the detector, so an
        environment whose three match the last frame's exactly keeps its last projection: a static
        C-arm solves each environment once instead of on every frame.
        """
        if carm is None:
            return [self._projection_for(None, env_index) for env_index in range(num_envs)]
        poses = np.concatenate((carm.source_world_m, carm.detector_center_world_m, carm.detector_x_axis_world), axis=1)
        owners = [self._owner(env_index) for env_index in range(num_envs)]
        detector = tuple(carm.detector_size_m)
        last = self._projections
        if last is None or last[0] != detector or last[1].shape != poses.shape:
            stale = range(num_envs)
            projections: list[ProjectionGeometry] = [None] * num_envs
        else:
            moved = np.any(poses != last[1], axis=1)
            stale = [env for env in range(num_envs) if moved[env] or owners[env] is not last[2][env]]
            projections = list(last[3])
        by_owner: dict[int, tuple[SlangFluoroscopyRenderer, list[int]]] = {}
        for env_index in stale:
            owner = owners[env_index]
            by_owner.setdefault(id(owner), (owner, []))[1].append(env_index)
        for owner, envs in by_owner.values():
            for env_index, projection in zip(envs, self._projections_of(owner, carm, envs)):
                projections[env_index] = projection
        self._projections = (detector, poses, owners, projections)
        return projections

    def _rays_for(self, projections: list[ProjectionGeometry]) -> list[DetectorRays]:
        """Each projection's detector rays, rebuilt only for projections that changed since the last call."""
        cache = self._rays_cache
        rays = []
        fresh: dict[int, tuple[ProjectionGeometry, DetectorRays]] = {}
        for projection in projections:
            hit = cache.get(id(projection))
            if hit is None or hit[0] is not projection:
                hit = (projection, projection.rays(width=self.width, height=self.height))
            fresh[id(projection)] = hit
            rays.append(hit[1])
        self._rays_cache = fresh
        return rays

    def _projections_of(self, owner: SlangFluoroscopyRenderer, carm: CArmState, env_indices: list[int]) -> list[ProjectionGeometry]:
        """Projections of several environments that share ``owner``'s patient."""
        solved = solve_projection_geometries(owner._patient, carm, env_indices, width=self.width, height=self.height)
        reference = owner._projection.source_to_detector_mm
        for current in solved:
            if not _isclose(current.source_to_detector_mm, reference, rtol=1e-5, atol=0.1):
                raise ValueError("changing source-detector distance requires rebuilding the fluoroscopy sensor")
        return solved

    def _projection_for(self, carm: CArmState | None, env_index: int) -> ProjectionGeometry:
        owner = self._owner(env_index)
        if carm is None:
            return owner._projection
        current = solve_projection_geometry(
            owner._patient, carm, width=self.width, height=self.height, env_index=env_index
        )
        if not np.isclose(current.source_to_detector_mm, owner._projection.source_to_detector_mm, atol=0.1):
            raise ValueError("changing source-detector distance requires rebuilding the fluoroscopy sensor")
        return current

    def _calibrate_display(self, transmission: np.ndarray) -> None:
        """Fit the log window once, from the first frame, and then hold it fixed.

        ``calibrate_display`` rejects a frame that spans no attenuation range, which is the
        right answer for a one-off render but not part way through an episode: a sweep that
        briefly clears the patient would end the run. Keep the preset window in that case and
        retry on the next frame.
        """
        try:
            self._display = calibrate_display(transmission, self._display)
        except ValueError:
            logger.warning("fluoroscopy frame spans no attenuation range; keeping the preset display window")
            return
        self._display_calibrated = True
        self._base_log_window = self._display.log_window
        self._apply_display_window()
        logger.info(
            "fitted %s display window to line integral %s from the first frame",
            self._display.polarity,
            tuple(round(float(value), 4) for value in self._display.log_window),
        )

    def _vessel_transmission(
        self,
        vessel: VesselState | None,
        projections: list[ProjectionGeometry],
        *,
        num_envs: int,
    ) -> torch.Tensor | None:
        """Transmission ``(N, H, W)`` through the contrast in the lumen alone, or ``None``.

        Separate from the anatomy for the same reason the catheter is: Beer-Lambert makes
        attenuators multiply, so the moving part can be solved analytically every frame while the
        static volume is rendered once. Falling back to the rest state when the caller passes no
        vessel is what makes the carve invisible at equilibrium rather than a hole in the image.

        Raises:
            ValueError: If the supplied state does not cover every environment.
        """
        if self._vessel is None:
            return None
        state = vessel if vessel is not None else self._vessel.rest_state
        if state.points_mm.shape[0] == 1 and num_envs > 1:
            state = _broadcast_vessel(state, num_envs)
        if state.points_mm.shape[0] != num_envs:
            raise ValueError(f"vessel state covers {state.points_mm.shape[0]} environments; catheter has {num_envs}")
        # One pose per environment, and the kernel is launched per environment, so the geometry
        # has to be solved against each projection in turn.
        line_integral = torch.zeros((num_envs, self.height, self.width), device=self._device)
        rays = self._rays_for(projections)
        for env_index in range(num_envs):
            line_integral[env_index] = self._vessel.line_integral(
                _select_env(state, env_index),
                rays[env_index],
                as_torch=True,
            )[0].to(self._device)
        return torch.exp(-line_integral)

    def _subtracted(
        self,
        transmission: torch.Tensor,
        mask_transmission: torch.Tensor,
        vessel_transmission: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """A true DSA frame: the live image divided by the contrast-free mask.

        Everything static cancels identically -- including the carve's own residual, which on
        ``s0011`` is several times the wall-motion signal. That cancellation is the property the
        boosted-volume path never had, because a brightened vessel is not the same image minus a
        vessel.
        """
        dsa_image = display_frames(subtract(transmission, mask_transmission), self._dsa_display or self._display)
        if vessel_transmission is None:
            return dsa_image, None
        vessel_signal = (1.0 - vessel_transmission).clamp(min=0.0)
        scale = percentile(vessel_signal, 99.5)[:, None, None]
        # A frame with no contrast in view gets no tint rather than amplified noise.
        vessel_alpha = torch.where(
            scale > 1e-8, (vessel_signal / scale.clamp(min=1e-8)).clamp(0.0, 0.82), torch.zeros_like(vessel_signal)
        )
        return dsa_image, vessel_alpha

    def vessel_state(self, motion: VesselMotion) -> VesselState:
        """Apply a frame of solver motion to the rest vessel this renderer already holds.

        Displacement arrives in world metres and is rotated and scaled into volume millimetres
        here rather than by the caller, because this is the only object that knows which frame
        the composited geometry is posed in. Adding it to the rest state also means the rendered
        centerline keeps the smoothing applied when it was built, which a provider handing over
        absolute solver positions would undo.

        Raises:
            RuntimeError: If the renderer was built without ``vessel_contrast``, so there is no
                rest vessel to move.
        """
        if self._vessel is None:
            raise RuntimeError("this renderer was built without vessel_contrast; there is no vessel to move")
        if isinstance(motion.displacement_world_m, torch.Tensor):
            # On the solver's device, a displacement is mapped by the transform's linear part and
            # stays there: the renderer composites it without a host round trip (NVBug 7187506).
            displacement = motion.displacement_world_m
            linear = self._world_to_volume_linear(displacement.device)
            shift_mm = displacement.reshape(-1, 3).to(linear.dtype) @ linear
            return self._vessel.state(shift_mm.reshape(displacement.shape), motion.concentration_mg_per_ml)
        displacement = np.asarray(motion.displacement_world_m, dtype=np.float64)
        origin = self._patient.world_to_volume_mm(np.zeros((1, 3)))
        shift_mm = self._patient.world_to_volume_mm(displacement.reshape(-1, 3)) - origin
        return self._vessel.state(shift_mm.reshape(displacement.shape), motion.concentration_mg_per_ml)

    def _world_to_volume_linear(self, device: torch.device) -> torch.Tensor:
        """World metres to volume millimetres for a displacement, as ``rows @ linear``, cached per device.

        The transform is affine, so a displacement takes only its linear part: each row is where
        a unit world axis lands, less where the origin does.
        """
        cache = self._world_to_volume_linear_cache
        linear = cache.get(str(device))
        if linear is None:
            origin = self._patient.world_to_volume_mm(np.zeros((1, 3)))
            rows = self._patient.world_to_volume_mm(np.eye(3)) - origin
            linear = torch.as_tensor(rows, dtype=torch.float32, device=device)
            cache[str(device)] = linear
        return linear

    def _catheter_transmission(
        self, catheter: CatheterState, projections: list[ProjectionGeometry]
    ) -> torch.Tensor | None:
        """Transmission ``(N, H, W)`` through the catheter alone, or ``None`` when none attenuates.

        Returned as its own factor because the plain and contrast-boosted volumes both sit behind
        the same instrument, so one solve serves both projections. An environment whose catheter
        has fewer than two nodes transmits fully.
        """
        if self._catheter_attenuation is None:
            return None
        valid_nodes = [int(valid) for valid in catheter.valid_nodes]
        if max(valid_nodes, default=0) < 2:
            return None
        positions_world_m = np.asarray(catheter.positions_world_m)
        line_integral = self._catheter_attenuation.line_integral_batch(
            self._volume_points(positions_world_m),
            valid_nodes,
            1000.0 * float(catheter.radius_m),
            self._rays_for(projections),
            as_torch=True,
        ).to(self._device)
        return torch.exp(-line_integral)

    def adjust_dsa_gamma(self, delta: float) -> float:
        """Adjust live angiogram brightness and return the bounded gamma."""

        def update():
            self._dsa_gamma = float(np.clip(self._dsa_gamma + float(delta), 0.3, 3.0))

        self._update_display_states(update)
        return self._dsa_gamma

    def set_dsa_gamma(self, gamma: float) -> float:
        """Set live angiogram gamma and return the bounded value."""
        bounded = float(np.clip(gamma, 0.3, 3.0))
        self._update_display_states(lambda: setattr(self, "_dsa_gamma", bounded))
        return self._dsa_gamma

    @property
    def display_polarity(self) -> str:
        """Polarity the next frame will be mapped with."""
        return self._display.polarity

    def set_display_appearance(self, appearance: str) -> str:
        """Switch between the fluoroscopy and radiograph looks and return the polarity.

        Both come from the same render, so this only re-maps intensity and never re-renders.
        The named preset supplies the polarity alone: taking its window instead would discard
        the one calibrated from the first frame and flatten the image mid-run.
        """
        polarity = DisplaySettings.preset(appearance).polarity
        changed = polarity != self._display.polarity
        self._update_display_states(lambda: setattr(self, "_display", replace(self._display, polarity=polarity)))
        if changed:
            logger.info("switched fluoroscopy display to %s polarity", polarity)
        return self._display.polarity

    @property
    def display_window(self) -> tuple[float, float]:
        """Line-integral interval the next frame will be mapped across."""
        return self._display.log_window

    def set_display_control(self, control: str, value: float) -> float:
        """Widen, narrow or shift the display window and return the bounded setting.

        Like polarity, this only re-maps intensity, so contrast can be tuned while the
        catheter is moving.
        """
        try:
            minimum, maximum = _DISPLAY_CONTROL_BOUNDS[control]
        except KeyError:
            raise ValueError(f"unknown display control {control!r}") from None
        bounded = float(np.clip(value, minimum, maximum))

        def update():
            if control == "window_level":
                self._window_level = bounded
            else:
                self._window_width = bounded
            self._apply_display_window()

        self._update_display_states(update)
        return bounded

    def recalibrate_display(self) -> None:
        """Re-fit the window to the next frame and drop manual adjustments.

        The fit holds for the body region that was in the beam at the time, so a large
        oblique or a move along the table can leave it a poor match with no way back.
        """

        def update():
            self._display_calibrated = False
            self._base_log_window = None
            self._window_level = 0.0
            self._window_width = 1.0

        self._update_display_states(update)

    def _apply_display_window(self) -> None:
        base_low, base_high = self._base_log_window or self._display.log_window
        base_width = base_high - base_low
        center = 0.5 * (base_low + base_high) + self._window_level * base_width
        width = max(base_width * self._window_width, 1e-6)
        # The window is a line integral, so it cannot start below zero; hold the width and
        # slide the window instead of letting a clamp silently narrow it.
        low = max(center - 0.5 * width, 0.0)
        self._display = replace(self._display, log_window=(low, low + width))

    def _project_catheter(
        self,
        points_world_m: np.ndarray,
        projection: ProjectionGeometry,
    ) -> tuple[np.ndarray, np.ndarray]:
        points = self._patient.world_to_volume_mm(points_world_m)
        local = (points - projection.isocenter_volume_mm) @ projection.local_to_volume
        denominator = local[:, 2] + projection.source_to_isocenter_mm
        visible = denominator > 1e-6
        scale = np.zeros_like(denominator)
        scale[visible] = projection.source_to_detector_mm / denominator[visible]
        u = scale * local[:, 0] / projection.pixel_spacing_mm + 0.5 * self.width
        v = scale * local[:, 1] / projection.pixel_spacing_mm + 0.5 * self.height
        return np.stack((u, v), axis=-1), visible
