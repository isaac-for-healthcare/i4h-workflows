# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Frozen pre-optimization implementations for identical-input regression checks."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import torch
from PIL import Image, ImageDraw

from i4h_arena.medical.catheter import CatheterState
from i4h_arena.medical.slang_fluoroscopy import ProjectionGeometry
from i4h_common.types import CameraFrame


def frame_rgba(frame: CameraFrame) -> np.ndarray:
    """Decode an RGB8 scene frame into the contiguous RGBA layout Kit expects."""
    if frame.encoding != "rgb8":
        raise ValueError(f"sensor image window requires rgb8, got {frame.encoding!r}")
    expected = frame.height * frame.width * 3
    rgb = np.frombuffer(frame.data, dtype=np.uint8)
    if rgb.size != expected:
        raise ValueError(f"sensor frame contains {rgb.size} bytes; expected {expected}")
    rgb = rgb.reshape(frame.height, frame.width, 3)
    rgba = np.empty((frame.height, frame.width, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = 255
    return rgba


def _draw_catheter(self, image: np.ndarray, pixels: np.ndarray) -> None:
    for start, end in pairwise(pixels):
        samples = max(2, int(np.ceil(np.linalg.norm(end - start))) + 1)
        segment = np.linspace(start, end, samples)
        xs = np.clip(np.rint(segment[:, 0]).astype(np.int32), 0, self.width - 1)
        ys = np.clip(np.rint(segment[:, 1]).astype(np.int32), 0, self.height - 1)
        for offset_x, offset_y in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            image[np.clip(ys + offset_y, 0, self.height - 1), np.clip(xs + offset_x, 0, self.width - 1)] = 12


def draw_catheter_guidance(image: np.ndarray, pixels: np.ndarray, visible: np.ndarray | None = None) -> np.ndarray:
    """Return an RGB frame with a green catheter path and emphasized distal tip.

    The source image is not modified. This is deliberately separate from the
    raw fluoroscopy output so recordings can retain the unannotated sensor
    image while the operator uses a more legible presentation.
    """
    frame = np.asarray(image)
    points = np.asarray(pixels, dtype=np.float64)
    if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
        raise ValueError("image must be an HxWx3 uint8 RGB array")
    if points.ndim != 2 or points.shape[-1] != 2:
        raise ValueError("pixels must have shape (N, 2)")
    if visible is None:
        valid = np.ones(points.shape[0], dtype=bool)
    else:
        valid = np.asarray(visible, dtype=bool)
        if valid.shape != (points.shape[0],):
            raise ValueError("visible must contain one value per pixel point")
    valid &= np.isfinite(points).all(axis=1)

    canvas = Image.fromarray(frame.copy())
    draw = ImageDraw.Draw(canvas)
    height, width = frame.shape[:2]
    extent = float(max(height, width))
    line_width = max(3, round(extent / 160.0))
    node_radius = max(3, round(extent / 128.0))
    tip_radius = max(6, round(extent / 85.0))
    green = (96, 255, 64)

    for index in range(1, points.shape[0]):
        if not valid[index - 1] or not valid[index]:
            continue
        start, end = points[index - 1], points[index]
        # Reject numerically exploded projections instead of painting a line
        # across the complete detector when a node passes behind the source.
        if np.linalg.norm(end - start) > 4.0 * extent:
            continue
        draw.line((tuple(start), tuple(end)), fill=green, width=line_width)

    for point, keep in zip(points, valid, strict=True):
        if keep and 0.0 <= point[0] < width and 0.0 <= point[1] < height:
            x, y = float(point[0]), float(point[1])
            draw.ellipse((x - node_radius, y - node_radius, x + node_radius, y + node_radius), fill=green)

    tip_indices = np.flatnonzero(valid)
    if tip_indices.size:
        tip = points[int(tip_indices[-1])]
        if 0.0 <= tip[0] < width and 0.0 <= tip[1] < height:
            x, y = float(tip[0]), float(tip[1])
            draw.ellipse(
                (x - tip_radius - 2, y - tip_radius - 2, x + tip_radius + 2, y + tip_radius + 2),
                fill=(16, 32, 16),
            )
            draw.ellipse((x - tip_radius, y - tip_radius, x + tip_radius, y + tip_radius), fill=green)
            center_radius = max(1, tip_radius // 3)
            draw.ellipse(
                (x - center_radius, y - center_radius, x + center_radius, y + center_radius),
                fill=(245, 255, 245),
            )

    return np.asarray(canvas)


def _slang_draw_catheter(image: np.ndarray, pixels: np.ndarray, visible: np.ndarray) -> None:
    valid_pixels = [tuple(point) for point, keep in zip(pixels, visible, strict=True) if keep]
    if len(valid_pixels) < 2:
        return
    canvas = Image.fromarray(image)
    ImageDraw.Draw(canvas).line(valid_pixels, fill=(12, 12, 12), width=3, joint="curve")
    image[...] = np.asarray(canvas)


def _draw_catheter_overlays(
    self,
    catheter: CatheterState,
    projections: list[ProjectionGeometry],
    *,
    annotate: bool,
    frames: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw the guidance overlays, and the catheter itself when it is not in the beam, on the host.

    These are vector drawings with no batched GPU equivalent, so the frames that carry them make
    one round trip together. ``rgb`` only makes it when the catheter is an annotation.
    """
    drawn = [index for index in range(catheter.num_envs) if int(catheter.valid_nodes[index]) >= 2]
    if not drawn:
        return frames
    rgb, guidance, dsa_rgb, dsa_guidance = frames
    host_rgb = rgb.cpu().numpy() if annotate else None
    host_guidance = guidance.cpu().numpy()
    host_dsa = dsa_rgb.cpu().numpy()
    host_dsa_guidance = dsa_guidance.cpu().numpy()
    for env_index in drawn:
        valid = int(catheter.valid_nodes[env_index])
        pixels, visible = self._project_catheter(catheter.positions_world_m[env_index, :valid], projections[env_index])
        if annotate:
            # Without beam compositing the catheter exists only as an annotation.
            _slang_draw_catheter(host_rgb[env_index], pixels, visible)
            _slang_draw_catheter(host_guidance[env_index], pixels, visible)
            _slang_draw_catheter(host_dsa[env_index], pixels, visible)
        host_guidance[env_index] = draw_catheter_guidance(host_guidance[env_index], pixels, visible)
        host_dsa_guidance[env_index] = draw_catheter_guidance(host_dsa[env_index], pixels, visible)

    device = rgb.device
    return (
        torch.from_numpy(host_rgb).to(device) if annotate else rgb,
        torch.from_numpy(host_guidance).to(device),
        torch.from_numpy(host_dsa).to(device) if annotate else dsa_rgb,
        torch.from_numpy(host_dsa_guidance).to(device),
    )
