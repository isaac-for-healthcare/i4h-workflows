# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Presentation-only catheter guidance overlays for fluoroscopy frames."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

#: Colours of the overlay layers, by the index :func:`draw_catheter_guidance_layer` and
#: :func:`draw_catheter_annotation_layer` write. Index 0 leaves the frame's own pixel.
OVERLAY_PALETTE = np.array(
    [
        (0, 0, 0),
        (96, 255, 64),  # path, nodes and tip
        (16, 32, 16),  # tip outline
        (245, 255, 245),  # tip centre
        (12, 12, 12),  # catheter drawn as an annotation, when it is not in the beam
    ],
    dtype=np.uint8,
)
_GREEN, _TIP_OUTLINE, _TIP_CENTER, _ANNOTATION = 1, 2, 3, 4


def _valid_points(pixels: np.ndarray, visible: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(pixels, dtype=np.float64)
    if points.ndim != 2 or points.shape[-1] != 2:
        raise ValueError("pixels must have shape (N, 2)")
    if visible is None:
        valid = np.ones(points.shape[0], dtype=bool)
    else:
        valid = np.asarray(visible, dtype=bool)
        if valid.shape != (points.shape[0],):
            raise ValueError("visible must contain one value per pixel point")
    valid &= np.isfinite(points).all(axis=1)
    return points, valid


def _draw_guidance(draw: ImageDraw.ImageDraw, height: int, width: int, points, valid, ink) -> None:
    """Scale the 1024-pixel detector's strokes; ``ink`` is (path, tip outline, tip centre)."""
    green, outline, center = ink
    extent = float(max(height, width))
    scale = extent / 1024.0
    line_width = max(1, round(6 * scale))
    node_radius = 8 * scale
    tip_radius = 12 * scale
    outline_radius = 14 * scale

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
                (x - outline_radius, y - outline_radius, x + outline_radius, y + outline_radius),
                fill=outline,
            )
            draw.ellipse((x - tip_radius, y - tip_radius, x + tip_radius, y + tip_radius), fill=green)
            center_radius = 4 * scale
            draw.ellipse(
                (x - center_radius, y - center_radius, x + center_radius, y + center_radius),
                fill=center,
            )


def draw_catheter_guidance(image: np.ndarray, pixels: np.ndarray, visible: np.ndarray | None = None) -> np.ndarray:
    """Return an RGB frame with a green catheter path and emphasized distal tip.

    The source image is not modified. This is deliberately separate from the
    raw fluoroscopy output so recordings can retain the unannotated sensor
    image while the operator uses a more legible presentation.
    """
    frame = np.asarray(image)
    if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
        raise ValueError("image must be an HxWx3 uint8 RGB array")
    points, valid = _valid_points(pixels, visible)
    canvas = Image.fromarray(frame.copy())
    height, width = frame.shape[:2]
    ink = tuple(tuple(int(value) for value in OVERLAY_PALETTE[index]) for index in (_GREEN, _TIP_OUTLINE, _TIP_CENTER))
    _draw_guidance(ImageDraw.Draw(canvas), height, width, points, valid, ink)
    return np.asarray(canvas)


def draw_catheter_guidance_layer(layer: np.ndarray, pixels: np.ndarray, visible: np.ndarray | None = None) -> None:
    """Draw :func:`draw_catheter_guidance`'s strokes into an ``(H, W)`` uint8 index layer, in place.

    Every stroke is an opaque, unantialiased fill, so the pixels it covers do not depend on the
    frame under it: a frame with ``OVERLAY_PALETTE[layer]`` put wherever ``layer > 0`` is the
    frame :func:`draw_catheter_guidance` returns, and the frame itself never has to leave its device.
    """
    if layer.ndim != 2 or layer.dtype != np.uint8:
        raise ValueError("layer must be an HxW uint8 array")
    points, valid = _valid_points(pixels, visible)
    canvas = Image.fromarray(layer)
    _draw_guidance(ImageDraw.Draw(canvas), *layer.shape, points, valid, (_GREEN, _TIP_OUTLINE, _TIP_CENTER))
    layer[...] = np.asarray(canvas)


def draw_catheter_annotation_layer(layer: np.ndarray, pixels: np.ndarray, visible: np.ndarray) -> None:
    """Draw a dark polyline scaled from 3 px at a 1024-pixel detector edge, in place.

    This is the catheter's only image when it is not composited into the beam.
    Integer strokes have a one-pixel minimum; native low-resolution drawing is
    not identical to resampling the reference detector.
    """
    if layer.ndim != 2 or layer.dtype != np.uint8:
        raise ValueError("layer must be an HxW uint8 array")
    valid_pixels = [tuple(point) for point, keep in zip(pixels, visible, strict=True) if keep]
    if len(valid_pixels) < 2:
        return
    canvas = Image.fromarray(layer)
    line_width = max(1, round(3 * max(layer.shape) / 1024.0))
    ImageDraw.Draw(canvas).line(valid_pixels, fill=_ANNOTATION, width=line_width, joint="curve")
    layer[...] = np.asarray(canvas)
