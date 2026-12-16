# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deformable vessel construction from a patient twin manifest.

The twin stores its centerline graph in patient millimetres, while the solver
expects lumen geometry in Isaac world metres. Doing that conversion in one place
keeps the renderer, the collision solver, and the USD anatomy from each picking
their own units, which is the failure the manifest's explicit transforms exist
to prevent.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

_LOGGER = logging.getLogger(__name__)

# Radii are lengths rather than points, so they scale by the transform's linear
# part instead of going through the full affine.
_MM_TO_M = 0.001

# Wall settings matched to the reference endoluminal scene, omniendo's
# xcath/scenes/s0065.yaml, which drives this same centerline Cosserat vessel
# against this same two-way containment. These four are dimensionless, so they
# carry over despite that scene running at 20x length scale. Its per-iteration
# delta clamps work out to the 5 mm this module already uses.
#: Share of a contact correction the wall absorbs; the catheter takes the rest.
VESSEL_RESPONSE = 0.5
#: Anchor the distal end as well as the root. Held at the root alone, a wall
#: whose bend stiffness is 1.0 does not so much bend under contact as swing
#: about that one anchor, carrying the lumen away from the anatomy with it.
VESSEL_ENDPOINTS_LOCKED = True
#: Wall damping. Undamped, the energy a contact puts into the wall stays there.
VESSEL_LINEAR_DAMPING = 0.01
VESSEL_ANGULAR_DAMPING = 0.01


def vessel_dynamics_fields(
    *,
    endpoints_locked: bool = VESSEL_ENDPOINTS_LOCKED,
    linear_damping: float = VESSEL_LINEAR_DAMPING,
    angular_damping: float = VESSEL_ANGULAR_DAMPING,
) -> dict[str, Any]:
    """Return ``CenterlineDynamicsParams`` fields for the vessel wall.

    Kept apart from the runtime so the boundary conditions and damping can be
    checked without a Warp device, since they are what decide whether the wall
    stays on the anatomy and neither is observable from the rod's own state.

    Args:
        endpoints_locked: Anchor the distal end too, not just the root.
        linear_damping: Wall translational damping, in ``[0, 1]``.
        angular_damping: Wall rotational damping, in ``[0, 1]``.

    Raises:
        ValueError: If either damping falls outside ``[0, 1]``.
    """
    if not 0.0 <= float(linear_damping) <= 1.0:
        raise ValueError(f"linear_damping must be in [0, 1], got {linear_damping}")
    if not 0.0 <= float(angular_damping) <= 1.0:
        raise ValueError(f"angular_damping must be in [0, 1], got {angular_damping}")
    return {
        # The root keeps the vessel registered to the anatomy instead of
        # drifting away under contact, since nothing else constrains it.
        "root_locked": True,
        "endpoints_locked": bool(endpoints_locked),
        "linear_damping": float(linear_damping),
        "angular_damping": float(angular_damping),
    }


def length_scale_from_affine(world_from_patient_m: np.ndarray) -> float:
    """Return the uniform length scale of a patient-to-world transform.

    Args:
        world_from_patient_m: 4x4 affine placing patient metres in the world.

    Raises:
        ValueError: If the transform scales axes unequally. A radius is a single
            scalar per centerline node, so it has no way to express an
            anisotropic lumen, and silently picking one axis would deform the
            vessel differently from the anatomy it is meant to line up with.
    """
    linear = np.asarray(world_from_patient_m, dtype=np.float64)[:3, :3]
    axis_scales = np.linalg.norm(linear, axis=0)
    if not np.allclose(axis_scales, axis_scales[0], rtol=1.0e-5, atol=1.0e-8):
        raise ValueError(
            "world_from_patient_m scales axes unequally "
            f"({axis_scales.tolist()}), so a scalar lumen radius cannot be converted"
        )
    return float(axis_scales[0])
