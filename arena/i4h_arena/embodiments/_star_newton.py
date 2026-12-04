# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""STAR settings for the Newton (MuJoCo Warp) physics preset (NVBug 7192060).

The STAR's drives were tuned against PhysX, and two PhysX behaviours they
relied on do not carry over:

- ``disable_gravity`` is a ``physxRigidBody`` attribute that Newton ignores, so
  the arm hung under gravity. While the reach policy held its pose, the tool
  tip sank 7 cm and slid 10 cm in half a second and star_joint_4 sagged
  0.14 rad. MuJoCo's per-body gravity compensation, the PSM's fix in
  _psm_newton.py, holds it still (0.07 cm).
- PhysX integrates drive stiffness implicitly. MuJoCo integrates it
  explicitly, which is stable only while ``sqrt(k / I) * dt < 2``. The
  wrist link weighs 3.1 kg but has 0.0023-0.0037 kg m^2 of inertia, and at
  k = 400 and dt = 1/60 s that needs I >= 0.028 kg m^2. Without armature,
  and with gravity compensated, 13 of 20 reaches failed (seeds 42 and 0,
  10 episodes each); every failure traced had blown up into joint angles
  above 1e5 rad with all seven drives saturated. With 0.01 kg m^2, 1 of 10
  still stopped 5 cm short with star_joint_4 on its -120 deg limit after a
  start-up kick. With 0.03 kg m^2 all 20 reached their targets.

The endo360 tool joint keeps its PhysX drive: with these settings its joint
stays within 0.008 rad of its target.

Light on purpose: nothing here imports IsaacLab at module scope, so the
values can be checked without Kit.
"""

from __future__ import annotations

from typing import Any

from i4h_arena.embodiments._psm_newton import compensate_gravity_if_disabled

#: Joint armature added to the seven arm joints [kg m^2]: enough to keep the
#: wrist's explicit stiffness step stable at k = 400, dt = 1/60 s.
STAR_ARM_ARMATURE = 0.03


def configure_star_articulation(robot_cfg: Any) -> None:
    """Apply the Newton settings above to one STAR ``ArticulationCfg``, in place."""
    compensate_gravity_if_disabled(robot_cfg)
    robot_cfg.actuators["star"].armature = STAR_ARM_ARMATURE
