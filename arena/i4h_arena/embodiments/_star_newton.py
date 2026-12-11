# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""STAR settings for the Newton (MuJoCo Warp) physics preset (NVBugs 7192060, 7227148).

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

The endo360 tool joint needs armature too (NVBug 7227148). Both endo360
links weigh 1e-5 kg in star.usd, so the joint's inertia is about
1.5e-9 kg m^2. A reach starts the tool 0.035 rad from its target, and its
k = 2000 drive puts 70 N m into it: about 5e10 rad/s^2. MuJoCo-Warp 4.1.0
flags any ``|qacc| > 1e10`` as ``OverflowType.BADQACC`` (4.0.1 had no such
check), and Arena's Newton buffer monitor then stops the run
("flags: 0x1000"), so every Newton STAR reach crashed on its first step.
0.2 kg m^2 keeps the drive's acceleration under 200 N m / 0.2 kg m^2 =
1e3 rad/s^2, and passes the same explicit-stiffness rule as the arm on
armature alone: ``sqrt(2000 / 0.2) / 60 = 1.67 < 2`` (it needs
I >= 0.139 kg m^2). The tool tracks as before: it moves at its 0.2 rad/s
velocity limit and stays within 0.008 rad of its target (7.97e-3 rad
measured; 0.001 to 0.03 kg m^2 gave 8.1e-3 rad).

Light on purpose: nothing here imports IsaacLab at module scope, so the
values can be checked without Kit.
"""

from __future__ import annotations

from typing import Any

from i4h_arena.embodiments._psm_newton import compensate_gravity_if_disabled

#: Joint armature added to the seven arm joints [kg m^2]: enough to keep the
#: wrist's explicit stiffness step stable at k = 400, dt = 1/60 s.
STAR_ARM_ARMATURE = 0.03

#: Joint armature added to the endo360 tool joint [kg m^2]: keeps its k = 2000
#: drive below MuJoCo-Warp's 1e10 rad/s^2 BADQACC bound and its explicit
#: stiffness step stable at dt = 1/60 s.
STAR_TOOL_ARMATURE = 0.2


def configure_star_articulation(robot_cfg: Any) -> None:
    """Apply the Newton settings above to one STAR ``ArticulationCfg``, in place."""
    compensate_gravity_if_disabled(robot_cfg)
    robot_cfg.actuators["star"].armature = STAR_ARM_ARMATURE
    robot_cfg.actuators["endo360"].armature = STAR_TOOL_ARMATURE
