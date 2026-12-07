# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dVRK PSM settings for the Newton (MuJoCo Warp) physics preset.

The PSM's drives and its lift workflows were tuned against PhysX, and three
PhysX behaviours they relied on do not carry over (NVBug 6928490):

- ``disable_gravity`` is a ``physxRigidBody`` attribute. Newton reads gravity
  per scene, not per body, so under Newton the arm hung under gravity: the
  insertion joint sagged 7-8 mm off its target and every Cartesian target was
  missed by that much. MuJoCo's per-body gravity compensation restores the
  intended weightless arm.
- PhysX integrates drives implicitly, so a 20 g jaw driven at stiffness 500
  with a 0.1 N m limit is stable there. MuJoCo integrates stiffness explicitly:
  the jaws oscillated past their +-0.52 rad limits from the first step, and
  the saturated drive closed them straight through the object. Armature gives
  the light tool links the inertia an explicit step needs, and a soft,
  critically damped jaw drive closes onto the object without overshooting.
- PhysX registers contact slightly before surfaces meet, so the lift
  workflows close the jaws with the tool tip at the object's origin. Newton's
  contacts are exact, and there the jaws only bite 5 mm further onto the
  object; the same 5 mm deeper fails every PhysX grasp, so the offset is
  Newton's alone.

The suture needle also needs stiffer contacts under Newton (NVBug 7192053).
MuJoCo's contacts are soft, and how far a squeeze pushes into a body grows as
the body gets lighter. The needle weighs 0.13 g and its wire is 1.65 mm
thick: at MuJoCo's default 20 ms contact time constant the jaws met it at
about 30 N/m and pressed up to 1.2 mm into the wire, and the needle slipped
out as the tool rose. Its contacts get the stiffest time constant MuJoCo
allows, two solver steps. The jaws then stop on the wire at about +-0.1 rad,
so the needle closes to the scene's own 0.09, as under PhysX; closing fully,
as Newton did before, drives them through it.

compensate_gravity_if_disabled also serves the STAR arm (NVBug 7192060) and
the surgical manipulandum.

Light on purpose: nothing here imports IsaacLab at module scope, so the
values can be checked without Kit.
"""

from __future__ import annotations

from typing import Any

#: Joint armature added to the six arm joints [kg m^2, kg for insertion].
ARM_ARMATURE = 0.01
#: Joint armature added to each jaw [kg m^2].
JAW_ARMATURE = 0.002
#: Jaw drive: critically damped for ``JAW_ARMATURE`` (2 * sqrt(k * I) = 0.126),
#: so the jaws stop where they meet the object instead of swinging past it.
#: PhysX's 500 / 0.1 drive with a 0.1 N m limit was saturated for the whole
#: close and had no braking left at the end.
JAW_STIFFNESS = 2.0
JAW_DAMPING = 0.12
JAW_EFFORT_LIMIT = 0.5
#: How much further onto the object the jaws close under Newton [m], along the
#: tool, which points straight down the PSM root's -z at the grasp.
GRASP_DEPTH_M = 0.005
#: The suture needle's contact time constant, in solver steps: MuJoCo's floor.
#: MuJoCo clamps a shorter time constant to two steps (``refsafe``), since the
#: contact stops being stable below it.
NEEDLE_CONTACT_SOLVER_STEPS = 2
#: MuJoCo's critical damping ratio for the needle's contacts, its default.
NEEDLE_CONTACT_DAMPING_RATIO = 1.0


def configure_psm_articulation(robot_cfg: Any) -> None:
    """Apply the Newton settings above to one PSM ``ArticulationCfg``, in place."""
    from isaaclab_newton.sim.schemas.schemas_cfg import MujocoRigidBodyPropertiesCfg  # noqa: PLC0415

    robot_cfg.spawn.rigid_props = MujocoRigidBodyPropertiesCfg(gravcomp=1.0, disable_gravity=True)
    robot_cfg.actuators["psm"].armature = ARM_ARMATURE
    jaw = robot_cfg.actuators["psm_tool"]
    jaw.armature = JAW_ARMATURE
    jaw.stiffness = JAW_STIFFNESS
    jaw.damping = JAW_DAMPING
    jaw.effort_limit_sim = JAW_EFFORT_LIMIT


def compensate_gravity_if_disabled(asset_cfg: Any) -> None:
    """Give a rigid object that PhysX holds weightless the same treatment under Newton."""
    from isaaclab_newton.sim.schemas.schemas_cfg import MujocoRigidBodyPropertiesCfg  # noqa: PLC0415

    spawn = getattr(asset_cfg, "spawn", None)
    rigid_props = getattr(spawn, "rigid_props", None)
    if rigid_props is not None and getattr(rigid_props, "disable_gravity", False):
        spawn.rigid_props = MujocoRigidBodyPropertiesCfg(gravcomp=1.0, disable_gravity=True)


def stiffen_needle_contacts(asset_cfg: Any, solver_dt: float) -> None:
    """Give the suture needle's colliders MuJoCo's stiffest stable contact, in place.

    The time constant is ``NEEDLE_CONTACT_SOLVER_STEPS`` solver steps of
    ``solver_dt`` seconds. The needle takes precedence over what it touches
    (``mjc:priority``): MuJoCo otherwise averages the two colliders' time
    constants, and the jaws' 20 ms default would take back half of the change.
    """
    from isaaclab_newton.sim.schemas import MujocoCollisionCfg  # noqa: PLC0415

    contact = MujocoCollisionCfg(
        solref=(NEEDLE_CONTACT_SOLVER_STEPS * solver_dt, NEEDLE_CONTACT_DAMPING_RATIO),
        priority=1,
    )
    asset_cfg.spawn.collision_props = _with_fragment(asset_cfg.spawn.collision_props, contact)


def _with_fragment(collision_props: Any, fragment: Any) -> Any:
    """Return a spawn's ``collision_props`` with ``fragment`` appended, in any of its fragment forms.

    Isaac Lab takes no props, a bare fragment, a list of them, or a mapping from
    target pattern to a list; the fragment joins every entry of a mapping. A
    legacy ``CollisionPropertiesCfg`` cannot be combined with fragments.
    """
    from isaaclab.sim.schemas.schemas_cfg import SchemaFragment  # noqa: PLC0415

    if collision_props is None:
        return [fragment]
    if isinstance(collision_props, SchemaFragment):
        return [collision_props, fragment]
    if isinstance(collision_props, (list, tuple)):
        return [*collision_props, fragment]
    if isinstance(collision_props, dict):
        return {pattern: [*fragments, fragment] for pattern, fragments in collision_props.items()}
    raise TypeError(
        f"cannot add {type(fragment).__name__} to collision_props given as a legacy "
        f"{type(collision_props).__name__}; author it as collision fragments instead"
    )
