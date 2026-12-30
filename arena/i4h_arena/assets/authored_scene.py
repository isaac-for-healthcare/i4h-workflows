# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build scene content from the authoring snapshot values saved in scene source."""

from __future__ import annotations

import dataclasses
import json
import re
from importlib import import_module
from typing import Any

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab_arena.assets.registries import AssetRegistry
from isaaclab_arena.utils.pose import Pose
from pxr import Gf, Usd

from i4h_arena.assets.authoring_catalog import AuthoringAssetPreset, authoring_asset
from i4h_arena.assets.config_asset import ConfigAsset


@sim_utils.clone
def _spawn_authored_cube(
    prim_path: str, cfg: _AuthoredCubeCfg, translation=None, orientation=None, **kwargs
) -> Usd.Prim:
    # Live editing sizes a unit cube through its prim transform. Preserve that
    # transform so a baked cube has the same geometry and snapshot scale.
    prim = sim_utils.spawn_cuboid(prim_path, cfg, translation, orientation, **kwargs)
    prim.GetAttribute("xformOp:scale").Set(Gf.Vec3d(*cfg.root_scale))
    return prim


@configclass
class _AuthoredCubeCfg(sim_utils.CuboidCfg):
    func = _spawn_authored_cube
    root_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)


def _restore_authoring_marker(spawn: Any, item: dict[str, Any]) -> None:
    """Keep baked content discoverable by the next baseline-free live export."""
    original_spawn = spawn.func
    marker = json.dumps(item)

    @sim_utils.clone
    def spawn_marked(prim_path: str, cfg: Any, translation=None, orientation=None, **kwargs) -> Usd.Prim:
        prim = original_spawn(prim_path, cfg, translation, orientation, **kwargs)
        # Set the marker before clone copies the source into the other environments.
        prim.SetCustomDataByKey("i4h_authoring", marker)
        return prim

    spawn.func = spawn_marked


def _camera(item: dict[str, Any], prim_path: str) -> CameraCfg:
    width, height = item["resolution"]
    return CameraCfg(
        prim_path=prim_path,
        width=width,
        height=height,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=item["focal_length"],
            focus_distance=item["focus_distance"],
            horizontal_aperture=item["horizontal_aperture"],
            vertical_aperture=item["vertical_aperture"],
            clipping_range=tuple(item["clipping_range_m"]),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=tuple(item["position_m"]), rot=tuple(item["rotation_xyzw"]), convention="opengl"
        ),
    )


def _prop(item: dict[str, Any], prim_path: str, preset: AuthoringAssetPreset | None) -> AssetBaseCfg:
    physics = preset.physics if preset else item["physics"]
    mass = item.get("mass_kg", preset.mass_kg if preset else None)
    rigid = physics == "rigid"
    physics_options = {
        "rigid_props": sim_utils.RigidBodyPropertiesCfg() if rigid else None,
        "mass_props": sim_utils.MassPropertiesCfg(mass=mass) if rigid and mass is not None else None,
    }
    scale = tuple(item["scale"])
    if item["kind"] == "cube":
        spawn = _AuthoredCubeCfg(
            size=(1.0, 1.0, 1.0),
            root_scale=scale,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(item["color"]), roughness=0.45),
            **physics_options,
        )
    else:
        spawn = sim_utils.UsdFileCfg(
            usd_path=preset.usd_path if preset else item["usd_path"], scale=scale, **physics_options
        )
    config_type = RigidObjectCfg if rigid else AssetBaseCfg
    return config_type(
        prim_path=prim_path,
        init_state=config_type.InitialStateCfg(pos=tuple(item["position_m"]), rot=tuple(item["rotation_xyzw"])),
        spawn=spawn,
    )


#: Reset events that write the articulation's joint state from its configured defaults.
JOINT_STATE_RESETS = {
    "reset_all_articulation_joints",
    "reset_scene_to_default",
    "reset_joints_by_offset",
    "reset_joints_by_scale",
}


def _field_names(config: Any) -> set[str]:
    if config is None:
        return set()
    if dataclasses.is_dataclass(config):
        return {field.name for field in dataclasses.fields(config)}
    return set(vars(config))


def _resets_joint_state(events: Any) -> bool:
    for name in _field_names(events):
        term = getattr(events, name, None)
        if getattr(term, "mode", None) == "reset" and getattr(getattr(term, "func", None), "__name__", "") in (
            JOINT_STATE_RESETS
        ):
            return True
    return False


def _reset_to_saved_joints(embodiment: Any) -> None:
    """Make the reopened robot start from its saved joints (docs/development/nvbug-7184853-joint-pose.md:10-17).

    An authored scene has no task, so only the embodiment's own reset events run. G1's resets its joints to their
    defaults; the Franka ultrasound embodiment has none, so its arm kept whatever the steps before READY left
    (WF-AI-078, Dec-19: panda_joint1 saved 1.5, reopened -0.06). Add the scene reset the Franka task configs use,
    with the joint targets, so the hold keeps the saved pose.
    """
    if _resets_joint_state(getattr(embodiment, "event_config", None)):
        return
    import isaaclab.envs.mdp as base_mdp
    from isaaclab.managers import EventTermCfg
    from isaaclab_arena.utils.configclass import combine_configclass_instances

    @configclass
    class AuthoredJointResetCfg:
        reset_to_saved_joints: EventTermCfg = EventTermCfg(
            func=base_mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True}
        )

    embodiment.event_config = combine_configclass_instances(
        "AuthoredEmbodimentEventsCfg", getattr(embodiment, "event_config", None), AuthoredJointResetCfg()
    )


def _run_at_control_rate(embodiment: Any, control_hz: float) -> None:
    """Control the robot at the rate its catalogue entry and the baked manifest declare.

    Arena's default is 15 Hz. G1's whole-body controller balances at 50 Hz, and only the shipped G1 scenes asked for
    it: a baked G1 declared 50 Hz, ran at 15 Hz, and could not walk 2 m straight (NVBug 7184853). An embodiment with a
    ``tune_env_cfg`` of its own keeps it.
    """
    if callable(getattr(embodiment, "tune_env_cfg", None)):
        return

    def tune_env_cfg(env_cfg: Any) -> Any:
        env_cfg.sim.dt = 1 / 200
        env_cfg.decimation = round(200 / control_hz)
        env_cfg.sim.render_interval = env_cfg.decimation
        return env_cfg

    embodiment.tune_env_cfg = tune_env_cfg


def build_authored_content(items: tuple[dict[str, Any], ...], *, enable_cameras: bool) -> tuple[list[ConfigAsset], Any]:
    """Build the props and cameras and instantiate the registered robot, if declared.

    The scene owns these normalized values. Building it never reads a run directory.
    """
    assets: list[ConfigAsset] = []
    embodiment = None
    for item in items:
        preset = authoring_asset(item["preset"]) if item["kind"] == "known_asset" else None
        if preset and preset.embodiment:
            metadata = preset.embodiment
            import_module(metadata.module)
            robot = AssetRegistry().get_asset_by_name(metadata.registry_name)
            embodiment = robot(enable_cameras=enable_cameras)
            embodiment.set_initial_pose(
                Pose(position_xyz=tuple(item["position_m"]), rotation_xyzw=tuple(item["rotation_xyzw"]))
            )
            if "joint_positions" in item:
                embodiment.scene_config.robot.init_state.joint_pos = {
                    re.escape(name): value for name, value in item["joint_positions"].items()
                }
            _restore_authoring_marker(embodiment.scene_config.robot.spawn, item)
            if metadata.registry_name == "franka_ultrasound":
                # The scan task's phantom location is not part of a free-form authored scene.
                embodiment.observation_config.policy.object_position = None
            _reset_to_saved_joints(embodiment)
            _run_at_control_rate(embodiment, metadata.control_hz)
            continue

        prim_path = "{ENV_REGEX_NS}/" + item["relative_prim_path"]
        if item["kind"] == "camera":
            if enable_cameras:
                cfg = _camera(item, prim_path)
                _restore_authoring_marker(cfg.spawn, item)
                assets.append(ConfigAsset(item["alias"], cfg))
        else:
            cfg = _prop(item, prim_path, preset)
            _restore_authoring_marker(cfg.spawn, item)
            assets.append(ConfigAsset(item["name"], cfg))
    if embodiment is not None:
        # Arena merges the scene, the embodiment's own scene and its camera rig field by field, so an authored item
        # named like one of the robot's (the Franka rig has a room_camera) would silently replace it or be replaced.
        # Keep the authored item under its own key; its prim path and authoring marker stay as saved.
        # The new key must be free of the robot's fields and of every authored key, and is reserved once chosen:
        # room_camera and an authored_room_camera must not both end up as authored_room_camera (Greptile on #440).
        robot_fields = _field_names(embodiment.scene_config) | _field_names(getattr(embodiment, "camera_config", None))
        taken = robot_fields | {asset.name for asset in assets}
        for asset in assets:
            if asset.name not in robot_fields:
                continue
            name, index = f"authored_{asset.name}", 2
            while name in taken:
                name, index = f"authored_{asset.name}_{index}", index + 1
            taken.add(name)
            asset.name = name
    return assets, embodiment
