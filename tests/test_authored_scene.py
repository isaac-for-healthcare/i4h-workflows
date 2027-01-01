# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of authored content construction at the simulator boundary."""

from __future__ import annotations

import importlib.util
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def runtime(monkeypatch):
    prims = {}

    def spawn(path, cfg, translation=None, orientation=None, **kwargs):
        prim = SimpleNamespace(custom_data={}, translation=translation, orientation=orientation)
        prim.SetCustomDataByKey = prim.custom_data.__setitem__
        prims[path] = prim
        return prim

    def clone(func):
        def wrapped(path, cfg, *args, **kwargs):
            prim = func(path.replace("env_.*", "env_0"), cfg, *args, **kwargs)
            if "env_.*" in path:
                prims[path.replace("env_.*", "env_1")] = deepcopy(prim)
            return prim

        return wrapped

    class Cfg:
        InitialStateCfg = SimpleNamespace
        OffsetCfg = SimpleNamespace

        def __init__(self, **kwargs):
            self.func = clone(spawn)
            self.__dict__.update(kwargs)

    def reset_scene_to_default(env, env_ids, reset_joint_targets=False):
        pass

    class Robot:
        event_config = None
        camera_config = None

        def __init__(self, **kwargs):
            self.scene_config = SimpleNamespace(
                robot=SimpleNamespace(spawn=Cfg(), init_state=SimpleNamespace(joint_pos={"joint.*": 1.2}))
            )
            self.observation_config = SimpleNamespace(
                policy=SimpleNamespace(object_position=object(), joint_pos=object())
            )

        def set_initial_pose(self, pose):
            self.pose = pose

    sim = dict.fromkeys(
        (
            "CuboidCfg",
            "PinholeCameraCfg",
            "RigidBodyPropertiesCfg",
            "MassPropertiesCfg",
            "CollisionPropertiesCfg",
            "PreviewSurfaceCfg",
            "UsdFileCfg",
        ),
        Cfg,
    )
    sim.update(clone=clone, spawn_cuboid=spawn)
    modules = {
        "isaaclab": {},
        "isaaclab.sim": sim,
        "isaaclab.assets": {"AssetBaseCfg": Cfg, "RigidObjectCfg": Cfg},
        "isaaclab.sensors": {"CameraCfg": Cfg},
        "isaaclab.utils": {"configclass": lambda cls: cls},
        "isaaclab_arena.assets.registries": {
            "AssetRegistry": lambda: SimpleNamespace(get_asset_by_name=lambda name: Robot)
        },
        "isaaclab_arena.assets.asset": {"Asset": object},
        "isaaclab_arena.utils.pose": {"Pose": SimpleNamespace},
        "pxr": {"Gf": SimpleNamespace(), "Usd": SimpleNamespace()},
        "isaaclab.envs": {},
        "isaaclab.envs.mdp": {"reset_scene_to_default": reset_scene_to_default},
        "isaaclab.managers": {"EventTermCfg": SimpleNamespace},
        # Arena merges configclass instances; for the test, keep every term of each input.
        "isaaclab_arena.utils.configclass": {
            "combine_configclass_instances": lambda name, *parts: SimpleNamespace(
                **{
                    k: getattr(part, k)
                    for part in parts
                    if part is not None
                    for k in dir(part)
                    if not k.startswith("_")
                }
            )
        },
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    # ConfigAsset's public contract, without importing the simulator's Asset base.
    class ConfigAsset:
        def __init__(self, name, cfg):
            self.name, self.cfg = name, cfg

    module = ModuleType("i4h_arena.assets.config_asset")
    module.ConfigAsset = ConfigAsset
    monkeypatch.setitem(sys.modules, module.__name__, module)
    path = Path(__file__).parents[1] / "arena/i4h_arena/assets/authored_scene.py"
    spec = importlib.util.spec_from_file_location("authored_scene_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "import_module", lambda name: None)
    return module, prims, Robot


def item(kind, name, **kwargs):
    return dict(
        kind=kind,
        name=name,
        relative_prim_path=name.title(),
        position_m=(1, 2, 3),
        rotation_xyzw=(0, 0, 0, 1),
        scale=(1, 1, 1),
        **kwargs,
    )


@pytest.mark.parametrize("preset", ["g1", "franka_ultrasound"])
def test_reopened_content_restores_export_markers_before_cloning(runtime, preset):
    module, prims, _ = runtime
    items = (
        item("known_asset", "robot", preset=preset),
        item("known_asset", "table", preset="surgical_table"),
        item("cube", "cube", physics="rigid", color=(0, 0, 1)),
        item("usd", "prop", physics="static", usd_path="custom.usd"),
        item(
            "camera",
            "camera",
            alias="room",
            resolution=(640, 480),
            focal_length=47,
            focus_distance=3,
            horizontal_aperture=22,
            vertical_aperture=16,
            clipping_range_m=(0.1, 10),
        ),
    )
    assets, robot = module.build_authored_content(items, enable_cameras=True)
    configs = {asset.cfg.prim_path: asset.cfg.spawn for asset in assets}
    configs["{ENV_REGEX_NS}/Robot"] = robot.scene_config.robot.spawn
    for path, cfg in configs.items():
        cfg.func(path.replace("{ENV_REGEX_NS}", "/World/envs/env_.*"), cfg)

    for saved in items:
        for env in (0, 1):
            prim = prims[f"/World/envs/env_{env}/{saved['relative_prim_path']}"]
            assert json.loads(prim.custom_data["i4h_authoring"]) == json.loads(json.dumps(saved))

    # The next save can discover all old items as well as a newly added helper item.
    old_markers = [json.loads(prim.custom_data["i4h_authoring"]) for path, prim in prims.items() if "env_0/" in path]
    assert {marker["name"] for marker in old_markers} == {saved["name"] for saved in items}
    assert robot.pose.position_xyz == (1, 2, 3)


@pytest.mark.parametrize("enable_cameras", [False, True])
def test_authored_franka_does_not_observe_a_missing_phantom(runtime, enable_cameras):
    module, _, Robot = runtime
    assets, robot = module.build_authored_content(
        (
            item("known_asset", "robot", preset="franka_ultrasound"),
            item("known_asset", "table", preset="surgical_table"),
        ),
        enable_cameras=enable_cameras,
    )
    assert {asset.name for asset in assets} == {"table"}
    assert robot.observation_config.policy.object_position is None
    assert robot.observation_config.policy.joint_pos is not None
    assert Robot().observation_config.policy.object_position is not None


def test_saved_joint_pose_replaces_ready_pose_and_regex_defaults(runtime):
    module, _, Robot = runtime
    saved = {"panda_joint1": 0.15, "panda_joint2": -0.75}
    _, robot = module.build_authored_content(
        (item("known_asset", "robot", preset="franka_ultrasound", joint_positions=saved),), enable_cameras=True
    )
    assert robot.scene_config.robot.init_state.joint_pos == saved
    assert Robot().scene_config.robot.init_state.joint_pos == {"joint.*": 1.2}


def test_old_source_without_joint_positions_keeps_its_initial_pose(runtime):
    module, _, _ = runtime
    _, robot = module.build_authored_content(
        (item("known_asset", "robot", preset="franka_ultrasound"),), enable_cameras=False
    )
    assert robot.scene_config.robot.init_state.joint_pos == {"joint.*": 1.2}


def test_reopened_franka_resets_to_its_saved_joints(runtime):
    """WF-AI-078 (Dec-19): the reopened Franka arm drifted from its saved joints; its embodiment resets no joints."""
    module, _, _ = runtime
    _, robot = module.build_authored_content(
        (item("known_asset", "robot", preset="franka_ultrasound", joint_positions={"panda_joint1": 1.5}),),
        enable_cameras=True,
    )
    term = robot.event_config.reset_to_saved_joints
    assert term.mode == "reset" and term.func.__name__ == "reset_scene_to_default"
    assert term.params == {"reset_joint_targets": True}


def test_a_robot_that_resets_its_joints_gets_no_second_reset(runtime):
    module, _, Robot = runtime

    def reset_all_articulation_joints(env, env_ids):
        pass

    own = SimpleNamespace(reset_all=SimpleNamespace(mode="reset", func=reset_all_articulation_joints))
    Robot.event_config = own
    _, robot = module.build_authored_content((item("known_asset", "robot", preset="g1"),), enable_cameras=True)
    assert robot.event_config is own


@pytest.mark.parametrize("alias, key", [("room_camera", "authored_room_camera"), ("side_camera", "side_camera")])
def test_an_authored_camera_named_like_the_robot_rig_keeps_its_own_key(runtime, alias, key):
    """WF-AI-078 (Dec-19): the authored RoomCamera (alias room_camera) vanished behind the Franka rig's room_camera."""
    module, _, Robot = runtime
    Robot.camera_config = SimpleNamespace(room_camera=object(), wrist_camera=object())
    camera = item(
        "camera",
        "camera",
        alias=alias,
        resolution=(640, 480),
        focal_length=47,
        focus_distance=3,
        horizontal_aperture=22,
        vertical_aperture=16,
        clipping_range_m=(0.1, 10),
    )
    assets, _ = module.build_authored_content(
        (item("known_asset", "robot", preset="franka_ultrasound"), camera), enable_cameras=True
    )
    assert [asset.name for asset in assets] == [key]
    assert assets[0].cfg.prim_path == "{ENV_REGEX_NS}/Camera"


def test_a_renamed_authored_camera_never_takes_another_authored_key(runtime):
    """Greptile on #440: room_camera and authored_room_camera both passed the snapshot checks; renaming the first to
    authored_room_camera left two cameras under one key, so the reopened scene kept only one."""
    module, _, Robot = runtime
    Robot.camera_config = SimpleNamespace(room_camera=object(), wrist_camera=object())

    def camera(alias, path):
        return item(
            "camera",
            path,
            alias=alias,
            resolution=(640, 480),
            focal_length=47,
            focus_distance=3,
            horizontal_aperture=22,
            vertical_aperture=16,
            clipping_range_m=(0.1, 10),
        )

    assets, _ = module.build_authored_content(
        (
            item("known_asset", "robot", preset="franka_ultrasound"),
            camera("room_camera", "camera_a"),
            camera("authored_room_camera", "camera_b"),
        ),
        enable_cameras=True,
    )
    names = [asset.name for asset in assets]
    assert len(set(names)) == len(names) == 2
    assert "authored_room_camera" in names and "room_camera" not in names


def test_a_baked_robot_runs_at_its_declared_control_rate(runtime):
    """A baked G1 declared 50 Hz and ran at Arena's 15 Hz default, where its walking controller falls."""
    module, _, robot = runtime
    robot_item = item("known_asset", "robot", preset="g1")
    _, embodiment = module.build_authored_content((robot_item,), enable_cameras=False)
    env_cfg = SimpleNamespace(sim=SimpleNamespace(dt=1 / 120, render_interval=2), decimation=8)
    assert embodiment.tune_env_cfg(env_cfg) is env_cfg
    assert 1 / (env_cfg.sim.dt * env_cfg.decimation) == pytest.approx(50)
    assert env_cfg.sim.render_interval == env_cfg.decimation

    # A robot that tunes its own environment, as the Franka does, keeps its settings.
    robot.tune_env_cfg = lambda self, env_cfg: "own"
    _, embodiment = module.build_authored_content((robot_item,), enable_cameras=False)
    assert embodiment.tune_env_cfg(env_cfg) == "own"
