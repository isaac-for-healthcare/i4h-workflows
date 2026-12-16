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

    class Robot:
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
