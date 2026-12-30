# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from i4h_arena import environments
from i4h_arena.scenes.base import Scene, load_scene, scene_class, scene_specs
from i4h_common.manifest import SceneSpec


class _BlankScene(Scene):
    name = "blank"

    def build(self) -> Any:
        raise NotImplementedError


def test_every_scene_is_an_arena_environment_named_after_it() -> None:
    for name in scene_specs():
        environment = getattr(environments, "".join(part.capitalize() for part in name.split("_")))
        assert environment.name == name


def test_a_zero_dof_scene_opens_no_sensor_panels() -> None:
    spec = SceneSpec(
        name="blank",
        impl="test_scene:_BlankScene",
        embodiment="none",
        action_space="joint_position",
        dof=0,
        cameras=(),
        objects=(),
        robots=(),
        gripper=False,
    )
    scene = _BlankScene(spec, SimpleNamespace())

    assert scene.default_sensor_views() == ()
    assert scene.make_sensor_view(SimpleNamespace(unwrapped=SimpleNamespace(scene={}))).camera("room") is None


@pytest.mark.parametrize(
    "name", ["g1_tablecloth", "h2_tablecloth", "endoluminal_navigation", "endoluminal_navigation_arm"]
)
def test_newton_only_scenes_default_to_newton_without_presets(name, monkeypatch) -> None:
    """Arena's and Isaac Lab's runners build a scene without ``configure_args``.

    Without ``--presets`` they resolve the environment's default backend, and these
    scenes' callbacks install a Newton solver, which Arena rejects under PhysX.
    """
    from isaaclab_arena.utils.physics_backend import PhysicsBackend

    # Arena's Scene imports PhysX USD schemas, which only exist inside Kit.
    arena_scene = ModuleType("isaaclab_arena.scene.scene")
    arena_scene.Scene = lambda assets=(): SimpleNamespace(assets=assets)
    monkeypatch.setitem(sys.modules, "isaaclab_arena.scene.scene", arena_scene)
    args = SimpleNamespace(num_envs=1, presets=None, no_cameras=True, device="cpu")

    assert load_scene(name, args, register_assets=False).build().default_physics_backend is PhysicsBackend.NEWTON


def test_only_the_g1_loco_manipulation_scenes_rebuild_physx_per_episode() -> None:
    """NVBug 6953999: opting in drops IsaacLab ``startup`` events, so it stays per scene."""
    opted_in = set()
    for name, spec in scene_specs().items():
        module, _, attr = spec.impl.partition(":")
        if getattr(importlib.import_module(module), attr).fresh_physics_per_episode:
            opted_in.add(name)

    assert Scene.fresh_physics_per_episode is False
    assert opted_in == {"g1_cart", "g1_tray"}


@pytest.mark.parametrize(
    "name,expected", [("endoluminal_navigation", "numerical"), ("endoluminal_navigation_arm", "numerical")]
)
def test_direct_scene_uses_its_own_backend_default_and_help(name, expected):
    import argparse

    scene = load_scene(name, SimpleNamespace(), register_assets=False)
    assert scene._catheter_backend == expected
    parser = argparse.ArgumentParser()
    scene.add_cli_args(parser)
    assert f"default: {expected}" in parser.format_help()


@pytest.mark.parametrize("wrong", [True, False])
def test_a_wrong_import_in_a_scene_is_not_reported_as_a_missing_install(tmp_path, monkeypatch, wrong: bool) -> None:
    """NVBug 7184853 (WF-AI-004): ``No module named 'isaaclab_arena.envcfg'`` sent the agent to reinstall packages."""
    from i4h_arena.scenes import base

    module = "importlib.envcfg" if wrong else "i4h_package_not_installed"
    source = tmp_path / "scene_with_wrong_import.py"
    source.write_text(f"import os\nimport {module}\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = SimpleNamespace(impl="scene_with_wrong_import:X", source="x.yaml")
    monkeypatch.setattr(base, "scene_specs", lambda: {"blank": spec})

    with pytest.raises(ModuleNotFoundError) as raised:
        scene_class("blank")

    assert raised.value.name == module
    if wrong:
        assert f"scene blank: {source}:2 imports 'importlib.envcfg'" in str(raised.value)
        assert "not a missing install" in str(raised.value) and "i4h_arena.envcfg" in str(raised.value)
    else:
        assert str(raised.value) == f"No module named {module!r}"
