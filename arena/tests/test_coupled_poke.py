# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise workflow discovery and runner dispatch without launching the simulator."""

import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("suffix,scene_class", [("", "CoupledPoke"), ("_chole", "CoupledPokeChole")])
def test_poke_dispatches_shared_controller_with_five_second_budget(suffix, scene_class):
    scene = "coupled_poke" + suffix
    name = "surgical_" + scene
    result = subprocess.run(
        [str(ROOT / "run.sh"), "show", name, "--rule-based", "--episodes", "10", "--presets", "newton"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"i4h_arena.environments:{scene_class}" in result.stdout
    assert "i4h_arena.policies.coupled_poke.CoupledPokePolicy" in result.stdout
    assert "--num_episodes 10" in result.stdout
    manifest = yaml.safe_load((ROOT / f"arena/i4h_arena/scenes/manifest/{scene}.yaml").read_text())
    assert manifest["max_steps"] / manifest["control_hz"] == 5
    assert manifest["dof"] == 3
    assert manifest["cameras"] == ["room"]


@pytest.mark.parametrize("scene_name", ["coupled_poke", "coupled_poke_chole"])
def test_physx_is_rejected_before_loading_robot_or_tissue(scene_name):
    from argparse import Namespace

    from i4h_arena.scenes.base import load_scene

    args = Namespace(presets="physx")
    scene = load_scene(scene_name, args, register_assets=False)
    with pytest.raises(ValueError, match="requires Newton"):
        scene.configure_args(args)


def test_chole_uses_original_shared_anatomy_profile():
    from i4h_arena.scenes.coupled_poke_chole import CoupledPokeCholeScene

    assert CoupledPokeCholeScene.profile == "chole"
