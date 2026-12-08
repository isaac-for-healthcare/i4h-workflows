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


def test_cavity_removal_keeps_other_geometry_and_contacts():
    from i4h_arena.scenes.coupled_poke import remove_cavity

    case = {
        "assets": {"tissue": {}, "cavity": {}, "other": {}},
        "systems": [
            {"type": "static_contact", "mesh": "cavity"},
            {"type": "static_contact", "mesh": "other"},
            {"type": "tet", "body": "tissue"},
        ],
    }
    remove_cavity(case)
    assert set(case["assets"]) == {"tissue", "other"}
    assert case["systems"] == [
        {"type": "static_contact", "mesh": "other"},
        {"type": "tet", "body": "tissue"},
    ]


def test_life_size_policy_corrects_lateral_drift(monkeypatch):
    from types import SimpleNamespace

    import torch
    from i4h_isaaclab.coupled_poke import terms

    from i4h_arena.policies.coupled_poke import CoupledPokePolicy

    monkeypatch.setattr(terms, "scripted_action", lambda env: torch.tensor([[0.0, 0.0, -0.5]]))
    monkeypatch.setattr(
        terms,
        "measurements",
        lambda env: (torch.tensor([[0.0, 0.0, 0.0]]), torch.tensor([[0.003, -0.002, 0.0]])),
    )
    env = SimpleNamespace(cfg=SimpleNamespace(profile="chole-1x"), step_dt=1 / 30)
    env.unwrapped = env
    action = CoupledPokePolicy.get_action(None, env, None)
    assert action[0, 0] < 0 and action[0, 1] > 0
    assert action[0, 2] == -0.5

    env.cfg.profile = "block"
    assert torch.equal(CoupledPokePolicy.get_action(None, env, None), torch.tensor([[0.0, 0.0, -0.5]]))
