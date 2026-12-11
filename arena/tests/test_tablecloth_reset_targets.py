# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""H2 recording and replay start with the same targets for joints outside Pink's action."""

import ast
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]


def test_h2_reset_restores_the_authored_joint_targets():
    """Run the configured native reset event on nonzero leg poses and stale targets."""
    config = ROOT / "arena/i4h_arena/envcfg/tablecloth/h2_spread_tablecloth_env_cfg.py"
    tree = ast.parse(config.read_text())
    event_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "H2EventCfg")
    call = next(n.value for n in event_class.body if isinstance(n, ast.Assign))
    params = next((ast.literal_eval(k.value) for k in call.keywords if k.arg == "params"), {})

    source = ROOT / "third_party/IsaacLab-0e073af/source/isaaclab/isaaclab/envs/mdp/events.py"
    tree = ast.parse(source.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "reset_scene_to_default")
    namespace = {"torch": torch, "ManagerBasedEnv": object}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)  # noqa: S102

    default_position = torch.tensor([[-0.1, 0.3, -0.2]])
    default_velocity = torch.zeros_like(default_position)
    observed = {}

    def store(name, value):
        observed[name] = value.clone()

    robot = SimpleNamespace(
        data=SimpleNamespace(
            default_root_pose=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])),
            default_root_vel=SimpleNamespace(torch=torch.zeros(1, 6)),
            default_joint_pos=SimpleNamespace(torch=default_position),
            default_joint_vel=SimpleNamespace(torch=default_velocity),
        ),
        write_root_pose_to_sim_index=lambda **kwargs: None,
        write_root_velocity_to_sim_index=lambda **kwargs: None,
        write_joint_position_to_sim_index=lambda position, **kwargs: store("position", position),
        write_joint_velocity_to_sim_index=lambda velocity, **kwargs: store("velocity", velocity),
        set_joint_position_target_index=lambda target, **kwargs: store("position_target", target),
        set_joint_velocity_target_index=lambda target, **kwargs: store("velocity_target", target),
    )
    observed["position_target"] = torch.ones_like(default_position)
    observed["velocity_target"] = torch.ones_like(default_velocity)
    scene = SimpleNamespace(
        rigid_objects={},
        articulations={"robot": robot},
        cable_objects={},
        deformable_objects={},
        env_origins=torch.zeros(1, 3),
    )
    namespace["reset_scene_to_default"](SimpleNamespace(scene=scene), torch.tensor([0]), **params)

    torch.testing.assert_close(observed["position"], default_position)
    torch.testing.assert_close(observed["position_target"], observed["position"])
    torch.testing.assert_close(observed["velocity_target"], observed["velocity"])
