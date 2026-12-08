# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""STAR poking a tissue block or anatomy with two-way contact."""

from i4h_arena.scenes.base import Scene, arena_builder_cfg
from i4h_common.paths import numerical_source


def remove_cavity(case):
    """Remove the cavity and only the contact systems that depend on it."""
    case["assets"].pop("cavity", None)
    case["systems"] = [
        system
        for system in case["systems"]
        if not (system.get("type") == "static_contact" and system.get("mesh") == "cavity")
    ]


class CoupledPokeScene(Scene):
    name = "coupled_poke"
    profile = "block"

    def configure_args(self, args):
        import os

        if getattr(args, "presets", None) not in (None, "newton"):
            raise ValueError("Coupled poke requires Newton")
        args.presets = "newton"
        args.solve_relations = False
        os.environ.setdefault("I4H_DATA", str(numerical_source() / "data"))
        super().configure_args(args)

    def build(self):
        self.configure_args(self.args)
        from i4h_arena.envcfg.coupled_poke import make_environment

        return make_environment(self.name, self.profile, enable_cameras=getattr(self.args, "enable_cameras", False))

    def gym_spec(self, config_transform=None):
        from i4h_arena.envcfg.coupled_poke import CoupledPokeBuilder

        builder = CoupledPokeBuilder(self.arena_environment(), arena_builder_cfg(self.args))
        cfg, kwargs = builder.build_env_cfg()
        self.configure_env_cfg(cfg)
        if config_transform is not None:
            cfg = config_transform(cfg)
        gym_id, cfg, _ = builder.build_registered(env_cfg=cfg, env_kwargs=kwargs)
        return gym_id, cfg


class CoupledPokeCholeScene(CoupledPokeScene):
    name = "coupled_poke_chole"
    profile = "chole-1x"
