# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Interactive life-size chole anatomy with three coupled PSM arms."""

import os

from i4h_arena.scenes.base import Scene, arena_builder_cfg
from i4h_common.paths import numerical_source


class ThreePsmCholeScene(Scene):
    name = "three_psm_chole"

    def configure_args(self, args):
        if getattr(args, "presets", None) not in (None, "newton"):
            raise ValueError("three_psm_chole requires Newton")
        args.presets = "newton"
        args.solve_relations = False
        os.environ.setdefault("I4H_DATA", str(numerical_source() / "data"))
        super().configure_args(args)

    def build(self):
        self.configure_args(self.args)
        from i4h_arena.envcfg.three_psm_chole import make_environment

        return make_environment()

    def gym_spec(self, config_transform=None):
        from i4h_arena.envcfg.three_psm_chole import ThreePSMBuilder

        builder = ThreePSMBuilder(self.arena_environment(), arena_builder_cfg(self.args))
        cfg, kwargs = builder.build_env_cfg()
        self.configure_env_cfg(cfg)
        if config_transform is not None:
            cfg = config_transform(cfg)
        gym_id, cfg, _ = builder.build_registered(env_cfg=cfg, env_kwargs=kwargs)
        return gym_id, cfg

    def configure_env_cfg(self, cfg):
        from isaaclab.devices.device_base import DevicesCfg

        from i4h_arena.devices.three_psm_keyboard import ThreePSMKeyboardCfg
        from i4h_arena.devices.three_psm_minimou import ThreePSMMiniMouCfg

        device = cfg.sim.device
        cfg.teleop_devices = DevicesCfg(
            devices={
                "three_psm_keyboard": ThreePSMKeyboardCfg(sim_device=device),
                "three_psm_minimou": ThreePSMMiniMouCfg(sim_device=device),
                "three_psm_minimou_dual": ThreePSMMiniMouCfg(sim_device=device, dual=True),
            }
        )
