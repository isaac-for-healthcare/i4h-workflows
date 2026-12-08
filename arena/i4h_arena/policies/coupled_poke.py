# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Feedback control of measured tissue indentation."""

from dataclasses import dataclass

from isaaclab_arena.assets.register import register_policy
from isaaclab_arena.policy.policy_base import PolicyBase, PolicyCfg


@dataclass
class CoupledPokePolicyCfg(PolicyCfg):
    pass


@register_policy
class CoupledPokePolicy(PolicyBase[CoupledPokePolicyCfg]):
    name = "i4h_coupled_poke"

    def reset(self, env_ids=None):
        pass

    def get_action(self, env, observation):
        from i4h_isaaclab.coupled_poke.terms import measurements, scripted_action

        env = env.unwrapped
        action = scripted_action(env)
        if env.cfg.profile == "chole-1x":
            # Integrate the measured lateral tracking error into the target so
            # the arm can oppose contact forces instead of drifting off-patch.
            patch, tcp, *_ = measurements(env)
            action[:, :2] = ((patch[:, :2] - tcp[:, :2]) * 0.15 / (0.04 * env.step_dt)).clamp(-1, 1)
        return action
