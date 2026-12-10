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
        from i4h_isaaclab.coupled_poke.terms import scripted_action

        return scripted_action(env.unwrapped)
