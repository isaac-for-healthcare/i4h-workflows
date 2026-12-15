# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Legacy navigation with a settled, per-world episode start."""

import torch
from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnv

from i4h_arena.medical.navigation_settling import SettledNavigationMixin


class LegacyNavigationEnv(SettledNavigationMixin, IsaacLabArenaManagerBasedRLEnv):
    def reset_to(self, state, env_ids=slice(None), seed=None, is_relative=False):
        """Reset to a recorded scene state, then start from the settled catheter again.

        Lab resets the worlds, which restores the settled start, and then writes the recorded
        scene state. Writing an articulation marks its worlds for Newton's deferred solver reset,
        and the ``sim.forward()`` that ends Lab's ``reset_to`` runs it: the rod manager puts the
        rod back on its unsettled seed and clears the coupling history, so a mounted-arm replay
        began with the tip millimetres from where its recording began. A legacy recording holds
        no rod state, so the settled start goes back in after that flush, the way the numerical
        environment restores its recorded state after the host reset. Lab also leaves the recorded
        joint state as the arm's targets; those go back to the settled start's too.
        """
        observations, extras = super().reset_to(state, env_ids, seed, is_relative)
        start = getattr(self, "_navigation_settled_start", None)
        if start is None:
            return observations, extras
        if env_ids is None:
            env_ids = slice(None)
        ids = (
            torch.arange(self.num_envs, device=self.device)[env_ids]
            if isinstance(env_ids, slice)
            else torch.as_tensor(env_ids, device=self.device)
        )
        start.restore(ids)
        start.restore_joint_targets(ids)
        # Lab computed these from the re-seeded rod.
        self.obs_buf = self.observation_manager.compute(update_history=False)
        return self.obs_buf, self.extras
