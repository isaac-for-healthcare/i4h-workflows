# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Legacy navigation with a settled, per-world episode start."""

from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnv

from i4h_arena.medical.navigation_settling import SettledNavigationMixin


class LegacyNavigationEnv(SettledNavigationMixin, IsaacLabArenaManagerBasedRLEnv):
    pass
