# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""STAR poking the life-size chole anatomy with two-way contact."""

from i4h_arena.scenes.coupled_poke import CoupledPokeScene


class CoupledPokeCholeScene(CoupledPokeScene):
    name = "coupled_poke_chole"
    profile = "chole-1x"
