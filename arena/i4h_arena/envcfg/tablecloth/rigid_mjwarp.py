# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MJWarp manager that leaves the cloth to VBD in the coupled tablecloth physics.

Since Newton's MuJoCo flex support, :class:`newton.solvers.SolverMuJoCo` turns
every spring, triangle and tetrahedron with an ``ACTIVE`` particle into a MuJoCo
flex. Isaac Lab's coupled MJWarp + VBD manager builds ``SolverMuJoCo`` on the
whole model, so the cloth would be simulated twice, and MuJoCo 4 refuses the
``implicitfast`` integrator for a model with flex elasticity. Newton converts
only elements with an ``ACTIVE`` particle (``newton.solvers.mujoco.flex``), and
reads the flags once, while the solver is built; hiding the particles for that
call keeps MuJoCo on the robot and VBD on the cloth.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager
from newton import Model, ParticleFlags


@contextmanager
def particles_inactive(model: Model) -> Iterator[None]:
    """Clear ``ParticleFlags.ACTIVE`` on every particle for the block, then restore the flags."""
    if not model.particle_count:
        yield
        return
    flags = model.particle_flags
    saved = flags.numpy().copy()
    flags.assign(saved & np.invert(np.asarray(int(ParticleFlags.ACTIVE), dtype=saved.dtype)))
    try:
        yield
    finally:
        flags.assign(saved)


class RigidOnlyMJWarpManager(NewtonMJWarpManager):
    """Build MuJoCo Warp on the rigid bodies only; the particles belong to the coupled VBD solver."""

    @classmethod
    def _create_solver(cls, model, solver_cfg):
        with particles_inactive(model):
            solver = super()._create_solver(model, solver_cfg)
        if solver.mj_model.nflex:
            raise RuntimeError(
                f"MuJoCo took {solver.mj_model.nflex} flexes from the cloth particles; "
                "the cloth would be simulated by both MuJoCo and VBD."
            )
        return solver
