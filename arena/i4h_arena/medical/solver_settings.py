# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Session solver controls applied between complete environment steps."""

from __future__ import annotations

import logging

from i4h_arena.medical.physics_timing import PhysicsTiming

logger = logging.getLogger(__name__)

# Label, minimum, maximum. These bound the operator controls, not physical accuracy.
FIELDS = {
    "substeps": ("Physics substeps", 1, 32),
    "iterations": ("Constraint iterations", 1, 256),
    "contact_iterations": ("Contact passes / iteration", 1, 16),
    "vessel_sweeps": ("Vessel sweeps / iteration", 1, 32),
}


class NumericalSolverSettings:
    def __init__(self, env):
        self.env = env
        self.pending = None
        self.revision = 0
        self.timing = PhysicsTiming()
        self.status = "Apply resets all environments at the next control step."

    def _systems(self):
        systems = self.env.i4h.systems
        contact = next((s for s in systems if type(s).__name__ == "GraphContainment"), None)
        wall = next((s for s in systems if type(s).__name__ == "RodPbd" and s.body.name == "lumen"), None)
        return contact, wall

    def values(self):
        binding = self.env.i4h.physics
        contact, wall = self._systems()
        values = {"substeps": int(binding.substeps), "iterations": int(binding.iterations)}
        if contact is not None:
            values["contact_iterations"] = int(contact.iterations)
        if wall is not None:
            values["vessel_sweeps"] = int(wall.sweeps)
        return values

    def readout(self):
        binding = self.env.i4h.physics
        return (
            f"Numerical / Newton | {self.env.num_envs} environment(s)\n"
            f"Physics: {1 / binding.dt:g} Hz | Control: {1 / (binding.dt * self.env.cfg.decimation):g} Hz\n"
            f"Substep dt: {1000 * binding.dt / binding.substeps:.3f} ms"
        )

    def queue(self, values):
        active = self.values()
        if set(values) != set(active):
            raise ValueError("Solver controls do not match the active scene; reload the values.")
        checked = {}
        for key, value in values.items():
            label, low, high = FIELDS[key]
            if isinstance(value, bool) or int(value) != value or not low <= value <= high:
                raise ValueError(f"{label} must be an integer from {low} to {high}.")
            checked[key] = int(value)
        recorder = getattr(self.env, "recorder_manager", None)
        if recorder is not None and recorder.cfg.recording_enabled:
            raise ValueError("Use a session without recording to tune solver settings.")
        self.pending = checked
        self.status = "Queued. Resume simulation to apply at the next control step."

    def apply_pending(self):
        if self.pending is None:
            return
        requested, self.pending = self.pending, None
        before = self.values()
        binding = self.env.i4h.physics
        contact, wall = self._systems()

        def assign(values):
            binding.substeps, binding.iterations = values["substeps"], values["iterations"]
            if contact is not None:
                contact.iterations = values["contact_iterations"]
            if wall is not None:
                wall.sweeps = values["vessel_sweeps"]

        self.env.i4h.sync_views()
        try:
            assign(requested)
            binding.prepare()  # Invalidates Lab's graph; the next physics step captures it.
        except Exception as error:
            assign(before)
            binding.prepare()
            self.status = f"Not applied: {error}"
            logger.exception("solver panel update rolled back")
            return
        # Preserve these settings if Lab rebuilds the model later in this session.
        case = self.env.i4h.solver_cfg.case
        case["sim"].update(substeps=requested["substeps"], iterations=requested["iterations"])
        for spec in case["systems"]:
            if spec["type"] == "graph_containment" and contact is not None:
                spec["iterations"] = requested["contact_iterations"]
            if spec["type"] == "rod_pbd" and spec.get("body") == "lumen" and wall is not None:
                spec["sweeps"] = requested["vessel_sweeps"]
        self.env.invalidate_navigation_start()
        self.timing.reset()
        self.revision += 1
        self.env.reset()
        self.status = "Applied. All environments reset with a fresh settled start."
        logger.info("solver panel applied %s", requested)
