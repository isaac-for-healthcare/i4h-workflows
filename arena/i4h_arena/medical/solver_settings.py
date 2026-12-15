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
        self._settling_recovery = None
        self.timing = PhysicsTiming()
        self.status = "Apply resets all environments at the next control step."

    def live(self):
        """Whether the solver is bound, so its values can be read.

        The component's binding is invalid from a stop, a close or a failed build until the
        component binds again, and reading through it raises. The panel refreshes on Kit's
        update loop, which keeps running through all of these.
        """
        binding = self.env.i4h.sim
        return binding is not None and binding.physics.valid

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

    def _check_session(self):
        recorder = getattr(self.env, "recorder_manager", None)
        if recorder is not None and recorder.cfg.recording_enabled:
            raise ValueError("Use a session without recording to tune solver settings.")
        if getattr(self.env, "_episode_limit", None) is not None:
            raise ValueError("Use a session without an episode limit to tune solver settings.")
        if getattr(self.env, "_navigation_settled_start", None) is None:
            raise ValueError("Wait for initial navigation settling before tuning solver settings.")

    def queue(self, values):
        if not self.live():
            raise ValueError("The solver is not running; nothing to apply.")
        active = self.values()
        if set(values) != set(active):
            raise ValueError("Solver controls do not match the active scene; reload the values.")
        checked = {}
        for key, value in values.items():
            label, low, high = FIELDS[key]
            if isinstance(value, bool) or int(value) != value or not low <= value <= high:
                raise ValueError(f"{label} must be an integer from {low} to {high}.")
            checked[key] = int(value)
        self._check_session()
        self.pending = checked
        self.status = "Queued. Resume simulation to apply at the next control step."

    def apply_pending(self):
        """Return reset observations on a reset, or None when no reset took place."""
        if self.pending is None:
            return
        requested, self.pending = self.pending, None
        try:
            self._check_session()
        except ValueError as error:
            self.status = f"Not applied: {error}"
            return
        before = self.values()
        binding = self.env.i4h.physics
        contact, wall = self._systems()
        case = self.env.i4h.solver_cfg.case
        before_sim = case["sim"].copy()
        before_systems = [(spec, spec.copy()) for spec in case["systems"]]
        previous_start = self.env._navigation_settled_start
        previous_history = getattr(self.env, "navigation_settling_history", None)
        reset_started = False
        failure = None

        def assign(values):
            binding.substeps, binding.iterations = values["substeps"], values["iterations"]
            if contact is not None:
                contact.iterations = values["contact_iterations"]
            if wall is not None:
                wall.sweeps = values["vessel_sweeps"]

        def rollback():
            assign(before)
            case["sim"].clear()
            case["sim"].update(before_sim)
            for spec, saved in before_systems:
                spec.clear()
                spec.update(saved)
            binding.prepare()
            self.env._navigation_settled_start = previous_start
            self.env.navigation_settling_history = previous_history

        def recover_settling(error, ids):
            nonlocal failure
            rollback()
            # Finish the same native reset, including its observers and recorder
            # hooks. A second env.reset() would count another Arena episode.
            previous_start.restore(ids)
            failure = error
            logger.warning("solver panel settling failed; restored previous start: %s", error)

        self.env.i4h.sync_views()
        try:
            assign(requested)
            binding.prepare()  # Invalidates Lab's graph; the next physics step captures it.
            # Persist only within the transaction, so future rebuilds agree with live settings.
            case["sim"].update(substeps=requested["substeps"], iterations=requested["iterations"])
            for spec in case["systems"]:
                if spec["type"] == "graph_containment" and contact is not None:
                    spec["iterations"] = requested["contact_iterations"]
                if spec["type"] == "rod_pbd" and spec.get("body") == "lumen" and wall is not None:
                    spec["sweeps"] = requested["vessel_sweeps"]
            self.env.invalidate_navigation_start()
            self.timing.reset()
            self._settling_recovery = recover_settling
            reset_started = True
            result = self.env.reset()
        except Exception as error:
            try:
                rollback()
                # Failures outside settling (e.g. observation refresh) still restore
                # the configuration and run the native reset with the saved start.
                result = self.env.reset() if reset_started else None
            except Exception as recovery_error:
                self.status = f"Not applied: {error}; recovery failed: {recovery_error}"
                raise RuntimeError(self.status) from recovery_error
            self.status = f"Not applied: {error}"
            logger.exception("solver panel update rolled back")
            return result
        finally:
            self._settling_recovery = None
        if failure is not None:
            self.status = f"Not applied: {failure}"
            return result
        self.revision += 1
        self.status = "Applied. All environments reset with a fresh settled start."
        logger.info("solver panel applied %s", requested)
        return result

    def recover_settling(self, error, ids):
        """Recover a tuning reset before the native reset lifecycle finishes."""
        if self._settling_recovery is None:
            return False
        self._settling_recovery(error, ids)
        return True
