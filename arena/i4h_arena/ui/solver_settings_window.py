# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kit panel for the numerical endoluminal solver."""

import asyncio

from i4h_arena.medical.solver_settings import FIELDS


class SolverSettingsWindow:
    def __init__(self, settings):
        from omni import ui

        self.settings = settings
        self.models = {}
        self._revision = settings.revision
        self._window = ui.Window("Endoluminal Solver", width=470, height=470)
        with self._window.frame, ui.VStack(spacing=4):
            self._readout = ui.Label(settings.readout(), height=50, word_wrap=True)
            with ui.CollapsableFrame("Performance", collapsed=False):
                self._timing = ui.Label(settings.timing.readout(), height=75, word_wrap=True)
            for key, value in settings.values().items():
                label, low, high = FIELDS[key]
                with ui.HStack(height=22):
                    ui.Label(label, width=205)
                    field = ui.IntDrag(min=low, max=high, step=1)
                    field.model.set_value(value)
                    self.models[key] = field.model
            with ui.HStack(height=24, spacing=8):
                ui.Button("Apply and reset", clicked_fn=self.apply)
                ui.Button("Reload active values", clicked_fn=self.reload)
            self._status = ui.Label(settings.status, height=40, word_wrap=True)
        self._dock_task = asyncio.ensure_future(self._dock())

    async def _dock(self):
        import omni.kit.app
        from omni import ui

        await omni.kit.app.get_app().next_update_async()
        target = ui.Workspace.get_window("C-arm Sensor")
        if self._window is not None and target is not None:
            self._window.dock_in(target, ui.DockPosition.BOTTOM, 0.48)

    def apply(self):
        try:
            self.settings.queue({key: model.as_int for key, model in self.models.items()})
        except (ValueError, TypeError) as error:
            self.settings.status = str(error)
        self.update()

    def reload(self):
        if not self.settings.live():
            return
        for key, value in self.settings.values().items():
            self.models[key].set_value(value)

    def update(self):
        # Kit refreshes this panel while the environment stops, rebuilds and closes; the solver
        # readout and the active values keep what they showed until the solver is bound again.
        if self.settings.live():
            if self._revision != self.settings.revision:
                self.reload()
                self._revision = self.settings.revision
            self._readout.text = self.settings.readout()
        self._timing.text = self.settings.timing.readout()
        self._status.text = self.settings.status

    def on_scene_reset(self):
        # Episode resets keep drafts; successful applies reload through the revision in update().
        pass

    def close(self):
        self._dock_task.cancel()
        if self._window is not None:
            self._window.visible = False
            self._window = None
