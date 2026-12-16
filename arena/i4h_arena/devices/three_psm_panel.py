# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kit controls for the active Isaac Lab three-PSM recording device."""

import weakref


def show_anatomy(view):
    """Frame the liver and both grasper tips in the life-size chole scene."""
    # World coordinates in metres, fitted to the Kit perspective viewport.
    # Cancel the shared viewer's pending arm overview before it publishes.
    view.camera_pending = False
    view.visualizer.set_camera_view((-0.00666, -0.26302, 0.26616), (-0.01741, 0.0, 0.24961))


class ThreePSMPanel:
    def __init__(self, device, view):
        import omni.ui as ui

        self.device = weakref.proxy(device)
        self.view = view
        self.window = ui.Window("Three PSM", width=340, height=570 if hasattr(device.cfg, "dual") else 480)
        self.window.position_x = 72
        self.window.position_y = 90
        self.window.set_visibility_changed_fn(lambda visible: None if visible else self.stop())
        with self.window.frame, ui.VStack(spacing=5):
            if hasattr(device.cfg, "dual"):
                self.mapping = ui.Label("")
                ui.Label("Manual motion or grip pauses MiniMou.")
                self.pause = ui.Button("Pause MiniMou", clicked_fn=self.toggle_pause)
            self.selection = ui.ComboBox(device.selected, "Left grasper", "Right grasper", "Diathermy hook").model
            self.selection.add_item_changed_fn(lambda model, item: self.select(model.get_item_value_model().as_int))
            for axis, name in enumerate(("X", "Y", "Z", "Roll", "Pitch", "Yaw")):
                with ui.HStack(spacing=6):
                    for sign, label in ((-1, "-"), (1, "+")):
                        ui.Button(
                            label + name,
                            mouse_pressed_fn=lambda *_, a=axis, s=sign: self.motion(a, s),
                            mouse_released_fn=lambda *_: self.stop(),
                        )
            with ui.HStack(spacing=6):
                ui.Button("Close grasper", clicked_fn=lambda: self.grip(1))
                ui.Button("Open grasper", clicked_fn=lambda: self.grip(0))
            ui.Button(
                "Hold: hook energy",
                mouse_pressed_fn=lambda *_: self.motion(7, 1),
                mouse_released_fn=lambda *_: self.stop(),
            )
            with ui.HStack():
                model = ui.SimpleBoolModel(view.one_way)
                model.add_value_changed_fn(lambda m: setattr(view, "one_way", m.as_bool))
                ui.CheckBox(model=model, width=24)
                ui.Label("One-way coupling")
            ui.Button("Stop motion", clicked_fn=self.take_control)
            ui.Button("Reset anatomy and arms", clicked_fn=self.reset)
            with ui.HStack(spacing=6):
                ui.Button("Arm overview", clicked_fn=self.overview)
                ui.Button("Anatomy close-up", clicked_fn=lambda: show_anatomy(self.view))

        self.sync()

    def overview(self):
        self.view.camera_offset, self.view.camera_pending = (0.9, -1.2, 0.7), True

    def stop(self):
        self.view.action.fill(0)

    def toggle_pause(self):
        self.device._press("SPACE")

    def take_control(self):
        self.stop()
        if hasattr(self, "pause") and not self.device.paused:
            self.toggle_pause()

    def select(self, index):
        if self.device.selected != index:
            self.stop()
            self.device.select_arm(index)

    def sync(self):
        self.stop()
        self.selection.get_item_value_model().set_value(self.device.selected)
        if hasattr(self, "pause"):
            if self.device.cfg.dual:
                left = ("left", "right")[self.device.arm_for_hand(0)]
                self.mapping.text = f"Left: {left} grasper  |  Right: dropdown"
            else:
                self.mapping.text = "MiniMou: selected arm"
            self.pause.text = "Resume MiniMou" if self.device.paused else "Pause MiniMou"

    def motion(self, axis, sign):
        if axis == 7 and self.device.selected != 2:
            return
        self.take_control()
        self.view.action[self.device.selected, axis] = sign

    def grip(self, closed):
        if self.device.selected < 2:
            self.take_control()
            self.device.grip[self.device.selected] = closed

    def reset(self):
        self.stop()
        self.device.request_reset()

    def close(self):
        self.stop()
        self.window.destroy()
