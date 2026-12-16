# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Viewport-only finishes for the dVRK instruments and their moving tips."""

import numpy as np
from pxr import Sdf, UsdGeom, UsdShade, Vt


def smooth_shaft(mesh):
    """Use radial corner normals on the long barrel, preserving the cap and bevel."""
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    corners = np.asarray(mesh.GetPointsAttr().Get())[indices]
    normals = np.array(mesh.GetNormalsAttr().Get(), copy=True)
    if mesh.GetNormalsInterpolation() != UsdGeom.Tokens.faceVarying or normals.shape != corners.shape:
        return
    side = np.abs(normals[:, 2]) < 0.1
    if not side.any():
        return
    # The published cylinder has separate vertices on each facet and a slight tilt.
    for ring in (corners[:, 2] < corners[:, 2].mean(), corners[:, 2] >= corners[:, 2].mean()):
        mask = side & ring
        if not mask.any():
            continue
        xy = corners[mask, :2]
        radial = xy - (xy.min(axis=0) + xy.max(axis=0)) / 2
        normals[mask, :2] = radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-8)
    mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals))


def apply_instrument_steel(view, arms):
    stage = view.usd_stage
    material = UsdShade.Material.Define(stage, view.root + "/Steel")
    shader = UsdShade.Shader.Define(stage, view.root + "/Steel/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((0.43, 0.46, 0.49))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.23)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    def bind(prim):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants)

    # The dynamic jaws and hook have per-piece bindings from KitGeometry.
    bind(stage.GetPrimAtPath(view.root + "/tools"))
    for arm in arms:
        for link in ("main_insertion_link_3", "tool_roll_link", "tool_pitch_link", "tool_yaw_link"):
            visuals = stage.GetPrimAtPath(f"/World/envs/env_0/PSM_{arm}/psm_{link}/visuals_xform")
            if not visuals:
                continue
            bind(visuals)
            if link == "main_insertion_link_3":
                shaft = UsdGeom.Mesh(visuals.GetChild("visuals"))
                if shaft:
                    smooth_shaft(shaft)
