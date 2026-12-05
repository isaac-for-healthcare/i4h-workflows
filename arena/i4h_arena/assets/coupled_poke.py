# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""USD drawing geometry for the numerical tissue; never participates in physics."""

import numpy as np
from pxr import Gf, UsdGeom, UsdLux, Vt


class PokeDisplay:
    def __init__(self, env):
        self.env = env
        self.meshes = []
        body = env.i4h.scene.body(env.physical.body)
        stage = env.sim.stage
        for world in range(env.num_envs):
            root = f"/World/CoupledPokeDisplay/Env_{world}"
            tris = body.tet.tris[body.variant_of_env[world]]
            tris = tris[(tris >= 0).all(axis=1)]
            self.meshes.append(self.mesh(stage, root + "/Tissue", tris, (0.42, 0.055, 0.04)))
            rotation = env.rotation.cpu().numpy()
            shift = (env.translation + env.scene.env_origins[world]).cpu().numpy()
            for index, static in enumerate(env.i4h.scene.static_meshes):
                mesh = self.mesh(stage, root + f"/Static_{index}", static.indices.reshape(-1, 3), (0.65, 0.4, 0.35))
                mesh.GetPointsAttr().Set(
                    Vt.Vec3fArray.FromNumpy((static.points @ rotation.T + shift).astype(np.float32))
                )
        light = UsdLux.DomeLight.Define(stage, "/World/CoupledPokeDisplay/Light")
        light.CreateIntensityAttr(1000.0)
        self.update()

    @staticmethod
    def mesh(stage, path, triangles, color):
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreateFaceVertexCountsAttr(np.full(len(triangles), 3))
        mesh.CreateFaceVertexIndicesAttr(triangles.reshape(-1))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        return mesh

    def update(self):
        points = self.env.world_points().detach().cpu().numpy()
        for mesh, vertices in zip(self.meshes, points, strict=True):
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices))
