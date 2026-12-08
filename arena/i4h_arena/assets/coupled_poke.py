# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""USD drawing geometry for the numerical tissue; never participates in physics."""

import numpy as np
from pxr import Gf, Sdf, Tf, UsdGeom, UsdLux, Vt


class PokeDisplay:
    def __init__(self, env):
        from i4h_host.appearance import appearance
        from i4h_isaaclab.three_psm.kit_materials import bind_material

        self.env = env
        self.meshes = []
        body = env.i4h.scene.body(env.physical.body)
        stage = env.sim.stage
        colors = {"liver": (0.45, 0.08, 0.07), "fat": (0.95, 0.72, 0.36), "gallbladder": (0.18, 0.42, 0.16)}
        for world in range(env.num_envs):
            root = f"/World/CoupledPokeDisplay/Env_{world}"
            variant = int(body.variant_of_env[world])
            if env.physical.body == "block":
                tris = body.tet.tris[variant]
                tris = tris[(tris >= 0).all(axis=1)]
                mesh = self.mesh(stage, root + "/Tissue", tris, (0.42, 0.055, 0.04))
                self.meshes.append((world, mesh, slice(None)))
            else:
                for name, part in body.parts.items():
                    if part.tri_count == 0:
                        continue
                    start, count = part.particle_start, part.particle_count
                    tris = body.tet.tris[variant, part.tri_start : part.tri_start + part.tri_count] - start
                    path = root + "/Tissue_" + Tf.MakeValidIdentifier(name)
                    color = colors.get(name, (0.42, 0.055, 0.04))
                    mesh = self.mesh(stage, path, tris, color)
                    uv = np.asarray(body.tet.uvs[variant, start : start + count], dtype=np.float32)
                    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
                        Vt.Vec2fArray.FromNumpy(uv)
                    )
                    bind_material(stage, mesh, path, color, appearance(part))
                    self.meshes.append((world, mesh, slice(start, start + count)))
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
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(triangles)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(triangles, dtype=np.int32).reshape(-1)))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        return mesh

    def update(self):
        points = self.env.world_points().detach().cpu().numpy()
        for world, mesh, vertices in self.meshes:
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(points[world, vertices], dtype=np.float32)))
