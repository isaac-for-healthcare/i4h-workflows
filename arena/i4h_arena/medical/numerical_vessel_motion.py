# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Patient-indexed live wall displacement and independent contrast transport."""

import copy
import logging

import numpy as np
import torch
from scipy.spatial import cKDTree

from .patient_volume import PatientVolume
from .vessel_motion import _MATCH_TOLERANCE_M, ContrastRun, VesselMotion


class PatientMotions:
    def __init__(self, groups):
        self.groups = groups

    def take(self, ids):
        return self.groups[tuple(map(int, ids))]


class NumericalVesselMotion:
    def __init__(self, env, sensor, dt_s):
        self.env, self.sensor = env, sensor
        self.component = env.i4h
        body = self.component.scene.body("lumen")
        spec = env.cfg.navigation_rod_spec
        groups = sensor.patient_groups or [(sensor.patient_twin, np.arange(env.num_envs))]
        self.groups, self.transports = [], [None] * env.num_envs
        self.node_capacity = max(len(twin.centerline().points_mm) for twin, _ in groups)
        self.node_capacity = max(self.node_capacity, spec.contrast_padding or 0)
        self.concentration = np.zeros((env.num_envs, self.node_capacity), np.float64)
        self.times = np.zeros((env.num_envs, 1), np.float64)
        for twin, ids in groups:
            volume = PatientVolume.load(twin, hu_to_mu_preset=sensor.cfg.hu_to_mu_preset)
            template = ContrastRun(volume, dt_s=dt_s)
            points = twin.patient_mm_to_world(twin.centerline().points_mm)
            matches, valid = [], []
            for world in ids:
                variant = int(body.variant_of_env[world])
                edges = body.tree.edges[variant]
                nodes = np.unique(edges[edges[:, 0] != edges[:, 1]])
                distance, nearest = cKDTree(body.tree.positions[variant, nodes]).query(points)
                matches.append(nodes[nearest])
                valid.append(distance <= _MATCH_TOLERANCE_M)
                if not valid[-1].all():
                    logging.getLogger(__name__).warning(
                        "patient %s: %d unreachable centerline nodes retain their rest rendering",
                        twin.source,
                        int(np.count_nonzero(~valid[-1])),
                    )
                run = copy.copy(template)
                run._transport = copy.deepcopy(template._transport)
                count = len(run._transport._concentration)
                run._transport._concentration = self.concentration[world, :count]
                self.transports[world] = run
            self.groups.append((np.asarray(ids), np.asarray(matches), np.asarray(valid), len(points)))
        self.rest = torch.as_tensor(body.tree.positions[body.variant_of_env], device=env.device).clone()

    def continuation_arrays(self):
        return {"vessel_concentration": self.concentration, "vessel_time": self.times}

    def reset(self, ids):
        self.concentration[ids] = 0
        self.times[ids] = 0

    def snapshot(self, num_envs):
        return self.snapshot_selected(num_envs, np.ones(num_envs, dtype=bool))

    def snapshot_selected(self, num_envs, env_mask):
        if num_envs != self.env.num_envs:
            raise ValueError("vessel motion batch differs from numerical component")
        self.component.sync_views()
        live = self.component.positions("lumen").view(num_envs, -1, 3)
        delta = live - self.rest
        tips = self.env.scene["catheter"].snapshot(num_envs).positions_world_m[:, -1]
        if isinstance(tips, torch.Tensor):
            tips = tips.detach().cpu().numpy()
        for world in np.flatnonzero(env_mask):
            run = self.transports[world]
            count = len(run._transport._concentration)
            # Transport replaces its allocation each substep. Rebind restored
            # history before advancing, then retain the float64 result.
            run._transport._concentration = self.concentration[world, :count]
            run._transport._time_s = float(self.times[world, 0])
            run.advance(tips[world : world + 1])
            self.concentration[world, :count] = run._transport._concentration
            self.times[world, 0] = run._transport.time_s
        result = {}
        for ids, matches, valid, count in self.groups:
            rows = torch.as_tensor(ids, device=live.device)[:, None]
            nodes = torch.as_tensor(matches, device=live.device)
            displacement = delta[rows, nodes]
            displacement = torch.where(torch.as_tensor(valid, device=live.device)[..., None], displacement, 0)
            result[tuple(map(int, ids))] = VesselMotion(displacement, self.concentration[ids, :count])
        return PatientMotions(result) if self.sensor.patient_groups else next(iter(result.values()))
