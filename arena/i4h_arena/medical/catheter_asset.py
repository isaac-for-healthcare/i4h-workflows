# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Catheter markers, virtual joints and diagnostics over a solver-owned state."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import warp as wp
from isaaclab.sensors import SensorBaseCfg
from isaaclab.sensors.sensor_base import SensorBase
from isaaclab.utils.configclass import configclass

from i4h_common.types import JointState

from .catheter_diagnostics import InsertionSample, insertion_report

# The narrowest lumen on the routes we drive is about 3 mm in radius. A marker
# wider than that cannot be drawn inside the vessel at all, so it reads as wall
# perforation exactly where the anatomy is tight -- which is where the question
# of containment is live and where the render most needs to be trusted. Keep the
# inflation that makes a sub-millimetre wire visible, cap it under the lumen.
_SHAFT_MARKER_CAP_M = 0.0015
_TIP_MARKER_CAP_M = 0.003


_LOGGER = logging.getLogger(__name__)


PROBE_ENV_VAR = "I4H_CATHETER_PROBE"

INSERTION_LOG_ENV_VAR = "I4H_CATHETER_INSERTION"


def insertion_log_seconds(environ: Any = None) -> float:
    """Seconds between insertion reports, from ``I4H_CATHETER_INSERTION``.

    Off by default. The roller drive's ``I4H_CATHETER_FEED`` answers the same
    question for the arm-borne scene, but that drive belongs to
    :class:`~i4h_arena.medical.catheter_drive.FlangeMountedIntroducer` and is
    never constructed here, so a plain catheter scene had no way to ask it.

    What it separates: a commanded rate the drive did deliver to the root, and a
    tip that did not move anyway. Those look identical on the fluoroscopy view
    and on the tip-distance readout, and they have different causes -- the first
    is an input or clamping question, the second means the insertion went into
    the shaft as arc length instead of into tip travel. ``arc_excess_mm`` on the
    containment probe is where that missing travel shows up.
    """
    raw = (environ if environ is not None else os.environ).get(INSERTION_LOG_ENV_VAR, "")
    try:
        interval = float(str(raw).strip())
    except ValueError:
        return 0.0
    return interval if interval > 0.0 else 0.0


def axial_rate(
    displacement_m: np.ndarray,
    tangent_m: np.ndarray,
    elapsed_s: float,
) -> float:
    """Signed speed along ``tangent_m``, in metres per second.

    Signed and projected rather than a plain distance, because the question is
    whether the end went forward or came back. A magnitude reports a retreating
    tip as movement, which is the one reading that would hide the problem this
    log exists to find. A degenerate tangent gives ``0.0``, since a direction
    that does not exist cannot order a sign.
    """
    if not elapsed_s > 0.0:
        raise ValueError(f"elapsed_s must be positive, got {elapsed_s}")
    tangent = np.asarray(tangent_m, dtype=np.float64)
    norm = float(np.linalg.norm(tangent))
    if not norm > 0.0:
        return 0.0
    along = float(np.dot(np.asarray(displacement_m, dtype=np.float64), tangent / norm))
    return along / float(elapsed_s)


def probe_interval(environ: Any = None) -> int:
    """Steps between containment reports, from ``I4H_CATHETER_PROBE``.

    Zero when unset or unreadable, because a malformed diagnostic setting should
    not take a simulator run down with it.

    Read once when the asset is built rather than per frame: unset is the common
    case and it reaches this through a raised ``ValueError``, which is not
    something to pay for on every step of a recording.
    """
    raw = (environ if environ is not None else os.environ).get(PROBE_ENV_VAR, "")
    try:
        interval = int(raw)
    except (TypeError, ValueError):
        return 0
    return interval if interval > 0 else 0


def marker_radius_m(radius_m: float, *, inflation: float, cap_m: float) -> float:
    """Marker radius: inflated for legibility, then capped below the lumen.

    Never below the tool's own radius, so a thick catheter is not drawn thinner
    than it really is.
    """
    if not radius_m > 0.0:
        raise ValueError(f"radius_m must be positive, got {radius_m}")
    if not inflation >= 1.0:
        raise ValueError(f"inflation must be at least 1, got {inflation}")
    return max(float(radius_m), min(inflation * float(radius_m), float(cap_m)))


@dataclass(slots=True)
class CatheterAssetData:
    """Runtime state surfaced to Arena adapters and diagnostics."""

    positions_world_m: torch.Tensor | None = None
    insertion_m: torch.Tensor | None = None
    rotation_rad: torch.Tensor | None = None
    command: torch.Tensor | None = None


class CatheterAsset(SensorBase):
    """Solver-independent catheter markers and recordable virtual joints."""

    cfg: CatheterAssetCfg

    def __init__(self, cfg: CatheterAssetCfg):
        self._data = CatheterAssetData()
        self._marker: Any = None
        # Last commanded tip shape, for the recorded state. ``None`` until a
        # steer arrives, which reads as an unbent tip.
        self._tip_bend_rad: torch.Tensor | None = None
        self._probe_step = 0
        self._last_probe_step = -1
        self._probe_every = probe_interval()
        # Where the root and tip were at the last insertion report, so a rate
        # spans the whole reporting interval rather than one control step.
        self._insertion_mark: InsertionSample | None = None
        self._simulation_s = 0.0
        super().__init__(cfg)

    @property
    def data(self) -> CatheterAssetData:
        self._refresh_positions()
        return self._data

    def _log_insertion(self) -> None:
        """Report integrated feed and endpoint progress per simulation second."""
        interval = insertion_log_seconds()
        if interval <= 0.0:
            return
        now = time.monotonic()
        previous = self._insertion_mark
        # Checked before touching the particles: reading them is a device copy
        # that would otherwise land on every control step to serve a line
        # printed once a second.
        if previous is not None and now - previous.wall_s < interval:
            return
        positions = self.data.positions_world_m
        if positions is None or positions.shape[1] < 2:
            return
        sample = InsertionSample(
            self._simulation_s,
            now,
            float(self._data.insertion_m[0].detach().cpu()),
            positions[0].detach().cpu().numpy().astype(np.float64),
        )
        self._insertion_mark = sample
        if previous is None:
            return
        if sample.simulation_s <= previous.simulation_s:
            return
        route = self.cfg.rod_spec.env_paths_world_m()[0]
        report = insertion_report(previous, sample, route)
        _LOGGER.info(
            "catheter insertion (sim time): commanded=%+.2f mm/s root=%+.2f mm/s "
            "tip_%s=%+.2f mm/s; travel command/root/tip=%+.3f/%+.3f/%+.3f mm; "
            "sim=%.3f s wall=%.3f s real_time_factor=%.3f",
            1000.0 * report["commanded_mps"],
            1000.0 * report["root_mps"],
            "route" if route is not None else "axial",
            1000.0 * report["tip_mps"],
            1000.0 * report["commanded_m"],
            1000.0 * report["root_m"],
            1000.0 * report["tip_m"],
            report["simulation_s"],
            report["wall_s"],
            report["real_time_factor"],
        )

    def _record_spent(self, command: torch.Tensor, dt: float) -> None:
        """Integrate the spent feed into the recorded virtual joints."""
        assert self._data.insertion_m is not None
        assert self._data.rotation_rad is not None
        assert self._data.command is not None
        self._data.insertion_m.add_(command[:, 0] * float(dt))
        self._data.rotation_rad.add_(command[:, 1] * float(dt))
        self._data.command.copy_(command)
        self._simulation_s += float(dt)
        self._probe_step += 1

    def joint_positions(self) -> torch.Tensor:
        """:meth:`joint_state`'s positions as ``(N, 3)`` float32 on the device, read without a host copy."""
        if self._data.insertion_m is None or self._data.rotation_rad is None or self._data.command is None:
            return torch.zeros((self._num_envs, 3), dtype=torch.float32, device=self._device)
        bend = self._tip_bend_rad
        if bend is None:
            bend = torch.zeros_like(self._data.insertion_m)
        positions = torch.stack((self._data.insertion_m, self._data.rotation_rad, bend.reshape(-1)), dim=-1)
        return positions.detach().to(torch.float32)

    def joint_state(self) -> JointState:
        """Represent proximal insertion/rotation as recordable virtual joints."""
        names = ("insertion_m", "rotation_rad", "tip_bend_rad")
        if self._data.insertion_m is None or self._data.rotation_rad is None or self._data.command is None:
            zeros = np.zeros((self._num_envs, 3), dtype=np.float32)
            return JointState(pos=zeros, vel=zeros.copy(), names=names)
        pos = self.joint_positions().cpu().numpy()
        # The bend is commanded as a shape rather than a rate, so it has no
        # velocity of its own on this channel; differencing ``pos`` recovers one.
        rates = self._data.command.detach().cpu().numpy()
        vel = np.zeros_like(pos)
        vel[:, : rates.shape[1]] = rates
        return JointState(
            pos=pos.astype(np.float32, copy=False),
            vel=vel.astype(np.float32, copy=False),
            names=names,
        )

    def reset(self, env_ids=None, env_mask: wp.array | None = None) -> None:
        """Restore the listed environments without rebuilding the solver."""
        super().reset(env_ids=env_ids, env_mask=env_mask)
        if not self.is_initialized:
            return
        self._zero_bookkeeping(env_ids)
        self._refresh_positions()

    def _initialize_impl(self) -> None:
        super()._initialize_impl()
        self._data.insertion_m = torch.zeros(self._num_envs, device=self._device, dtype=torch.float32)
        self._data.rotation_rad = torch.zeros(self._num_envs, device=self._device, dtype=torch.float32)
        self._data.command = torch.zeros((self._num_envs, 2), device=self._device, dtype=torch.float32)
        self._refresh_positions()

    def _update_buffers_impl(self, env_mask: wp.array) -> None:
        del env_mask
        self._refresh_positions()

    def _zero_bookkeeping(self, env_ids) -> None:
        # Dropped unconditionally: the wire teleports back to its start on a
        # reset, so differencing across one would report that jump as a feed
        # rate. Losing a single reporting interval is the cheaper error.
        self._insertion_mark = None
        self._last_probe_step = -1
        if self._data.insertion_m is None or self._data.rotation_rad is None or self._data.command is None:
            return
        if env_ids is None:
            self._data.insertion_m.zero_()
            self._data.rotation_rad.zero_()
            self._data.command.zero_()
            if self._tip_bend_rad is not None:
                self._tip_bend_rad = None
            return
        self._data.insertion_m[env_ids] = 0.0
        self._data.rotation_rad[env_ids] = 0.0
        self._data.command[env_ids] = 0.0
        if self._tip_bend_rad is not None:
            # The action term owns the angle and clears its own copy on reset;
            # this is the recorded mirror, cleared for the same envs.
            self._tip_bend_rad[env_ids] = 0.0

    def _log_probe(self) -> None:
        """Report containment and chord spread, when the probe is switched on.

        Off by default: the report brings particles to the host, which is a sync
        the hot path should not pay for a diagnostic nobody asked for.
        """
        if self._probe_every <= 0 or self._probe_step == 0 or self._probe_step == self._last_probe_step:
            return
        if self._probe_step % self._probe_every:
            return
        self._refresh_positions()
        if self._data.positions_world_m is None:
            return
        self._last_probe_step = self._probe_step
        report = self.report_containment(
            self._data.positions_world_m.reshape(self._num_envs, -1, 3)[0].detach().cpu().numpy()
        )
        if report is None:
            return
        live = ""
        if "live_worst_penetration_mm" in report:
            live = (
                f"  live surface gap {report['live_worst_penetration_mm']:+.3f} mm "
                f"outside {report['live_samples_outside']}/{report['num_live_samples']} samples"
            )
        print(
            f"[catheter probe] step {self._probe_step} sim {self._simulation_s:.3f} s  "
            f"worst penetration {report['worst_penetration_mm']:+.2f} mm  "
            f"outside {report['particles_outside']}/{report['num_particles']}  "
            f"chords {report['chord_min_pct']:.0f}-{report['chord_max_pct']:.0f}%  "
            f"arc {report['arc_length_mm']:.1f}/{report['rest_length_mm']:.1f} mm "
            f"({report['arc_excess_mm']:+.1f})  "
            f"bend R {report['min_bend_radius_mm']:.1f} mm "
            f"@{report['min_bend_radius_node']}/{report['num_particles'] - 1}  "
            f"kinked {report['kinked_nodes']}/{report['num_bend_nodes']} "
            f"@{report['first_kinked_node']}-{report['last_kinked_node']} "
            f"p05 {report['bend_radius_p05_mm']:.0f} mm"
            f"{live}",
            flush=True,
        )

    def _set_debug_vis_impl(self, debug_vis: bool) -> None:
        if self._marker is None and debug_vis:
            import isaaclab.sim as sim_utils
            from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

            self._marker = VisualizationMarkers(
                VisualizationMarkersCfg(
                    prim_path="/Visuals/FluoroscopyCatheter",
                    markers={
                        "shaft": sim_utils.SphereCfg(
                            radius=marker_radius_m(self.cfg.radius_m, inflation=3.0, cap_m=_SHAFT_MARKER_CAP_M),
                            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.85, 0.95)),
                        ),
                        "tip": sim_utils.SphereCfg(
                            radius=marker_radius_m(self.cfg.radius_m, inflation=6.0, cap_m=_TIP_MARKER_CAP_M),
                            visual_material=sim_utils.PreviewSurfaceCfg(
                                diffuse_color=(0.20, 1.0, 0.12),
                                emissive_color=(0.04, 0.55, 0.02),
                            ),
                        ),
                    },
                )
            )
        if self._marker is not None:
            self._marker.set_visibility(debug_vis)

    def _debug_vis_callback(self, event: Any) -> None:
        del event
        if self._marker is not None and self._data.positions_world_m is not None:
            translations = self._data.positions_world_m.reshape(-1, 3)
            marker_indices = torch.zeros(translations.shape[0], dtype=torch.int32, device=translations.device)
            # Mark each environment's distal end so the tip stays identifiable
            # when several catheters are on screen at once.
            num_points = self._data.positions_world_m.shape[1]
            if num_points:
                marker_indices[num_points - 1 :: num_points] = 1
            self._marker.visualize(translations=translations, marker_indices=marker_indices)


@configclass
class CatheterAssetCfg(SensorBaseCfg):
    """Configuration for the catheter scene entity.

    Rod geometry and material live on
    :class:`~i4h_arena.medical.catheter_spec.CatheterRodSpec`, since
    the physics manager owns the solver. What remains here is what this entity
    itself needs: the radius it draws and reports.
    """

    class_type: type[CatheterAsset] = CatheterAsset
    radius_m: float = 0.0005
