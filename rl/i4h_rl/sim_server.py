# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serve a profile-selected Workflow Scene to an isolated RL worker."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import traceback
from multiprocessing.connection import Listener
from pathlib import Path

from i4h_common.catheter_backend import backend_argument
from i4h_rl.artifacts import scene_patient_twin
from i4h_rl.profile import CATHETER_BACKENDS
from i4h_rl.sim_bridge import bridge_authkey, to_numpy_tree

#: Isaac Sim starts with its DL denoiser (DLSS Ray Reconstruction) on. NGX cannot create
#: that feature on compute capability 10.x GPUs (B200, DGX Station GB300) with drivers
#: before R615 (NVBug 6938872), every frame's render then fails and the RTX cameras stay
#: black (NVBug 7176728). The same launch-time switch as ``scripts/run_workflow.py``
#: (``DL_DENOISER_OFF``), repeated here because this process starts Kit itself and the
#: launcher's constants are not importable from the RL environment.
DL_DENOISER_OFF = "--/rtx-transient/dldenoiser/enabled=false"
#: Compute capability majors whose GPUs cannot create the DL denoiser (NVBug 6938872).
NO_DL_DENOISER_MAJORS = ("10",)


def _gpu_compute_capabilities() -> list[str]:
    """Compute capability of every GPU ``nvidia-smi`` lists, e.g. ``["10.3"]``; none without it."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def _needs_dl_denoiser_off() -> bool:
    """Whether a GPU here cannot create the DL denoiser. Kit renders on every GPU it sees, so any one counts."""
    return any(cap.split(".", 1)[0] in NO_DL_DENOISER_MAJORS for cap in _gpu_compute_capabilities())


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--ready-file", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--max-episode-steps", type=int, required=True)
    parser.add_argument("--env-spacing", type=float, required=True)
    parser.add_argument("--presets", required=True)
    parser.add_argument("--enable-cameras", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--patient-twin", action="append", default=None)
    parser.add_argument("--fluoro-backend", choices=("synthetic", "slang"), default=None)
    parser.add_argument("--fluoro-device", choices=("cuda", "vulkan"), default="vulkan")
    parser.add_argument("--fluoro-resolution", type=int, default=None)
    parser.add_argument("--fluoro-hardware-sampling", action="store_true", default=False)
    parser.add_argument("--catheter-backend", choices=CATHETER_BACKENDS, type=backend_argument, default=None)
    parser.add_argument(
        "--hu-to-mu",
        choices=("interventional", "linear"),
        default=None,
        help="HU-to-attenuation preset for patient twins (default: interventional)",
    )
    return parser


def _scene_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        mode=None,
        num_envs=args.num_envs,
        env_spacing=args.env_spacing,
        solve_relations=True,
        mimic=False,
        presets=args.presets,
        device="cuda:0",
        disable_fabric=False,
        episode_steps=args.max_episode_steps,
        no_cameras=not args.enable_cameras,
        enable_cameras=args.enable_cameras,
        # Set unconditionally, and not only for the scenes that read them. A
        # Scene reads these straight off the namespace, so a scene that grows a
        # patient-specific sensor would fail here on a missing attribute rather
        # than fall back. ``fluoro_backend=None`` lets the scene pick: Slang
        # when a twin is present, synthetic otherwise. ``hu_to_mu=None`` keeps
        # the sensor's default attenuation preset.
        patient_twin=scene_patient_twin(args.patient_twin),
        fluoro_backend=args.fluoro_backend,
        fluoro_device=args.fluoro_device,
        fluoro_resolution=args.fluoro_resolution,
        fluoro_hardware_sampling=args.fluoro_hardware_sampling,
        # The policy reads only the plain fluoroscopy image, so the second (DSA) march
        # and the guidance strokes would only feed outputs nothing here reads.
        fluoro_dsa=False,
        fluoro_guidance=False,
        vessel_contrast=False,
        hu_to_mu=args.hu_to_mu,
        catheter_backend=args.catheter_backend,
    )


def _drop_time_out(env_cfg) -> None:
    """Leave ending an episode on length to RLinf, which caps it at ``--max-episode-steps``.

    Isaac Lab resets a timed-out environment inside ``step`` and only then
    computes observations, so its time-out hands RLinf the next episode's
    reset observation on the step RLinf truncates. RLinf resets at the top of
    every rollout epoch (or itself, under ``auto_reset``), so that reset is
    also redundant. Terminations that are not about length stay.
    """
    terminations = getattr(env_cfg, "terminations", None)
    if terminations is not None and hasattr(terminations, "time_out"):
        terminations.time_out = None


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.fluoro_device == "cuda":
        from i4h_arena.medical.slang_cuda import prepare_slang_for_kit

        prepare_slang_for_kit(args.fluoro_device)
    from isaaclab.app import AppLauncher

    launch_kwargs = {"headless": True, "enable_cameras": args.enable_cameras}
    if _needs_dl_denoiser_off():
        launch_kwargs["kit_args"] = DL_DENOISER_OFF
    sim_app = AppLauncher(**launch_kwargs).app
    env = None
    listener = None
    try:
        import gymnasium as gym
        import torch

        from i4h_arena.scenes.base import load_scene

        scene_args = _scene_args(args)
        scene = load_scene(args.scene, scene_args)
        scene.configure_args(scene_args)
        gym_id, env_cfg = scene.gym_spec()
        env_cfg.scene.num_envs = args.num_envs
        # RL rollouts already collect their observations. Embodiment recorders
        # otherwise export every reset (including camera frames) to /tmp.
        env_cfg.recorders = None
        _drop_time_out(env_cfg)
        render_mode = "rgb_array" if args.enable_cameras else None
        env = gym.make(gym_id, cfg=env_cfg, render_mode=render_mode).unwrapped

        args.socket.parent.mkdir(parents=True, exist_ok=True)
        args.socket.unlink(missing_ok=True)
        listener = Listener(str(args.socket), family="AF_UNIX", authkey=bridge_authkey())
        args.ready_file.write_text("ready\n", encoding="utf-8")
        connection = listener.accept()
        try:
            while True:
                command, payload = connection.recv()
                try:
                    if command == "reset":
                        env_ids = payload["env_ids"]
                        if env_ids is not None:
                            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
                        response = env.reset(seed=payload["seed"], env_ids=env_ids)
                    elif command == "step":
                        actions = torch.as_tensor(payload, dtype=torch.float32, device=env.device)
                        response = env.step(actions)
                    elif command == "close":
                        connection.send(("ok", None))
                        break
                    else:
                        raise ValueError(f"unknown simulator command: {command}")
                    connection.send(("ok", to_numpy_tree(response)))
                except Exception:
                    connection.send(("error", traceback.format_exc()))
        finally:
            connection.close()
    except BaseException:
        # Leave Kit open: closing it ends the process before the exception is reported.
        _remove_bridge(args, listener)
        raise
    _remove_bridge(args, listener)
    if env is not None:
        env.close()
    sim_app.close()
    return 0


def _remove_bridge(args: argparse.Namespace, listener: Listener | None) -> None:
    args.ready_file.unlink(missing_ok=True)
    if listener is not None:
        listener.close()
    args.socket.unlink(missing_ok=True)


def _serve(argv: list[str] | None = None) -> int:
    try:
        return main(argv)
    except Exception:
        # The physics backend's atexit handler exits 0, so the RLinf launcher would see only
        # "exited before becoming ready (exit=0)". Report and exit before it can run.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


if __name__ == "__main__":
    raise SystemExit(_serve())
