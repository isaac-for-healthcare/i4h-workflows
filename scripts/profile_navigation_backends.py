#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure matched navigation phases without imposing a new performance gate."""

import argparse
import json
import os
import sys
import time
import traceback
from contextlib import suppress
from pathlib import Path


def numerical_iteration_counts(case):
    """Read effective counts from the built solver case, not the unmodified rod spec."""
    counts = dict(
        contact_coupling_iterations=case["sim"]["iterations"],
        vessel_sweeps=None,
        vessel_pre_sweeps=None,
        containment_passes=None,
    )
    for system in case["systems"]:
        if system["type"] == "rod_pbd" and system["body"] == "lumen":
            counts["vessel_sweeps"] = system["sweeps"]
            counts["vessel_pre_sweeps"] = system["pre_sweeps"]
        elif system["type"] == "graph_containment" and system["body"] == "catheter":
            counts["containment_passes"] = system["iterations"]
    return counts


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--backend", choices=("numerical", "legacy"), required=True)
    parser.add_argument("--workflow", default="endoluminal_navigation")
    parser.add_argument("--worlds", type=int, choices=(1, 4, 8, 16, 64), default=1)
    parser.add_argument("--patient-twin", action="append")
    parser.add_argument(
        "--fluoro-device",
        choices=("auto", "cuda", "vulkan"),
        default="auto",
        help="Slang device for patient-twin runs, resolved as run.sh does (default: auto)",
    )
    parser.add_argument(
        "--fluoro-resolution", type=int, metavar="PIXELS", help="Square detector edge (default: the scene's)"
    )
    parser.add_argument("--visible", action="store_true")
    parser.add_argument("--nsys-range", action="store_true", help="Capture measured steps with NVTX phases.")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--instrument-phases", action="store_true", help="Diagnostic synchronizing timers; changes overlap."
    )
    parser.add_argument("--fluoro-hardware-sampling", action="store_true")
    parser.add_argument("--no-fluoro-dsa", action="store_true")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.backend == "legacy"
        and not (args.repo_root / "arena/i4h_arena/medical/newton_catheter_physics.py").is_file()
    ):
        parser.error("legacy benchmarks require a compatible older checkout; select it with --repo-root")
    if args.steps < 1 or args.warmup < 0:
        parser.error("steps must be positive and warmup nonnegative")
    if args.patient_twin and len(args.patient_twin) not in (1, args.worlds):
        parser.error("patient-twin must be given once or once per environment")
    if args.patient_twin and len(args.patient_twin) == 1:
        args.patient_twin = args.patient_twin[0]
    os.environ["I4H_WORKFLOWS"] = str(args.repo_root.resolve())
    sys.path.insert(0, str(args.repo_root.resolve() / "scripts"))
    started = time.perf_counter()
    from qualify_navigation_native import source_revisions
    from run_workflow import DL_DENOISER_OFF, _needs_dl_denoiser_off

    if args.fluoro_resolution is not None and args.fluoro_resolution <= 0:
        parser.error(f"--fluoro-resolution takes a positive pixel count, not {args.fluoro_resolution}")
    fluoro_device = None
    if args.patient_twin:
        from native_fluoro_bootstrap import resolve_device

        fluoro_device = resolve_device(args.fluoro_device)

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaaclab.app import AppLauncher

    cli = argparse.Namespace(
        num_envs=args.worlds,
        seed=42,
        headless=not args.visible,
        visualizer="kit" if args.visible else "none",
        device="cuda:0",
        enable_cameras=True,
        presets="newton",
        no_cameras=False,
        solve_relations=False,
        catheter_backend=args.backend,
        patient_twin=args.patient_twin,
        fluoro_backend=None,
        fluoro_device=fluoro_device,
        fluoro_resolution=args.fluoro_resolution,
        fluoro_hardware_sampling=args.fluoro_hardware_sampling,
        fluoro_dsa=not args.no_fluoro_dsa,
        episode_steps=600,
    )
    if _needs_dl_denoiser_off():
        cli.kit_args = DL_DENOISER_OFF
    app = AppLauncher(cli).app
    app_startup_s = time.perf_counter() - started
    import gymnasium as gym
    import torch
    import warp as wp

    from i4h_arena.medical.fluoroscopy_sources import bind_fluoroscopy_sources
    from i4h_arena.scenes.base import load_scene

    totals = dict(physics_s=0.0, viewport_render_s=0.0, fluoroscopy_render_s=0.0, input_s=0.0, control_loop_s=0.0)
    counts = dict.fromkeys(totals, 0)
    scene = load_scene(args.workflow, cli, register_assets=False)

    def configure(cfg):
        cfg.recorders = None
        return cfg

    completed = False
    try:
        gym_id, cfg = scene.gym_spec(config_transform=configure)
        env = gym.make(gym_id, cfg=cfg).unwrapped
        try:
            env.reset(seed=42)
            bind_fluoroscopy_sources(env)
            sensor = env.scene["fluoroscopy"]
            if not torch.isfinite(env.scene["catheter"].data.positions_world_m).all():
                raise ValueError("benchmark catheter state is non-finite after reset")
            action = torch.tensor([[0.009, 0.1, 0.1, 0.1]], device=env.device).repeat(args.worlds, 1)
            environment_startup_s = time.perf_counter() - started - app_startup_s
            warmup_started = time.perf_counter()
            print(f"profile: warming up {args.warmup} control steps", flush=True)
            for _ in range(args.warmup):
                env.step(action)
                _ = sensor.data
            warmup_s = time.perf_counter() - warmup_started
            keyboard = None
            if args.visible:
                from i4h_arena.devices.catheter import CatheterKeyboard, CatheterKeyboardCfg

                keyboard = CatheterKeyboard(CatheterKeyboardCfg(sim_device=env.device))

            def timed(owner, name, key):
                original = getattr(owner, name)

                def call(*args, **kwargs):
                    wp.synchronize()
                    start = time.perf_counter()
                    result = original(*args, **kwargs)
                    wp.synchronize()
                    totals[key] += time.perf_counter() - start
                    counts[key] += 1
                    return result

                setattr(owner, name, call)

            if args.instrument_phases:
                timed(env.sim, "step", "physics_s")
                timed(env.sim, "render", "viewport_render_s")
                timed(sensor, "_update_buffers_impl", "fluoroscopy_render_s")

            if args.nsys_range:
                from i4h_arena.profiling import phase

                def ranged(owner, name, label):
                    original = getattr(owner, name)

                    def call(*args, **kwargs):
                        with phase(label):
                            return original(*args, **kwargs)

                    setattr(owner, name, call)

                ranged(env.sim, "step", "physics")
                ranged(env.sim, "render", "render")
                ranged(sensor, "_update_buffers_impl", "fluoroscopy")
            startup_s = time.perf_counter() - started
            samples = []
            torch.cuda.reset_peak_memory_stats()
            print("profile: measuring control steps", flush=True)
            from i4h_arena.profiling import phase, phases_enabled

            if args.nsys_range:
                torch.cuda.profiler.start()
            with torch.inference_mode(), phases_enabled(args.nsys_range):
                for index in range(args.steps):
                    wp.synchronize()
                    start = time.perf_counter()
                    input_start = time.perf_counter()
                    with phase("input"):
                        if keyboard is not None:
                            keyboard.advance()
                        else:
                            action.clone()
                    totals["input_s"] += time.perf_counter() - input_start
                    counts["input_s"] += 1
                    with phase("env.step"):
                        env.step(action)
                        _ = sensor.data
                    wp.synchronize()
                    samples.append(time.perf_counter() - start)
                    totals["control_loop_s"] += samples[-1]
                    counts["control_loop_s"] += 1
                    if (index + 1) % 5 == 0:
                        print(f"profile: {index + 1}/{args.steps} control steps", flush=True)
            if args.nsys_range:
                torch.cuda.profiler.stop()
            if not torch.isfinite(env.scene["catheter"].data.positions_world_m).all():
                raise ValueError("benchmark catheter state is non-finite after measured steps")
            if args.visible and args.instrument_phases:
                assert counts["viewport_render_s"] > 0, "visible profile did not render a viewport"
            import numpy as np

            if args.backend == "legacy":
                from i4h_arena.medical.newton_catheter_physics import require_active_handle

                spec = require_active_handle().spec
            else:
                spec = env.cfg.navigation_rod_spec
            spec_settings = {
                name: getattr(spec, name)
                for name in (
                    "num_segments",
                    "radius_m",
                    "length_m",
                    "contact_coupling_iterations",
                    "vessel_sweeps",
                    "vessel_pre_sweeps",
                    "containment_passes",
                    "tip_length_m",
                    "track_free_distal_length_m",
                    "proximal_feed_span_m",
                    "solver_overrides",
                )
            }
            result = dict(
                requested_spec_settings=spec_settings,
                iteration_environment_overrides={
                    key: os.environ[key]
                    for key in (
                        "I4H_CATHETER_CONTACT_ITERATIONS",
                        "I4H_CATHETER_VESSEL_SWEEPS",
                        "I4H_CATHETER_VESSEL_PRE_SWEEPS",
                        "I4H_CATHETER_CONTAINMENT_PASSES",
                    )
                    if key in os.environ
                },
                startup_and_warmup_s=startup_s,
                app_startup_s=app_startup_s,
                environment_startup_s=environment_startup_s,
                warmup_s=warmup_s,
                compilation_timing=(
                    "Module build/load timings are retained in stdout; "
                    "shader compilation is included in startup/warmup."
                ),
                nsys_range=args.nsys_range,
                warmup=args.warmup,
                steps=args.steps,
                instrumented_phases=args.instrument_phases,
                median_ms=float(np.median(samples)) * 1000,
                p95_ms=float(np.percentile(samples, 95)) * 1000,
                env_steps_per_s=args.worlds * len(samples) / sum(samples),
                samples_ms=[sample * 1000 for sample in samples],
                peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
                gpu=torch.cuda.get_device_name(),
                fluoro_hardware_sampling=args.fluoro_hardware_sampling,
                fluoro_dsa=not args.no_fluoro_dsa,
                visible=args.visible,
                active_visualizers=[type(item).__name__ for item in env.sim.visualizers],
                backend=args.backend,
                worlds=args.worlds,
                workflow=args.workflow,
                patient=args.patient_twin,
                fluoro_device=fluoro_device,
                fluoro_resolution=args.fluoro_resolution,
                numerical_iterations=(
                    numerical_iteration_counts(env.cfg.sim.physics.solver_cfg.case)
                    if args.backend == "numerical"
                    else None
                ),
                control_hz=30,
                physics_hz=120,
                decimation=4,
                totals=totals,
                counts=counts,
                mean_ms={key: 1000 * value / counts[key] for key, value in totals.items() if counts[key]},
                input_measurement="keyboard polling" if keyboard else "scripted tensor clone",
                acceptance_threshold=None,
                **source_revisions(__file__),
            )
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            completed = True
            del keyboard
        finally:
            env.close()
    except BaseException as error:
        # Kit shutdown may terminate the interpreter before an exception reaches
        # its caller. Persist it first; consumers must require a complete result.
        args.output.with_suffix(".failure.json").write_text(
            json.dumps({"error": str(error), "traceback": traceback.format_exc()}, indent=2) + "\n"
        )
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        with suppress(SystemExit):
            app.close(exit_code=0 if completed else 1)


if __name__ == "__main__":
    main()
