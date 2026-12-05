#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run and stop i4h workflows: the implementation behind ``run.sh`` and ``stop.sh``.

A workflow is declared by ``workflows/<specialty>/<workflow>.yaml``: the scene it runs
and, per mode, the controller, policy server, or teleoperation device. Each mode maps
to the tool an Isaac Lab or IsaacLab-Arena user would run:

- rule-based and other controller modes, ``idle`` and ``live``: Arena's policy runner;
- ``policy`` modes: the policy stack's ``serve`` module, then Arena's policy runner
  with the client policy;
- ``teleop``: Isaac Lab's ``record_demos.py``;
- ``replay``: Isaac Lab's ``replay_demos.py``.

``run.sh show`` prints those commands without running them. Every process a run
starts is recorded under ``.run/pids.d/``, which ``stop.sh`` reads, so a stop never
reaches another session's simulator or server.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import platform
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / "workflows"
SCENE_MANIFESTS = ROOT / "arena" / "i4h_arena" / "scenes" / "manifest"
ARENA_PYTHON = ROOT / "arena" / ".venv" / "bin" / "python"
REGISTRATION_CALLBACK = "isaaclab_arena.environments.isaaclab_interop.environment_registration_callback"
PID_DIR = Path(os.environ.get("I4H_PID_DIR", ROOT / ".run" / "pids.d"))

#: Each stack's default port and the option its ``serve`` module takes a checkpoint by.
STACKS = {
    "gr00t_n15": (5555, "--model-path"),
    "gr00t_n16": (5555, "--model-path"),
    "gr00t_n17": (5555, "--model-path"),
    "openpi_pi0": (8000, "--checkpoint"),
}
#: Modes every workflow has; ``teleop`` comes from its declaration.
BUILTIN_MODES = ("idle", "live", "replay")
HOLD_POLICY = "i4h_arena.policies.hold.HoldPolicy"
#: Kit extensions a live session needs for scripts/live_scene_edit.py.
LIVE_KIT_ARGS = (
    "--enable isaacsim.code_editor.python_server --enable isaacsim.test.utils "
    "--enable isaacsim.core.rendering_manager"
)
#: Isaac Sim starts with its DL denoiser (DLSS Ray Reconstruction) on. NGX cannot create
#: that feature on compute capability 10.x GPUs (B200, DGX Station GB300) with drivers
#: before R615 (NVBug 6938872), and every frame's render then fails: the viewport and the
#: cameras stay black (NVBug 7176728). A scene's ``enable_dl_denoiser`` is applied only once
#: the environment exists, after the first frames, so the denoiser is switched off at launch.
DL_DENOISER_OFF = "--/rtx-transient/dldenoiser/enabled=false"
#: Compute capability majors whose GPUs cannot create the DL denoiser (NVBug 6938872).
NO_DL_DENOISER_MAJORS = ("10",)
#: Long enough that a live or idle session never resets under an edit.
UNBOUNDED_STEPS = "1000000000"
#: i4h_arena.profiling.DEFAULT_WARMUP_STEPS, which this launcher cannot import.
NSYS_WARMUP_STEPS = 20

#: Options of the earlier launcher whose behaviour Arena does not have, and what to do instead.
RETIRED = {
    "--attempts": "every episode runs once; ask for more with --episodes",
    "--max-attempts": "every episode runs once; ask for more with --episodes",
    "--record-failures": (
        "a policy run records every episode with its success flag; filter with i4h-dataset convert --successful-only"
    ),
    "--save-all-episodes": "a policy run records every episode with its success flag",
    "--prompt": "the policy is prompted with the environment's task description",
    "--namespace": "runs no longer share a bus; give a second run its own --port",
    "--view-sensor": "a scene opens its sensor panels itself in a visible run",
    "--no-sensor-view": "a scene opens its sensor panels itself in a visible run",
    "--python-server": "use --live",
}
#: Subcommands of the earlier launcher, and what to do instead.
RETIRED_COMMANDS = {
    "lint": (
        "a workflow is a YAML declaration now; `./run.sh show <workflow> [--<mode>]` prints the commands a mode "
        "runs, and tests/test_run_workflow.py checks that every declaration names what exists"
    ),
}


class UsageError(Exception):
    pass


# -- declarations ---------------------------------------------------------------


@dataclass
class Workflow:
    name: str
    scene: str
    specialty: str = ""
    description: str = ""
    launcher_args: list[str] = field(default_factory=list)
    environment_args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    #: The physics presets the scene runs with, the first by default; empty for any.
    presets: list[str] = field(default_factory=list)
    modes: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def environment_class(self) -> str:
        return "".join(part.capitalize() for part in self.scene.split("_"))

    def mode_names(self) -> list[str]:
        return [*self.modes, *(mode for mode in BUILTIN_MODES if mode not in self.modes)]


def _display(path: Path) -> Path:
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path


def _yaml(path: Path) -> Any:
    import yaml  # noqa: PLC0415 - stop.sh runs without the common environment

    try:
        return yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        line = f" at line {mark.line + 1}" if mark is not None else ""
        raise UsageError(f"{_display(path)}: invalid YAML{line}") from error


def _scene_manifest(scene: str) -> dict[str, Any] | None:
    path = SCENE_MANIFESTS / f"{scene}.yaml"
    return _yaml(path) if path.is_file() else None


def load_workflows(root: Path = WORKFLOWS) -> dict[str, Workflow]:
    workflows: dict[str, Workflow] = {}
    declared: dict[str, Path] = {}
    for path in sorted(root.glob("*/*.yaml")):
        # Workflow ids are unique across specialties: run.sh finds a workflow by its id alone.
        if path.stem in declared:
            raise UsageError(
                f"workflow id {path.stem!r} is declared twice: {_display(declared[path.stem])}, {_display(path)}"
            )
        declared[path.stem] = path
        raw = _yaml(path) or {}
        if not isinstance(raw, dict) or "scene" not in raw:
            raise UsageError(f"{_display(path)}: declares no scene")
        workflows[path.stem] = Workflow(
            name=path.stem,
            scene=str(raw["scene"]),
            specialty=path.parent.name,
            description=str(raw.get("description", "")),
            launcher_args=[str(arg) for arg in raw.get("launcher_args", [])],
            environment_args=[str(arg) for arg in raw.get("environment_args", [])],
            env={str(key): str(value) for key, value in (raw.get("env") or {}).items()},
            presets=[str(preset) for preset in raw.get("presets", [])],
            modes={str(name): dict(spec or {}) for name, spec in (raw.get("modes") or {}).items()},
        )
    return workflows


def resolve(name: str) -> Workflow:
    """A declared workflow, or a bare scene, which can only be viewed, edited live, or replayed.

    A bare scene runs with the presets and process environment that every workflow on it
    declares, such as Newton for the tablecloth scenes.
    """
    workflows = load_workflows()
    if name in workflows:
        return workflows[name]
    if _scene_manifest(name) is not None:
        declared = [workflow for workflow in workflows.values() if workflow.scene == name]
        presets = declared[0].presets if declared and all(w.presets == declared[0].presets for w in declared) else []
        env = dict(set.intersection(*(set(w.env.items()) for w in declared))) if declared else {}
        return Workflow(
            name=name, scene=name, description="scene without a workflow declaration", presets=presets, env=env
        )
    known = ", ".join(sorted(workflows))
    raise UsageError(f"unknown workflow or scene {name!r}; workflows: {known}")


# -- command line ---------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    from i4h_common.catheter_backend import BACKENDS, backend_help

    parser = argparse.ArgumentParser(prog="run.sh", add_help=False)
    parser.add_argument("workflow")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--mode")
    modes.add_argument("--policy", dest="mode", action="store_const", const="policy")
    modes.add_argument("--rule-based", dest="mode", action="store_const", const="rule-based")
    modes.add_argument("--idle", dest="mode", action="store_const", const="idle")
    modes.add_argument("--live", dest="mode", action="store_const", const="live")
    modes.add_argument("--teleop", nargs="?", const="", metavar="DEVICE")
    modes.add_argument("--replay", metavar="PATH")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--episode", "--episode-index", dest="episode", type=int)
    parser.add_argument("--episode-steps", "--timesteps", dest="episode_steps", type=int)
    parser.add_argument("--record", "--record-to", dest="record", nargs="?", const="", metavar="PATH")
    parser.add_argument("--run-dir")
    parser.add_argument("--checkpoint")
    parser.add_argument("--policy-endpoint", metavar="HOST:PORT")
    parser.add_argument("--port", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--presets", choices=("physx", "newton"))
    parser.add_argument("--no-cameras", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--patient-twin", action="append")
    parser.add_argument("--envs", "--num-envs", "--num_envs", dest="num_envs", type=int)
    parser.add_argument("--vessel-contrast", action="store_true")
    parser.add_argument(
        "--catheter-backend",
        choices=BACKENDS,
        help=backend_help(),
    )
    parser.add_argument("--fluoro-backend")
    parser.add_argument("--fluoro-device", choices=("auto", "cuda", "vulkan"))
    parser.add_argument("--hu-to-mu", choices=("interventional", "linear"))
    parser.add_argument("--cloudxr-env")
    parser.add_argument("--nsys-range", action="store_true")
    parser.add_argument("--nsys-warmup", type=int, metavar="N")
    parser.add_argument("--dry-run", action="store_true")
    return parser


@dataclass
class Plan:
    workflow: Workflow
    mode: str
    run_dir: Path
    command: list[str]
    env: dict[str, str]
    server: list[str] | None = None
    port: int | None = None
    record: Path | None = None
    output_dir: Path | None = None
    episodes: int | None = None
    #: False for a mode whose episodes the scene's success term does not judge.
    judged: bool = True
    notes: list[str] = field(default_factory=list)
    default_run_dir: bool = False
    default_record: bool = False
    patient_twins: tuple[Path, ...] = ()
    patient_twin: Path | None = None
    catheter_backend: str | None = None
    automatic_port: bool = False
    #: Variables only the policy server is started with, on top of ``env``.
    server_env: dict[str, str] = field(default_factory=dict)


def _caller_path(path: str) -> Path:
    caller = Path(os.environ.get("I4H_CALLER_CWD", os.getcwd()))
    return (caller / path).resolve() if not os.path.isabs(path) else Path(path)


def _patient_paths(value) -> tuple[Path, ...]:
    if value is None:
        return ()
    return tuple(_caller_path(str(path)) for path in (value if isinstance(value, list | tuple) else (value,)))


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _rsl_rl_checkpoint(path: Path) -> Path:
    """The ``model_<N>.pt`` that ``path`` stands for. Arena's ``rsl_rl`` policy loads a
    checkpoint with the ``params/agent.yaml`` Isaac Lab's ``train.py`` wrote beside it.
    ``./train.sh rl`` also leaves a run directory whose ``run.json`` lists those
    checkpoints, a ``model_final.pt`` copy of the last one, and ``exported/``, whose
    ``policy.json`` names the checkpoint it was exported from."""
    named = path
    for _ in range(4):
        if path.is_file() and (path.parent / "params" / "agent.yaml").is_file():
            return path
        folder = path if path.is_dir() else path.parent
        if (folder / "policy.json").is_file() and (path.is_dir() or path.name == "policy.pt"):
            source = _json(folder / "policy.json").get("source_checkpoint")
        elif (folder / "run.json").is_file() and (path.is_dir() or path.name == "model_final.pt"):
            source = (_json(folder / "run.json").get("checkpoints") or [None])[-1]
        else:
            source = None
        if not source:
            break
        path = Path(source)
    if not path.exists():
        raise UsageError(f"--checkpoint {named}: {path} does not exist")
    raise UsageError(
        f"--checkpoint {named}: Arena's rsl_rl policy needs a model_<N>.pt with params/agent.yaml beside it; "
        "pass the training run directory, its model_final.pt or exported/policy.pt, or a model_<N>.pt"
    )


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


def _take_kit_args(args: list[str]) -> tuple[list[str], list[str]]:
    """Split ``--kit_args VALUE`` and ``--kit_args=VALUE`` out of ``args``: (the other args, the values)."""
    rest: list[str] = []
    values: list[str] = []
    items = iter(args)
    for arg in items:
        if arg == "--kit_args":
            value = next(items, None)
            if value is None:
                raise UsageError("--kit_args needs a value")
            values.append(value)
        elif arg.startswith("--kit_args="):
            values.append(arg.split("=", 1)[1])
        else:
            rest.append(arg)
    return rest, values


def plan(argv: list[str]) -> Plan:
    from i4h_common.catheter_backend import DEFAULT_BACKENDS

    if "--" in argv:
        split = argv.index("--")
        argv, extra = argv[:split], argv[split + 1 :]
    else:
        extra = []
    for option in argv:
        name = option.split("=", 1)[0]
        if name in RETIRED:
            raise UsageError(f"{name} is no longer supported: {RETIRED[name]}")
    args = _parser().parse_args(argv)
    native = argparse.ArgumentParser(prog="run.sh", add_help=False, allow_abbrev=False)
    native.add_argument("--episode_steps", type=int, action="append", default=[])
    native_caps = native.parse_known_args(extra)[0].episode_steps
    step_caps = [cap for cap in [args.episode_steps, *native_caps] if cap is not None]
    for cap in step_caps:
        if cap < 0:
            raise UsageError(f"--episode-steps must be 0 (the scene default) or a positive cap, not {cap}")
    for option, value in (("--run-dir", args.run_dir), ("--checkpoint", args.checkpoint)):
        if value == "":
            raise UsageError(f"{option} needs a path")
    if args.policy_endpoint is not None:
        _, separator, endpoint_port = args.policy_endpoint.rpartition(":")
        if not (separator and endpoint_port.isascii() and endpoint_port.isdigit() and 0 < int(endpoint_port) < 65536):
            raise UsageError(f"--policy-endpoint takes HOST:PORT, not {args.policy_endpoint!r}")
    if args.fluoro_backend not in (None, "synthetic", "slang"):
        raise UsageError(f"--fluoro-backend takes synthetic or slang, not {args.fluoro_backend!r}")
    if args.patient_twin is not None:
        if len(args.patient_twin) > 1 and len(args.patient_twin) != (args.num_envs or 1):
            raise UsageError("--patient-twin must be given once or once per environment")
        args.patient_twin = args.patient_twin[0] if len(args.patient_twin) == 1 else tuple(args.patient_twin)
    workflow = resolve(args.workflow)

    if args.teleop is not None:
        mode = "teleop"
    elif args.replay is not None:
        mode = "replay"
    else:
        mode = args.mode or "idle"
    if mode not in workflow.mode_names():
        raise UsageError(f"{workflow.name} has no mode {mode!r}; it has {', '.join(workflow.mode_names())}")
    if args.device is not None:
        from i4h_common.gpu import validate_cuda_device

        try:
            validate_cuda_device(args.device, ARENA_PYTHON)
        except ValueError as error:
            raise UsageError(str(error)) from error
    budget = (_scene_manifest(workflow.scene) or {}).get("max_steps")
    if mode != "replay" and budget is not None:
        for cap in step_caps:
            if cap > budget:
                raise UsageError(
                    f"--episode-steps {cap} exceeds the {budget}-step budget of {workflow.name}; "
                    "it may only be lowered (replay may match a longer recording)"
                )
    spec = workflow.modes.get(mode, {})
    if mode == "replay" and not _caller_path(args.replay).is_file():
        raise UsageError(f"no recording at {_caller_path(args.replay)}")
    if args.nsys_warmup is not None and not args.nsys_range:
        raise UsageError("--nsys-warmup applies only with --nsys-range")
    if args.nsys_warmup is not None and args.nsys_warmup < 0:
        raise UsageError(f"--nsys-warmup cannot be negative, got {args.nsys_warmup}")
    if args.nsys_range and mode in ("teleop", "replay"):
        raise UsageError(
            f"--nsys-range captures Arena's policy runner, and {mode} runs Isaac Lab's "
            f"{'record_demos.py' if mode == 'teleop' else 'replay_demos.py'}; profile a policy or rule-based mode"
        )

    catheter_backend = None
    if workflow.scene in DEFAULT_BACKENDS:
        from i4h_common.catheter_backend import resolve_backend

        try:
            catheter_backend = resolve_backend(
                args.catheter_backend, _caller_path(args.replay) if mode == "replay" else None, scene=workflow.scene
            )
            if any(option.split("=", 1)[0] in ("--catheter_backend", "--catheter-backend") for option in extra):
                raise ValueError("pass --catheter-backend before the -- separator so provenance matches execution")
            if mode == "replay":
                import hashlib

                from i4h_common.catheter_backend import recording_provenance

                provenance = recording_provenance(_caller_path(args.replay))
                if args.patient_twin is None:
                    args.patient_twin = (
                        tuple(provenance["patient_twins"])
                        if provenance.get("patient_twins")
                        else provenance.get("patient_twin")
                    )
                if args.patient_twin and provenance.get("patient_twin_sha256"):
                    paths = _patient_paths(args.patient_twin)
                    actuals = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
                    expected = provenance.get("patient_twin_sha256s", [provenance["patient_twin_sha256"]])
                    if actuals != expected:
                        raise ValueError("replay patient anatomy differs from recording")
                if (
                    catheter_backend == "numerical"
                    and installed_numerical_revision() != provenance["numerical_sim_revision"]
                ):
                    raise ValueError(
                        f"recorded Numerical Sim revision {provenance['numerical_sim_revision']} differs from "
                        "installed "
                        f"{installed_numerical_revision()}; restore third_party/i4h-physics-simulation "
                        "to the recorded revision "
                        "and its matching Workflows checkout, then replay with the recorded numerical backend"
                    )
        except ValueError as error:
            raise UsageError(str(error)) from error
    elif args.catheter_backend is not None:
        raise UsageError("--catheter-backend applies only to navigation workflows")

    max_envs = (_scene_manifest(workflow.scene) or {}).get("max_envs")
    if max_envs is not None and (args.num_envs or 1) > max_envs:
        plural = "s" if max_envs > 1 else ""
        raise UsageError(
            f"{workflow.name} supports {max_envs} environment{plural} per session (scene {workflow.scene}), "
            f"not --envs {args.num_envs}"
        )
    if len(_patient_paths(args.patient_twin)) > 1 and len(_patient_paths(args.patient_twin)) != (args.num_envs or 1):
        raise UsageError("--patient-twin must be given once or once per environment")
    if catheter_backend == "numerical" and len(_patient_paths(args.patient_twin)) > 1:
        raise UsageError(
            "the numerical catheter solver needs one patient twin shared by every environment; "
            + (
                "replay with the recording's original shared --patient-twin; omit extra patient overrides"
                if mode == "replay"
                else "pass --catheter-backend legacy for a patient per environment"
            )
        )
    if workflow.scene == "endoluminal_navigation_arm" and catheter_backend == "numerical" and not args.patient_twin:
        raise UsageError(
            "Numerical mounted-arm navigation requires --patient-twin; "
            "use --catheter-backend legacy for the procedural scene"
        )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = _caller_path(args.run_dir) if args.run_dir else ROOT / "runs" / workflow.name / stamp
    record = None
    if args.record is not None:
        if mode == "replay":
            raise UsageError(
                "--record does not apply to --replay: Isaac Lab's replay_demos.py writes no recording; "
                "record a rule-based, policy, or teleop run instead"
            )
        record = _caller_path(args.record) if args.record else run_dir / "demos.hdf5"
        if record.suffix != ".hdf5":
            raise UsageError(f"--record names an .hdf5 file, not {record}")

    env = {"OMNI_KIT_ACCEPT_EULA": os.environ.get("OMNI_KIT_ACCEPT_EULA", "YES"), **workflow.env}
    visible = not args.headless
    if mode in ("teleop", "live") and not visible:
        raise UsageError(f"{mode} needs a visible Kit session; drop --headless")
    cameras = (
        not args.no_cameras
        and spec.get("cameras", True)
        and bool((_scene_manifest(workflow.scene) or {}).get("cameras"))
    )

    presets = args.presets
    if workflow.presets:
        presets = presets or workflow.presets[0]
        if presets not in workflow.presets:
            raise UsageError(f"{workflow.name} runs only with --presets {' or '.join(workflow.presets)}, not {presets}")
    launcher = [*workflow.launcher_args]
    for option, value in (
        ("--presets", presets),
        ("--seed", args.seed),
        ("--device", args.device),
        ("--num_envs", args.num_envs),
    ):
        if value is not None:
            launcher += [option, str(value)]
    # Isaac Lab's AppLauncher keeps only the last --kit_args, so this run's own Kit
    # settings and the caller's (after --) go in one, the caller's last so they can override.
    launcher, kit_args = _take_kit_args(launcher)
    extra, caller_kit_args = _take_kit_args(extra)
    if _needs_dl_denoiser_off():
        kit_args.insert(0, DL_DENOISER_OFF)
    if mode == "live":
        kit_args.append(LIVE_KIT_ARGS)
    kit_args += caller_kit_args
    if kit_args:
        # One argument: a separate value that starts with "--" is read by argparse as another option.
        launcher += ["--kit_args=" + " ".join(kit_args)]
    environment = [*workflow.environment_args, *[str(arg) for arg in spec.get("environment_args", [])]]
    if args.episode_steps is not None:
        environment += ["--episode_steps", str(args.episode_steps)]
    if catheter_backend is not None:
        environment += ["--catheter_backend", catheter_backend]
    for twin in _patient_paths(args.patient_twin):
        environment += ["--patient_twin", str(twin)]
    if args.vessel_contrast:
        environment += ["--vessel_contrast"]
    if args.fluoro_backend:
        environment += ["--fluoro_backend", args.fluoro_backend]
    if args.hu_to_mu:
        environment += ["--hu_to_mu", args.hu_to_mu]

    if workflow.scene in DEFAULT_BACKENDS:
        fluoro_device = args.fluoro_device
        if mode == "replay" and fluoro_device is None:
            fluoro_device = provenance.get("fluoro_device", "vulkan")
        fluoro_device = fluoro_device or ("auto" if args.patient_twin else "vulkan")
        if fluoro_device not in ("auto", "cuda", "vulkan"):
            raise UsageError(f"unsupported recorded fluoroscopy device {fluoro_device!r}")
        env["I4H_FLUORO_DEVICE_REQUEST"] = fluoro_device
    elif args.fluoro_device is not None:
        raise UsageError("--fluoro-device applies only to navigation workflows")

    if mode in ("teleop", "replay"):
        command, record = _isaaclab_tool(
            workflow, mode, spec, args, launcher, environment, record, run_dir, visible, cameras
        )
        return Plan(
            workflow,
            mode,
            run_dir,
            [*command, *extra],
            env,
            record=record,
            default_run_dir=args.run_dir is None,
            default_record=record is not None and not args.record,
            patient_twins=_patient_paths(args.patient_twin),
            patient_twin=_patient_paths(args.patient_twin)[0] if args.patient_twin else None,
            catheter_backend=catheter_backend,
        )

    server = None
    server_env: dict[str, str] = {}
    port = None
    policy_args = [str(arg) for arg in spec.get("args", [])]
    if mode in ("idle", "live"):
        policy = HOLD_POLICY
        environment += ["--episode_steps", UNBOUNDED_STEPS]
    else:
        policy = str(spec["policy"])
    checkpoint = _caller_path(args.checkpoint) if args.checkpoint else None
    if spec.get("checkpoint") == "required" and checkpoint is None and not args.policy_endpoint:
        raise UsageError(f"{workflow.name} {mode} needs --checkpoint: its task names no published checkpoint")
    notes: list[str] = []
    if checkpoint is not None and policy == "rsl_rl":
        native = _rsl_rl_checkpoint(checkpoint)
        if native != checkpoint:
            notes.append(f"--checkpoint {checkpoint} runs as its training checkpoint {native}")
        checkpoint = native
    if "server" in spec:
        stack, task = str(spec["server"]["stack"]), str(spec["server"]["task"])
        default_port, checkpoint_option = STACKS[stack]
        if args.policy_endpoint:
            host, _, endpoint_port = args.policy_endpoint.rpartition(":")
            policy_args += ["--remote_host", host or "localhost", "--remote_port", endpoint_port]
        else:
            port = args.port if args.port is not None else default_port
            server = [str(ROOT / "tasks" / stack / ".venv" / "bin" / "python"), "-m", f"i4h_tasks.{stack}.serve", task]
            # Only this run's client connects, from this host; i4h-policy serves other hosts.
            server += ["--host", "127.0.0.1", "--port", str(port)]
            if checkpoint is not None:
                server += [checkpoint_option, str(checkpoint)]
            policy_args += ["--remote_port", str(port)]
            if stack == "openpi_pi0":
                # PI0 is JAX; without a pin it claims every visible GPU and leaves nothing
                # for the Isaac process it is supposed to be serving.
                server_env["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES") or "0"
    elif checkpoint is not None:
        option = spec.get("checkpoint_arg")
        if not option:
            raise UsageError(f"{workflow.name} {mode} takes no --checkpoint")
        policy_args += [str(option), str(checkpoint)]

    output_dir = run_dir / "outputs"
    runner = "isaaclab_arena.evaluation.policy_runner"
    if args.nsys_range:
        runner = "i4h_arena.profiling"
        env["I4H_NSYS_WARMUP"] = str(args.nsys_warmup if args.nsys_warmup is not None else NSYS_WARMUP_STEPS)
        notes.append("--nsys-range opens a capture only under nsys profile --capture-range=cudaProfilerApi")
    command = [str(ARENA_PYTHON), "-m", runner, "--policy_type", policy]
    command += policy_args
    if mode in ("idle", "live"):
        command += ["--num_steps", UNBOUNDED_STEPS]
    else:
        command += ["--num_episodes", str(args.episodes or 1)]
    # Arena parses video switches at the top level, before its scene subcommand.
    video_flags = {"--record_viewport_video", "--record_camera_video"}
    command += [arg for arg in extra if arg.split("=", 1)[0] in video_flags]
    extra = [arg for arg in extra if arg.split("=", 1)[0] not in video_flags]
    command += launcher
    if cameras:
        command += ["--enable_cameras"]
    if visible:
        command += ["--viz", "kit"]
    command += ["--output_base_dir", str(output_dir)]
    command += ["--external_environment_class_path", f"i4h_arena.environments:{workflow.environment_class}"]
    command += [workflow.scene, *environment]
    if record is not None:
        command += [
            "--recorder_dataset_export_dir_path",
            str(record.parent),
            "--recorder_dataset_filename",
            record.stem,
        ]
    command += extra
    return Plan(
        workflow,
        mode,
        run_dir,
        command,
        env,
        server,
        port,
        record,
        output_dir,
        args.episodes or 1,
        judged=spec.get("success_term", True),
        notes=notes,
        default_run_dir=args.run_dir is None,
        default_record=record is not None and not args.record,
        patient_twins=_patient_paths(args.patient_twin),
        patient_twin=_patient_paths(args.patient_twin)[0] if args.patient_twin else None,
        catheter_backend=catheter_backend,
        automatic_port=args.port is None,
        server_env=server_env,
    )


def _isaaclab_tool(workflow, mode, spec, args, launcher, environment, record, run_dir, visible, cameras):
    from i4h_common.paths import package_source

    try:
        tools = package_source("isaaclab-dev", ROOT) / "scripts/tools"
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise UsageError(
            f"cannot resolve pinned Isaac Lab tools from {ROOT / 'arena/pyproject.toml'}: "
            "declare a valid path source for isaaclab-dev, then run ./setup.sh"
        ) from error
    command = [str(ARENA_PYTHON), str(tools / ("record_demos.py" if mode == "teleop" else "replay_demos.py"))]
    command += ["--external_callback", REGISTRATION_CALLBACK]
    command += ["--external_environment_class_path", f"i4h_arena.environments:{workflow.environment_class}"]
    command += ["--task", workflow.scene, *launcher]
    if visible:
        command += ["--viz", "kit"]
    if mode == "teleop":
        if spec.get("xr"):
            if args.teleop:
                raise UsageError(f"{workflow.name} is teleoperated through Isaac Teleop and takes no device")
            command += (
                ["--cloudxr_env", str(_caller_path(args.cloudxr_env))]
                if args.cloudxr_env
                else ["--no-auto_launch_cloudxr"]
            )
        else:
            devices = [str(device) for device in spec.get("devices", [])]
            device = args.teleop or devices[0]
            if device not in devices:
                raise UsageError(f"{workflow.name} has no teleop device {device!r}; it has {', '.join(devices)}")
            command += ["--teleop_device", device]
        if cameras:
            command += ["--enable_cameras"]
        if record is None:
            command += ["--no-record"]
        else:
            command += ["--dataset_file", str(record)]
        if args.episodes:
            command += ["--num_demos", str(args.episodes)]
    else:
        record = None
        command += ["--dataset_file", str(_caller_path(args.replay))]
        if args.episode is not None:
            command += ["--select_episodes", str(args.episode)]
    command += [*[str(arg) for arg in spec.get("args", [])], *environment]
    return command, record


# -- running --------------------------------------------------------------------


def _quote(command: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def native_command(plan: Plan) -> list[str]:
    command = plan.command
    if "I4H_FLUORO_DEVICE_REQUEST" in plan.env:
        return [command[0], str(ROOT / "scripts/native_fluoro_bootstrap.py"), *command[1:]]
    return command


def show(plan: Plan) -> None:
    env = " ".join(f"{key}={shlex.quote(value)}" for key, value in plan.env.items())
    for note in plan.notes:
        print(f"# {note}")
    if plan.server:
        print(f"# policy server ({plan.workflow.name} {plan.mode}), started first and stopped after:")
        server_env = " ".join(f"{key}={shlex.quote(value)}" for key, value in plan.server_env.items())
        print(f"{server_env + ' ' if server_env else ''}{_quote(plan.server)}")
    print(f"# {plan.workflow.name} [{plan.mode}] as {plan.workflow.environment_class} ({plan.workflow.scene}):")
    print(f"{env + ' ' if env else ''}{_quote(native_command(plan))}")


def _arena_env(extra: dict[str, str]) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    env.update(extra)
    if platform.machine() == "aarch64":
        spec = importlib.util.spec_from_file_location("i4h_rl_runtime", ROOT / "rl" / "i4h_rl" / "runtime.py")
        runtime = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runtime)
        runtime.apply_arm_openmp_env(env)
    return env


def _decline_telemetry() -> None:
    """Answer Kit's telemetry prompt, which the EULA variable does not, unless the user has."""
    privacy = Path.home() / ".nvidia-omniverse" / "config" / "privacy.toml"
    if not privacy.exists():
        privacy.parent.mkdir(parents=True, exist_ok=True)
        privacy.write_text("[privacy]\nperformance = false\npersonalization = false\nusage = false\n")
        print(f"==> wrote {privacy} (declining telemetry; edit to opt in)", flush=True)


def _wait_for_port(port: int, server: subprocess.Popen, log: Path) -> None:
    from i4h_common.port_lease import listener_owned

    deadline = time.monotonic() + float(os.environ.get("I4H_SERVER_TIMEOUT_S", "3600"))
    while True:
        if server.poll() is not None:
            # CI retains the launcher output even when it cannot publish server.log.
            # Bound the diagnostic so large model/config logs do not flood the job.
            try:
                with log.open("rb") as stream:
                    stream.seek(0, os.SEEK_END)
                    stream.seek(max(0, stream.tell() - 8192))
                    tail = stream.read().decode("utf-8", errors="replace").strip()
            except OSError:
                tail = ""
            detail = f"\nLast server output:\n{tail}" if tail else ""
            raise RuntimeError(f"the policy server exited ({server.returncode}) before it listened; see {log}{detail}")
        if listener_owned(port, server.pid):
            return
        if time.monotonic() > deadline:
            raise RuntimeError(f"the policy server did not listen on {port}; see {log}")
        time.sleep(2)


#: SIGINT, as Ctrl+C sends it, a few times before SIGTERM. Kit exits within seconds of a
#: KeyboardInterrupt in the runner's loop, but one raised inside a Kit event callback is
#: reported and dropped; SIGTERM can take longer than the grace period to act on.
STOP_SIGNALS = (*[(signal.SIGINT, 2.0)] * 5, (signal.SIGTERM, None), (signal.SIGKILL, None))


def _stop_group(pid: int, grace_s: float = 20.0, process: subprocess.Popen | None = None) -> None:
    """Stop a process group started with its own session, by ``STOP_SIGNALS``. Pass the
    leader's ``Popen`` when this process started it, so that it is reaped afterwards."""
    for sig, wait_s in STOP_SIGNALS:
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + (grace_s if wait_s is None else wait_s)
        while time.monotonic() < deadline and _group_running(pid):
            time.sleep(0.25)
        if not _group_running(pid):
            break
    if process is not None:
        process.poll()


def _stat(pid: int | str) -> list[str] | None:
    """``/proc/<pid>/stat`` after the command name: state, ppid, pgrp, ..."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None


def _running(pid: int) -> bool:
    """Whether ``pid`` is still running: it exists and has not exited unreaped (a zombie)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = _stat(pid)
    return stat is None or stat[0] != "Z"


def _group_running(pgid: int) -> bool:
    """Whether any process of group ``pgid`` is still running, zombies aside: an exited
    process stays in its group until its parent, or whoever inherited it, reaps it."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    if not Path("/proc/self/stat").exists():
        return True
    for entry in Path("/proc").iterdir():
        stat = _stat(entry.name) if entry.name.isdigit() else None
        if stat is not None and stat[2] == str(pgid) and stat[0] != "Z":
            return True
    return False


def _summary(plan: Plan) -> str | None:
    if plan.output_dir is None:
        return None
    results = [
        json.loads(line)
        for path in sorted(plan.output_dir.glob("*/episode_results_rank0.jsonl"))
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    if not results:
        return None
    ran = len(results)
    # A window closed or a stop ends a run before the episodes it asked for.
    short = f" ({ran} of {plan.episodes} requested)" if plan.episodes and ran < plan.episodes else ""
    succeeded = sum(1 for result in results if result.get("success") is True)
    judged = sum(1 for result in results if result.get("success") is not None)
    if not plan.judged:
        return f"{ran} episode(s) ran{short}; {plan.mode} episodes are not scored by the scene's success term"
    if not judged:
        return f"{ran} episode(s) ran{short}; the scene has no success term"
    return f"{succeeded}/{ran} episodes succeeded{short}"


def _interrupt(_signum: int, _frame: Any) -> None:
    raise KeyboardInterrupt


def _reserve_run_directory(plan: Plan) -> None:
    original = plan.run_dir
    if plan.default_run_dir:
        original.parent.mkdir(parents=True, exist_ok=True)
        index = 0
        while True:
            candidate = original if index == 0 else original.with_name(f"{original.name}_{index}")
            try:
                candidate.mkdir()
                break
            except FileExistsError:
                index += 1
        plan.run_dir = candidate
        if plan.output_dir is not None:
            plan.output_dir = candidate / plan.output_dir.relative_to(original)
        if plan.record is not None and plan.default_record:
            plan.record = candidate / plan.record.relative_to(original)
        # Rewrite only the owning options: an explicit recording may itself live
        # under the original output directory and must retain that exact path.
        replacements = {"--output_base_dir": str(plan.output_dir)}
        if plan.default_record and plan.record is not None:
            replacements.update(
                {
                    "--recorder_dataset_export_dir_path": str(plan.record.parent),
                    "--dataset_file": str(plan.record),
                }
            )
        for option, value in replacements.items():
            if option in plan.command:
                plan.command[plan.command.index(option) + 1] = value
        plan.default_run_dir = False
    else:
        plan.run_dir.mkdir(parents=True, exist_ok=True)


def installed_numerical_revision() -> str:
    from urllib.parse import unquote, urlparse

    matches = list((ROOT / "arena/.venv/lib").glob("python*/site-packages/i4h_physics-*.dist-info/direct_url.json"))
    if len(matches) != 1:
        raise UsageError("cannot identify installed Numerical Sim source; run ./setup.sh")
    source = json.loads(matches[0].read_text())
    path = Path(unquote(urlparse(source["url"]).path))
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def _write_recording_metadata(plan: Plan) -> None:
    """Publish provenance beside the actual recording, before any child can append.

    Serialize writers with a directory lock; os.replace publishes complete JSON.
    """
    if plan.record is None:
        return
    import fcntl
    import tempfile

    parent = plan.record.parent
    parent.mkdir(parents=True, exist_ok=True)
    metadata = parent / "run.json"
    with (parent / ".run-metadata.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        patient = str(plan.patient_twin) if plan.patient_twin else None
        patient_hash = None
        if plan.patient_twin is not None:
            import hashlib

            if not plan.patient_twin.is_file():
                raise UsageError(f"patient-twin manifest is missing: {plan.patient_twin}")
            patient_hash = hashlib.sha256(plan.patient_twin.read_bytes()).hexdigest()
        twins = plan.patient_twins or ((plan.patient_twin,) if plan.patient_twin else ())
        twin_paths = [str(path) for path in twins]
        import hashlib

        twin_hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in twins]
        existing = _json(metadata) if metadata.exists() else {}
        for key in ("patient_twins", "patient_twin_sha256s"):
            if existing.get(key) is None:
                existing.pop(key, None)
        if (
            existing.get("patient_twins", [existing["patient_twin"]] if existing.get("patient_twin") else [])
        ) != twin_paths and metadata.exists():
            raise UsageError(f"{metadata}: conflicting patient_twins anatomy provenance")
        if existing.get("patient_twin_sha256s", twin_hashes) != twin_hashes:
            raise UsageError(f"{metadata}: conflicting patient twin hashes")
        if metadata.exists() and (
            existing.get("patient_twin") != patient or existing.get("patient_twin_sha256", patient_hash) != patient_hash
        ):
            raise UsageError(f"{metadata}: conflicting patient_twin anatomy provenance")
        provenance = {}
        if plan.catheter_backend is not None:
            from i4h_common.catheter_backend import CONTINUATION_SCHEMA

            provenance = {
                "catheter_backend": plan.catheter_backend,
                "continuation_schema_version": CONTINUATION_SCHEMA,
                "numerical_sim_revision": installed_numerical_revision()
                if plan.catheter_backend == "numerical"
                else None,
            }
            for key, value in provenance.items():
                if key in existing and existing[key] != value:
                    raise UsageError(
                        f"{metadata}: conflicting {key} provenance (recorded {existing[key]!r}, requested {value!r}); "
                        f"use --catheter-backend {existing.get('catheter_backend', 'legacy')} "
                        "with the matching checkout, "
                        "or choose a new --run-dir and --record file"
                    )
        if plan.record.is_file() and plan.catheter_backend is not None:
            from i4h_common.catheter_backend import recording_provenance

            native = recording_provenance(plan.record)
            if "catheter_backend" not in native and plan.catheter_backend == "numerical":
                raise UsageError(
                    "recorded solver is legacy (metadata-less recording), requested numerical; "
                    "append with --catheter-backend legacy or select a new --record file and --run-dir"
                )
            anatomy = {"patient_twin": patient, "patient_twin_sha256": patient_hash}
            if len(twins) > 1:
                anatomy.update(patient_twins=twin_paths, patient_twin_sha256s=twin_hashes)
            for key, value in {**provenance, **anatomy}.items():
                if key in native and native[key] != value:
                    raise UsageError(
                        f"{plan.record}: conflicting {key} provenance (recorded {native[key]!r}, requested {value!r}); "
                        f"use --catheter-backend {native.get('catheter_backend', 'legacy')} "
                        "with the matching checkout, "
                        "or choose a new --record file and --run-dir"
                    )
        payload = {
            **existing,
            **provenance,
            "workflow": plan.workflow.name,
            "mode": plan.mode,
            "patient_twin": patient,
            "patient_twin_sha256": patient_hash,
            "recording": str(plan.record),
            "run_dir": str(plan.run_dir),
        }
        if len(twins) > 1:
            payload["patient_twins"] = twin_paths
            payload["patient_twin_sha256s"] = twin_hashes
        with tempfile.NamedTemporaryFile(mode="w", dir=parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(payload, stream, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        temporary.replace(metadata)


def run(plan: Plan) -> int:
    from i4h_common.port_lease import reserve_port

    # stop.sh and a plain kill end the run the way Ctrl+C does, so its processes stop too.
    signal.signal(signal.SIGTERM, _interrupt)
    # A launcher started in the background by a script inherits SIGINT ignored, and so would
    # the simulator, which then could not be stopped the quick way. Children start with this
    # process's handlers reset, which takes an ignored SIGINT back to the default.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if not Path(plan.command[0]).is_file():
        raise UsageError(f"missing Arena environment: {plan.command[0]}; run ./setup.sh")
    if plan.mode in ("teleop", "replay") and not Path(plan.command[1]).is_file():
        raise UsageError(f"missing pinned Isaac Lab tool: {plan.command[1]}; run ./setup.sh")
    if plan.server and not Path(plan.server[0]).is_file():
        raise UsageError(
            f"missing policy environment: {plan.server[0]}; run ./setup.sh "
            "(in Docker, serve the policy with i4h-policy and pass --policy-endpoint)"
        )
    if plan.server or plan.mode == "live":
        timeout = os.environ.get("I4H_SERVER_TIMEOUT_S", "3600")
        try:
            float(timeout)
        except ValueError:
            raise UsageError(f"I4H_SERVER_TIMEOUT_S must be a number of seconds, not {timeout!r}") from None
    _reserve_run_directory(plan)
    _write_recording_metadata(plan)
    print(f"==> run dir {plan.run_dir}", flush=True)
    for note in plan.notes:
        print(f"==> {note}", flush=True)
    if plan.record is not None:
        plan.record.parent.mkdir(parents=True, exist_ok=True)
        print(f"==> recording {plan.record}", flush=True)
    _decline_telemetry()
    env = _arena_env({**plan.env, "I4H_RUN_DIR": str(plan.run_dir)})
    command = native_command(plan)
    if "I4H_FLUORO_DEVICE_REQUEST" in plan.env and plan.record is not None:
        env["I4H_RECORDING_METADATA"] = str(plan.record.parent / "run.json")
    PID_DIR.mkdir(parents=True, exist_ok=True)
    pid_file = PID_DIR / f"{plan.workflow.name}.{os.getpid()}"
    pids: list[int] = []

    def remember(process: subprocess.Popen) -> None:
        pids.append(process.pid)
        pid_file.write_text("".join(f"{pid}\n" for pid in pids))

    server = tool = None
    lease = None
    interrupted = False
    try:
        if plan.server:
            lease = reserve_port(plan.port, automatic=plan.automatic_port)
            plan.port = lease.port
            plan.server[plan.server.index("--port") + 1] = str(plan.port)
            command[command.index("--remote_port") + 1] = str(plan.port)
            log = plan.run_dir / "server.log"
            print(f"==> policy server on port {plan.port}; log {log}", flush=True)
            with log.open("w") as handle:
                server = subprocess.Popen(
                    plan.server,
                    cwd=ROOT,
                    env={**env, **plan.server_env},
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            remember(server)
            _wait_for_port(plan.port, server, log)
        if plan.mode == "live":
            lease = reserve_port(8226)
        print(f"==> {plan.workflow.name} [{plan.mode}]: {_quote(command)}", flush=True)
        tool = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True)
        remember(tool)
        if plan.mode == "live":
            _wait_for_port(8226, tool, plan.run_dir / "launcher.log")
            print("==> live listener ready on port 8226 (ownership verified)", flush=True)
        returncode = tool.wait()
    except KeyboardInterrupt:
        interrupted = True
        returncode = 130
    except RuntimeError as error:
        print(f"!! {error}", file=sys.stderr)
        returncode = 1
    finally:
        # A second Ctrl+C or stop must not cut the cleanup short and leave a server behind.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if interrupted:
            with contextlib.suppress(OSError):
                print("!! interrupted; stopping what this run started", file=sys.stderr, flush=True)
        for process in (tool, server):
            if process is not None:
                _stop_group(process.pid, process=process)
        if lease is not None:
            lease.close()
        pid_file.unlink(missing_ok=True)
    summary = _summary(plan)
    if summary:
        print(f"==> {plan.workflow.name} [{plan.mode}]: {summary}", flush=True)
    # A tool ended by a signal exits as a shell reports it, 128 + the signal.
    return 128 - returncode if returncode < 0 else returncode


def stop(target: str) -> int:
    """Stop the runs this checkout's run.sh started: all, or one workflow's."""
    stopped = 0
    for pid_file in sorted(PID_DIR.glob("*.*")) if PID_DIR.is_dir() else []:
        name, _, launcher = pid_file.name.rpartition(".")
        if target != "all" and name != target:
            continue
        groups = [int(line) for line in pid_file.read_text().split()]
        # The launcher stops what it started, as on Ctrl+C, and reports the episodes so far.
        # Whatever is left after it exits, or if it is gone, is stopped here.
        try:
            os.kill(int(launcher), signal.SIGTERM)
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and _running(int(launcher)):
                time.sleep(0.5)
        except (ProcessLookupError, ValueError):
            pass
        for pid in reversed(groups):
            _stop_group(pid, grace_s=10.0)
        stopped += len(groups)
        pid_file.unlink(missing_ok=True)
    print(f"stopped {stopped} process group(s)")
    return 0


def list_workflows() -> int:
    for specialty in sorted({workflow.specialty for workflow in load_workflows().values()}):
        print(specialty)
        for workflow in sorted(load_workflows().values(), key=lambda w: w.name):
            if workflow.specialty == specialty:
                print(f"  {workflow.name:32} {workflow.scene:28} {', '.join(workflow.mode_names())}")
    return 0


def main(argv: list[str]) -> int:
    try:
        if not argv or argv[0] in ("-h", "--help"):
            print(__doc__.split("\n\n")[0])
            print(usage())
            return 0 if argv else 1
        if argv[0] in RETIRED_COMMANDS:
            raise UsageError(f"{argv[0]} is no longer supported: {RETIRED_COMMANDS[argv[0]]}")
        if argv[0] == "list":
            return list_workflows()
        if argv[0] == "show":
            show(plan(argv[1:]))
            return 0
        if argv[0] == "stop":
            return stop(argv[1] if len(argv) > 1 else "all")
        built = plan(argv)
        if "--dry-run" in argv:
            show(built)
            return 0
        return run(built)
    except UsageError as error:
        print(f"run.sh: {error}", file=sys.stderr)
        return 2


USAGE = """
  ./run.sh list                         workflows, their scenes and modes
  ./run.sh show <workflow> [options]    print the commands a run would execute
  ./run.sh robot-pd <scene> [options]   inspect and tune joint PD drives
  ./run.sh <workflow> [mode] [options]  run it; <workflow> may also be a bare scene
  ./stop.sh [all | <workflow>]          stop the runs run.sh started in this checkout

Modes (choose one; without one, --idle):
  --rule-based              the workflow's rule-based controller
  --policy                  the trained checkpoint, served by its policy stack
  --teleop [DEVICE]         teleoperate (add --record to capture demonstrations)
  --replay PATH             replay a recording
  --idle                    open the scene and hold the robot still
  --live                    idle, with Isaac Sim's Python server for live editing
  --mode NAME               any other mode the workflow declares

Options:
  --episodes N              episodes to run, or demonstrations to record
  --episode N               replay only this episode
  --episode-steps N         control-step cap, at most the scene budget (0: default; replay may exceed it)
  --record [PATH]           record into PATH (default RUN_DIR/demos.hdf5; not with --replay)
  --run-dir PATH            where outputs, recordings and the server log go
  --checkpoint PATH         serve or load this checkpoint
  --policy-endpoint HOST:PORT  use a policy server that is already running
  --port N                  the policy server's port (default: the stack's, or the next free one)
  --seed N  --device NAME  --presets physx|newton
  --no-cameras              run without the scene's cameras
  --headless                run without the viewport
  --envs N                  environments in the session (default 1)
  --patient-twin PATH       patient-twin manifest for the endoluminal scenes
  --catheter-backend NAME   {backend_help()}
  --fluoro-backend NAME     synthetic or slang fluoroscopy
  --fluoro-device DEVICE    auto, cuda or vulkan (patient default: auto)
  --vessel-contrast         the contrast-filled vessel follows the deformable vessel (patient twins)
  --hu-to-mu PRESET         interventional or linear HU-to-attenuation preset for patient twins
  --cloudxr-env PATH        start CloudXR with this environment file for XR teleop
  --nsys-range              open an Nsight capture range over steady-state steps, for
                            nsys profile --capture-range=cudaProfilerApi (not teleop or replay)
  --nsys-warmup N           steps to skip before that capture opens (default 20)
  --dry-run                 print the commands instead of running them
  -- ARGS                   passed on after the environment name
"""


def usage():
    from i4h_common.catheter_backend import backend_help

    return USAGE.replace("{backend_help()}", backend_help())


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
