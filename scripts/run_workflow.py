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

``run.sh show`` prints those commands without running them. Every process run.sh,
train.sh and the e2e visualizer start is recorded under ``.run/pids.d/`` with its start
time. ``stop.sh`` stops only entries whose process is still the one recorded, so a reused
PID or another session's simulator is never signalled.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import platform
import re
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
#: Isaac Sim renders on every GPU it sees unless told otherwise, and Isaac Lab keeps Kit's
#: renderer on the simulation GPU only for its distributed ranks. With ``--device cuda:1`` on a
#: two-GPU host the windowed renderer then ran on GPU 0 while physics and the camera tensors
#: were on GPU 1, and a camera policy run stalled after its first action chunk (NVBug 7044031).
#: For an explicit non-zero CUDA device this run's renderer is kept on that GPU, as Isaac Lab
#: does for a distributed rank; ``{index}`` is the CUDA index, the trailing comma keeps the
#: value a string for Kit.
SINGLE_GPU_RENDERER = ("--/renderer/multiGpu/enabled=false", "--/renderer/multiGpu/activeCudaGpus={index},")
#: On aarch64 (DGX Station GB300, DGX Spark GB10) Kit's graphics startup sometimes segfaults
#: inside the NVIDIA driver, about one start in 75, before any workflow code runs; Kit's crash
#: reporter then ends the process with exit code 139 (NVBug 7049218). The startup guard starts
#: such a run once more. ``I4H_KIT_STARTUP_GUARD=1`` or ``0`` turns it on or off on any host.
STARTUP_GUARD = "I4H_KIT_STARTUP_GUARD"
#: The file the simulator touches once Kit has started: Arena's policy runner imports
#: ``i4h_arena.environments`` only after Kit is up, and the module touches the file named here.
#: A crash before it exists happened in Kit's startup; one after it is the run's own.
KIT_READY_FILE = "I4H_KIT_READY_FILE"
#: How Kit's startup crash ends the simulator: the crash reporter's exit code, or the signal.
STARTUP_CRASH_CODES = (139, -signal.SIGSEGV)
#: How many times the startup guard starts a simulator again.
STARTUP_RETRIES = 1
#: On DGX Spark about one Kit start in ten deadlocks in carb's plugin pre-startup: the process
#: then sits with two threads, both in futex waits, and never ends (NVBug 7042290). A simulator
#: that stays at ``STALLED_THREADS`` or fewer for ``I4H_KIT_STARTUP_TIMEOUT_S`` seconds while Kit
#: starts is stopped, and the startup guard starts it again. Only the startup is watched: once
#: the Kit-ready marker exists, or the simulator has run more than ``STARTED_THREADS`` threads
#: (a started Kit runs dozens; the deadlock happens before carb starts any), it is past the
#: deadlock and is waited for to the end, however few threads it keeps while it shuts down.
STARTUP_TIMEOUT = "I4H_KIT_STARTUP_TIMEOUT_S"
STARTUP_TIMEOUT_S = 180.0
STALLED_THREADS = 2
STARTED_THREADS = 8
#: How often the startup guard looks at the simulator, in seconds.
STARTUP_POLL_S = 1.0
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


def _declared_modes(path: Path, declared: Any) -> dict[str, dict[str, Any]]:
    """The modes of a workflow file. WF-AI-004 (NVBug 7184853): a list of mode names ended in Python tracebacks."""
    if declared is None:
        return {}
    example = "modes:\n  rule-based:\n    policy: i4h_arena.policies.<module>.<Class>"
    if not isinstance(declared, dict):
        raise UsageError(
            f"{_display(path)}: modes: maps each mode to its settings, it is no {type(declared).__name__}. idle, live "
            f"and replay need no entry. For example:\n{example}"
        )
    for name, spec in declared.items():
        if spec is not None and not isinstance(spec, dict):
            raise UsageError(f"{_display(path)}: the settings of mode {name!r} are a mapping. For example:\n{example}")
    return {str(name): dict(spec or {}) for name, spec in declared.items()}


def _check_mode(workflow: Workflow, mode: str, spec: dict[str, Any]) -> None:
    """Refuse a mode whose declaration is not complete enough to run it, and say what to write."""
    where = f"workflows/{workflow.specialty}/{workflow.name}.yaml: mode {mode!r}"

    def named(value: Any) -> bool:
        return isinstance(value, str) and bool(value.strip())

    for key in ("args", "environment_args", "devices"):
        if key in spec and not isinstance(spec[key], list):
            raise UsageError(f"{where}: {key} is a list, such as {key}: [a, b]")
    if mode == "teleop" and not spec.get("xr") and not spec.get("devices"):
        raise UsageError(f"{where} names no device. Add devices: [keyboard], or xr: true for Isaac Teleop")
    if mode not in (*BUILTIN_MODES, "teleop") and not named(spec.get("policy")):
        raise UsageError(
            f"{where} names no policy. Add the class that drives the robot under it, "
            "policy: i4h_arena.policies.<module>.<Class>"
        )
    # WF-AI-004 at b5ea6986 (NVBug 7184853): a walking task got HoldPolicy as rule-based, and 0/1 was "expected".
    if mode not in (*BUILTIN_MODES, "teleop") and spec["policy"] == HOLD_POLICY:
        raise UsageError(
            f"{where} names HoldPolicy, which only holds the robot still: ./run.sh {workflow.name} does that without a "
            "mode. Write a PolicyBase in arena/i4h_arena/policies/ that performs the task, and name it here"
        )
    server = spec.get("server")
    if "server" in spec and not (
        isinstance(server, dict)
        and named(server.get("task"))
        and named(server.get("stack"))
        and server["stack"] in STACKS
    ):
        raise UsageError(f"{where} needs server: {{stack: <{', '.join(STACKS)}>, task: <name>}}")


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
            modes=_declared_modes(path, raw.get("modes")),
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
    parser.add_argument("--fluoro-hardware-sampling", action="store_true")
    parser.add_argument(
        "--catheter-backend",
        choices=BACKENDS,
        help=backend_help(),
    )
    parser.add_argument("--fluoro-backend")
    parser.add_argument("--fluoro-device", choices=("auto", "cuda", "vulkan"))
    parser.add_argument("--fluoro-resolution", type=int, metavar="PIXELS")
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
    #: Whether a navigation run's Slang fluoroscopy uses hardware texture sampling; None outside navigation.
    fluoro_hardware_sampling: bool | None = None
    automatic_port: bool = False
    #: Variables only the policy server is started with, on top of ``env``.
    server_env: dict[str, str] = field(default_factory=dict)
    #: The ``--presets`` value Arena is started with, the workflow's default included; None for the scene's.
    presets: str | None = None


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


def _single_gpu_renderer(device: str | None) -> list[str]:
    """Kit settings that keep the renderer on ``device`` when it names a CUDA GPU other than 0
    (NVBug 7044031); none for the default device, ``cuda``, ``cuda:0`` or ``cpu``."""
    match = re.fullmatch(r"cuda:([0-9]+)", device or "")
    if match is None or int(match[1]) == 0:
        return []
    return [setting.format(index=int(match[1])) for setting in SINGLE_GPU_RENDERER]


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


def _validate_replay(path: Path, indices: list[int]) -> None:
    """Check Isaac Lab's replay contract before reserving a run or starting Kit."""
    import h5py

    if not path.is_file():
        raise UsageError(f"no recording at {path}")
    try:
        with h5py.File(path, "r") as handle:
            data = handle.get("data")
            if not isinstance(data, h5py.Group):
                raise ValueError("missing /data group")
            # Match get_episode_names(), even for insertion-ordered /data groups.
            names = list(data)
            if not names:
                raise ValueError("no episodes in /data")
            for index in indices:
                if not 0 <= index < len(names):
                    raise ValueError(f"has {len(names)} episodes; asked for index {index}")
            if "env_args" not in data.attrs:
                raise ValueError(
                    "missing /data env_args metadata; v0.9 workflow recordings need their matching runtime "
                    "(see TROUBLESHOOTING.md); setting format_version alone does not convert a recording"
                )
            metadata = json.loads(data.attrs["env_args"])
            if not isinstance(metadata, dict):
                raise ValueError("/data env_args must be a JSON object")
            for name in names:
                demo = data[name]
                if not name.startswith("demo_") or not isinstance(demo, h5py.Group):
                    raise ValueError(f"/data/{name}: expected a demo_* group")
                actions = demo.get("actions")
                if not isinstance(actions, h5py.Dataset):
                    raise ValueError(f"{demo.name}: missing top-level actions dataset (obs/actions is offline-only)")
                if actions.ndim != 2 or 0 in actions.shape or actions.dtype.kind not in "fiu":
                    raise ValueError(f"{actions.name}: expected non-empty numeric actions with shape (T, A)")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise UsageError(f"cannot read recording {path}: {error}") from error


def plan(argv: list[str], *, check_hardware: bool = True) -> Plan:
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
    # Isaac Lab accepts long-option abbreviations. Parse the same spellings so
    # forwarded recording/episode choices cannot bypass the pre-Kit checks.
    native = argparse.ArgumentParser(prog="run.sh", add_help=False, allow_abbrev=True)
    native.add_argument("--episode_steps", type=int, action="append", default=[])
    native.add_argument("--select_episodes", type=int, nargs="*", action="extend", default=[])
    native.add_argument("--dataset_file")
    native_args = native.parse_known_args(extra)[0]
    native_caps = native_args.episode_steps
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
    if args.fluoro_resolution is not None and args.fluoro_resolution <= 0:
        raise UsageError(f"--fluoro-resolution takes a positive pixel count, not {args.fluoro_resolution}")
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
    if args.device is not None and check_hardware:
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
    _check_mode(workflow, mode, spec)
    if mode == "replay":
        if native_args.dataset_file is not None:
            raise UsageError(
                f"--dataset_file cannot override --replay {_caller_path(args.replay)}; "
                "select the recording with --replay PATH"
            )
        indices = native_args.select_episodes + ([args.episode] if args.episode is not None else [])
        _validate_replay(_caller_path(args.replay), indices)
    if args.nsys_warmup is not None and not args.nsys_range:
        raise UsageError("--nsys-warmup applies only with --nsys-range")
    if args.nsys_warmup is not None and args.nsys_warmup < 0:
        raise UsageError(f"--nsys-warmup cannot be negative, got {args.nsys_warmup}")
    if args.nsys_range and mode in ("teleop", "replay"):
        raise UsageError(
            f"--nsys-range captures Arena's policy runner, and {mode} runs Isaac Lab's "
            f"{'record_demos.py' if mode == 'teleop' else 'replay_demos.py'}; profile a policy or rule-based mode"
        )

    selected_episode = args.episode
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
                from i4h_common.navigation_replay import episode_configuration

                if native_args.select_episodes:
                    if args.episode is not None:
                        raise ValueError("choose --episode or native --select_episodes, not both")
                    selected_episode = native_args.select_episodes[0]
                if installed_workflows_source() != provenance["workflows_source_sha256"]:
                    raise ValueError(
                        "recorded Workflows source differs from the imported implementation; "
                        "restore the recording's original compatible Workflows release before replay"
                    )
                recorded_episode = episode_configuration(_caller_path(args.replay), selected_episode)
                for index in native_args.select_episodes[1:]:
                    if episode_configuration(_caller_path(args.replay), index) != recorded_episode:
                        raise ValueError(
                            "selected navigation episodes contain different patients/configurations; "
                            "replay one with --episode N"
                        )
                sensor_settings = recorded_episode.get("fluoroscopy_settings") or {}
                for requested, field in ((args.fluoro_backend, "backend"), (args.hu_to_mu, "hu_to_mu_preset")):
                    if requested is not None and sensor_settings and requested != sensor_settings.get(field):
                        raise ValueError(f"replay {field} differs from the recorded fluoroscopy configuration")
                if args.vessel_contrast and sensor_settings and not sensor_settings.get("vessel_contrast"):
                    raise ValueError("replay vessel contrast differs from the recorded fluoroscopy configuration")
                if "--no_fluoro_dsa" in extra and sensor_settings.get("dsa"):
                    raise ValueError("replay DSA differs from the recorded fluoroscopy configuration")
                patient = recorded_episode.get("patient_twin_manifest")
                recorded_patients = provenance.get("patient_twins", [provenance.get("patient_twin")])
                recorded_hashes = provenance.get("patient_twin_sha256s", [provenance.get("patient_twin_sha256")])
                if len(recorded_patients) != len(recorded_hashes):
                    raise ValueError("replay patient anatomy differs from recording provenance")
                if patient and patient in recorded_patients:
                    expected_hash = recorded_hashes[recorded_patients.index(patient)]
                    if expected_hash and hashlib.sha256(Path(patient).read_bytes()).hexdigest() != expected_hash:
                        raise ValueError("replay patient anatomy differs from recording provenance")
                if args.patient_twin is None:
                    args.patient_twin = patient
                elif [str(path) for path in _patient_paths(args.patient_twin)] != ([patient] if patient else []):
                    raise ValueError("replay patient anatomy differs from selected episode")
                if args.num_envs not in (None, 1):
                    raise ValueError("navigation replay runs one selected episode at a time; use --envs 1")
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
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = _caller_path(args.run_dir) if args.run_dir else ROOT / "runs" / workflow.name / stamp
    record = None
    if args.record is not None:
        if mode == "replay":
            raise UsageError(
                "--record does not apply to --replay: Isaac Lab's replay_demos.py writes no recording; "
                "record a rule-based, policy, or teleop run instead"
                + (
                    "; a navigation replay already compares its catheter tip with the recording and saves "
                    "the replayed path to replay_tip_world_m.npz in its run directory"
                    if workflow.scene in DEFAULT_BACKENDS
                    else ""
                )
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
    kit_args += _single_gpu_renderer(args.device)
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
    if mode == "replay" and catheter_backend == "numerical":
        # Lab and Arena intersect leftover argv tokens by value. Keep these
        # values attached so the identical dataset path / selected index in
        # Lab's own arguments cannot leak back out as Hydra overrides.
        environment += ["--navigation_replay_file=" + str(_caller_path(args.replay))]
        if selected_episode is not None:
            environment += ["--navigation_replay_episode=" + str(selected_episode)]
    for twin in _patient_paths(args.patient_twin):
        environment += ["--patient_twin", str(twin)]
    if args.vessel_contrast:
        environment += ["--vessel_contrast"]
    if args.fluoro_backend:
        environment += ["--fluoro_backend", args.fluoro_backend]
    if args.hu_to_mu:
        environment += ["--hu_to_mu", args.hu_to_mu]
    fluoro_resolution = args.fluoro_resolution
    if fluoro_resolution is not None and workflow.scene not in DEFAULT_BACKENDS:
        raise UsageError("--fluoro-resolution applies only to navigation workflows")
    if mode == "replay" and workflow.scene in DEFAULT_BACKENDS:
        overridden = any(option.split("=", 1)[0] in ("--fluoro_resolution", "--fluoro-resolution") for option in extra)
        if fluoro_resolution is not None or overridden:
            raise UsageError("replay renders at the recorded fluoroscopy resolution; omit --fluoro-resolution")
        fluoro_resolution = provenance.get("fluoro_resolution")
    if fluoro_resolution is not None:
        environment += ["--fluoro_resolution", str(fluoro_resolution)]

    fluoro_hardware_sampling = None
    if workflow.scene in DEFAULT_BACKENDS:
        fluoro_device = args.fluoro_device
        if mode == "replay" and fluoro_device is None:
            fluoro_device = provenance.get("fluoro_device", "vulkan")
        fluoro_device = fluoro_device or ("auto" if args.patient_twin else "vulkan")
        if fluoro_device not in ("auto", "cuda", "vulkan"):
            raise UsageError(f"unsupported recorded fluoroscopy device {fluoro_device!r}")
        env["I4H_FLUORO_DEVICE_REQUEST"] = fluoro_device
        hardware_sampling = args.fluoro_hardware_sampling
        passed_through = any(option.split("=", 1)[0] == "--fluoro_hardware_sampling" for option in extra)
        if mode == "replay":
            # Hardware sampling changes the pixels, so a replay renders as the recording did.
            recorded = bool(provenance.get("fluoro_hardware_sampling", False))
            if passed_through or (hardware_sampling and not recorded):
                raise UsageError(
                    "replay renders with the recorded fluoroscopy sampling; omit --fluoro-hardware-sampling"
                )
            hardware_sampling = recorded
        elif passed_through:
            raise UsageError(
                "pass --fluoro-hardware-sampling before the -- separator so the recorded sampling matches execution"
            )
        fluoro_hardware_sampling = bool(hardware_sampling)
        if hardware_sampling:
            if (args.fluoro_backend or ("slang" if args.patient_twin else "synthetic")) != "slang":
                raise UsageError("--fluoro-hardware-sampling needs Slang fluoroscopy (a --patient-twin)")
            environment += ["--fluoro_hardware_sampling"]
        if mode == "replay":
            # The bootstrap prints how far each replayed tip path strays from the recorded one.
            env["I4H_REPLAY_TIP_CHECK"] = str(run_dir / "replay_tip_world_m.npz")
    elif args.fluoro_device is not None:
        raise UsageError("--fluoro-device applies only to navigation workflows")
    elif args.fluoro_hardware_sampling:
        raise UsageError("--fluoro-hardware-sampling applies only to navigation workflows")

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
            fluoro_hardware_sampling=fluoro_hardware_sampling,
            presets=presets,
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
        notes.append(
            "--nsys-range opens a capture only under nsys profile --capture-range=cudaProfilerApi"
            " --capture-range-end=stop"
        )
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
        fluoro_hardware_sampling=fluoro_hardware_sampling,
        automatic_port=args.port is None,
        server_env=server_env,
        presets=presets,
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


def annotate_lines(plan: Plan) -> list[str]:
    """How the VLM annotator grades this scene's recordings, from its manifest's ``annotate`` block.

    ``show`` prints it so the settings a direct ``i4h-annotator`` call needs are visible, not only
    the ones ``scripts/e2e/run.sh`` passes for itself (NVBug 7066075). Empty for a scene without one.
    """
    annotate = (_scene_manifest(plan.workflow.scene) or {}).get("annotate")
    if not isinstance(annotate, dict) or not annotate:
        return []
    fields = []
    for key in ("judge", "cameras", "frames", "state", "min_fraction", "criterion"):
        value = annotate.get(key)
        if value in (None, "", [], 0):
            continue
        value = ",".join(map(str, value)) if isinstance(value, list) else " ".join(str(value).split())
        fields.append(f'{key}="{value}"' if " " in value else f"{key}={value}")
    recording = shlex.quote(str(plan.record)) if plan.record is not None else "<recording.hdf5>"
    manifest = _display(SCENE_MANIFESTS / f"{plan.workflow.scene}.yaml")
    return [
        f"# VLM grading of {plan.workflow.scene} recordings ({manifest} annotate): {' '.join(fields)}",
        f"#   uv run --project tools/annotator i4h-annotator --scene {plan.workflow.scene} offline {recording}",
    ]


def show(plan: Plan) -> None:
    env = " ".join(f"{key}={shlex.quote(value)}" for key, value in plan.env.items())
    for note in plan.notes:
        print(f"# {note}")
    for line in annotate_lines(plan):
        print(line)
    if plan.server:
        print(f"# policy server ({plan.workflow.name} {plan.mode}), started first and stopped after:")
        server_env = " ".join(f"{key}={shlex.quote(value)}" for key, value in plan.server_env.items())
        print(f"{server_env + ' ' if server_env else ''}{_quote(plan.server)}")
    print(f"# {plan.workflow.name} [{plan.mode}] as {plan.workflow.environment_class} ({plan.workflow.scene}):")
    print(f"{env + ' ' if env else ''}{_quote(native_command(plan))}")


#: ONNX Runtime threads per G1 whole-body-controller session on aarch64. By default ONNX Runtime
#: starts one per physical core, 72 per session on a DGX Station, for two small MLPs run on every
#: environment step; there push_cart stepped about 3x slower than on x86 (NVBug 7198525). The
#: patched Arena reads it (third_party/isaaclab_arena_wbc_onnx_threads.patch); an exported value wins.
ARM_ORT_INTRA_OP_THREADS = "4"


def _arena_env(extra: dict[str, str]) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    env.update(extra)
    if platform.machine() == "aarch64":
        env.setdefault("I4H_ORT_INTRA_OP_THREADS", ARM_ORT_INTRA_OP_THREADS)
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
    except PermissionError:
        pass  # another user's process (a reused PID): running, and never ours
    stat = _stat(pid)
    return stat is None or stat[0] != "Z"


def _group_running(pgid: int) -> bool:
    """Whether any process of group ``pgid`` is still running, zombies aside: an exited
    process stays in its group until its parent, or whoever inherited it, reaps it."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass  # a group of another user's processes (a reused PGID): running, and never ours
    if not Path("/proc/self/stat").exists():
        return True
    for entry in Path("/proc").iterdir():
        stat = _stat(entry.name) if entry.name.isdigit() else None
        if stat is not None and stat[2] == str(pgid) and stat[0] != "Z":
            return True
    return False


def _start_time(pid: int) -> str | None:
    """When ``pid`` started, in clock ticks since boot (``/proc/<pid>/stat`` field 22).
    It stays the same across exec and changes when the PID is given to another process."""
    stat = _stat(pid)
    return stat[19] if stat and len(stat) > 19 else None


def _is_ours(pid: int, start: str | None) -> bool:
    """Whether ``pid`` is still the process recorded with start time ``start``."""
    return start is not None and _start_time(pid) == start


def _group_is_ours(pgid: int, start: str | None) -> bool:
    """Whether group ``pgid`` is still the one recorded: its leader exists, alive or a
    zombie, with the recorded start time."""
    return _is_ours(pgid, start)


def _valid_name(name: str) -> bool:
    return re.fullmatch(r"[A-Za-z0-9_-]+", name) is not None


#: One pid file per launcher, ``<name>.<pid>``, with one record per line:
#: ``launcher <pid> <start time>`` (none for a visualizer) and ``group <pgid> <start time>``.
#: A file of bare PIDs, one per line, was written before start times were recorded.
PidRecord = tuple[int, str | None]


def _write_pid_file(path: Path, launcher: PidRecord | None, groups: list[PidRecord]) -> None:
    """Publish ``path`` whole: written beside it under ``.tmp/``, which stop.sh never reads,
    then renamed into place."""
    lines = [f"launcher {launcher[0]} {launcher[1]}"] if launcher else []
    lines += [f"group {pid} {start}" for pid, start in groups]
    temporary = path.parent / ".tmp" / path.name
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text("".join(f"{line}\n" for line in lines))
    os.replace(temporary, path)


def _read_pid_file(path: Path) -> tuple[PidRecord | None, list[PidRecord], bool]:
    """(launcher, groups, legacy). Raises ValueError for a line it cannot read."""
    lines = path.read_text().split("\n")
    lines = [line.strip() for line in lines if line.strip()]
    if lines and all(line.isdigit() for line in lines):
        suffix = path.name.rpartition(".")[2]
        return ((int(suffix), None) if suffix.isdigit() else None), [(int(line), None) for line in lines], True
    launcher = None
    groups: list[PidRecord] = []
    for line in lines:
        fields = line.split()
        if len(fields) != 3 or fields[0] not in ("launcher", "group") or not fields[1].isdigit():
            raise ValueError(f"{path.name}: unreadable record {line!r}")
        record = (int(fields[1]), None if fields[2] == "None" else fields[2])
        if fields[0] == "launcher":
            launcher = record
        else:
            groups.append(record)
    return launcher, groups, False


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
    python = ROOT / "arena/.venv/bin/python"
    try:
        return subprocess.check_output(
            [
                str(python),
                "-c",
                "from i4h_common.numerical_source import imported_numerical_revision; "
                "print(imported_numerical_revision())",
            ],
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        detail = (getattr(error, "stderr", None) or str(error)).strip().splitlines()[-1]
        raise UsageError(f"cannot identify imported Numerical Sim source: {detail}; run ./setup.sh") from error


def installed_workflows_source() -> str:
    python = ROOT / "arena/.venv/bin/python"
    try:
        return subprocess.check_output(
            [
                str(python),
                "-c",
                "import sys; from i4h_common.numerical_source import workflows_source_sha256; "
                "print(workflows_source_sha256(sys.argv[1]))",
                str(ROOT),
            ],
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        detail = (getattr(error, "stderr", None) or str(error)).strip().splitlines()[-1]
        raise UsageError(f"cannot identify imported Workflows source: {detail}; run ./setup.sh") from error


def _write_profile_metadata(plan: Plan) -> None:
    """Keep the capture's requested identity beside its report, without requiring recording."""
    if "I4H_NSYS_WARMUP" not in plan.env:
        return
    path = plan.run_dir / "profile.json"
    payload = {
        "workflow": plan.workflow.name,
        "mode": plan.mode,
        "warmup_steps": int(plan.env["I4H_NSYS_WARMUP"]),
    }
    try:
        with path.open("x") as stream:
            json.dump(payload, stream, indent=2)
            stream.write("\n")
    except FileExistsError:
        raise UsageError(f"profiling metadata already exists: {path}; choose a new --run-dir") from None


def _check_recorded_sampling(source: Path, recorded: Any, sampling: dict[str, bool]) -> None:
    """Refuse to append to a recording made with the other fluoroscopy sampling: the pixels differ."""
    requested = sampling["fluoro_hardware_sampling"]
    if bool(recorded) != requested:
        raise UsageError(
            f"{source}: conflicting fluoro_hardware_sampling provenance (recorded {bool(recorded)!r}, "
            f"requested {requested!r}); "
            + ("pass --fluoro-hardware-sampling" if recorded else "omit --fluoro-hardware-sampling")
            + " to append, or choose a new --record file and --run-dir"
        )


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
        # physics_backend is written by the simulator once it builds the environment
        # (i4h_arena.physics_provenance); a run.json without it means the run never got that
        # far, not the scene default.
        existing.pop("physics_backend", None)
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
                "workflows_source_sha256": installed_workflows_source()
                if plan.catheter_backend == "numerical"
                else None,
                "continuation_schema_version": CONTINUATION_SCHEMA,
                "numerical_sim_revision": installed_numerical_revision()
                if plan.catheter_backend == "numerical"
                else None,
            }
            for key, value in provenance.items():
                if key in existing and existing[key] != value:
                    raise UsageError(
                        f"{metadata}: conflicting {key} provenance (recorded {existing[key]!r}, requested {value!r}); "
                        "use the recording's compatible older release, "
                        "or choose a new --run-dir and --record file"
                    )
        sampling = {}
        if plan.catheter_backend is not None and plan.fluoro_hardware_sampling is not None:
            sampling = {"fluoro_hardware_sampling": plan.fluoro_hardware_sampling}
            # Navigation metadata written before the key existed is software-sampled.
            if "fluoro_hardware_sampling" in existing or "catheter_backend" in existing:
                _check_recorded_sampling(metadata, existing.get("fluoro_hardware_sampling", False), sampling)
        if plan.record.is_file() and plan.catheter_backend is not None:
            from i4h_common.catheter_backend import recording_provenance

            native = recording_provenance(plan.record)
            if "catheter_backend" not in native and plan.catheter_backend == "numerical":
                raise UsageError(
                    "recorded solver is legacy (metadata-less recording), requested numerical; "
                    "use the recording's compatible older release or select a new --record file and --run-dir"
                )
            anatomy = {"patient_twin": patient, "patient_twin_sha256": patient_hash}
            if len(twins) > 1:
                anatomy.update(patient_twins=twin_paths, patient_twin_sha256s=twin_hashes)
            for key, value in {**provenance, **anatomy}.items():
                if key in native and native[key] != value:
                    raise UsageError(
                        f"{plan.record}: conflicting {key} provenance (recorded {native[key]!r}, requested {value!r}); "
                        "use the recording's compatible older release, "
                        "or choose a new --record file and --run-dir"
                    )
            if sampling:
                # Every recording without the key predates hardware sampling.
                _check_recorded_sampling(plan.record, native.get("fluoro_hardware_sampling", False), sampling)
            if plan.catheter_backend == "numerical" and not native.get("workflows_source_sha256"):
                raise UsageError(
                    "numerical recording lacks native Workflows source provenance; "
                    "use its original compatible release or choose a new recording"
                )
        payload = {
            **existing,
            **provenance,
            **sampling,
            "workflow": plan.workflow.name,
            "mode": plan.mode,
            "patient_twin": patient,
            "patient_twin_sha256": patient_hash,
            "recording": str(plan.record),
            "run_dir": str(plan.run_dir),
            "physics_preset": plan.presets,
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


def _child_env(plan: Plan) -> dict[str, str]:
    """The environment the simulator child starts with. A recording's child is told where its
    ``run.json`` is, so it can add what only the built environment knows (the fluoroscopy
    device, the physics backend)."""
    env = _arena_env({**plan.env, "I4H_RUN_DIR": str(plan.run_dir)})
    if plan.record is not None:
        env["I4H_RECORDING_METADATA"] = str(plan.record.parent / "run.json")
    return env


def _startup_guard() -> bool:
    """Whether run.sh starts the simulator again when Kit fails in its startup: on aarch64,
    where the driver crash of NVBug 7049218 happens, unless ``I4H_KIT_STARTUP_GUARD`` says."""
    value = os.environ.get(STARTUP_GUARD, "").strip()
    if value not in ("", "0", "1"):
        raise UsageError(f"{STARTUP_GUARD} must be 1 or 0, not {value!r}")
    return value == "1" if value else platform.machine() == "aarch64"


def _file_state(path: Path | None) -> tuple[int, int] | None:
    """A file's size and modification time, or None when it does not exist."""
    try:
        stat = path.stat() if path is not None else None
    except OSError:
        return None
    return (stat.st_size, stat.st_mtime_ns) if stat else None


def _startup_timeout() -> float:
    value = os.environ.get(STARTUP_TIMEOUT, "").strip()
    try:
        timeout = float(value) if value else STARTUP_TIMEOUT_S
    except ValueError:
        timeout = 0.0
    if not timeout > 0:
        raise UsageError(f"{STARTUP_TIMEOUT} must be a positive number of seconds, not {value!r}")
    return timeout


def _thread_count(pid: int) -> int | None:
    try:
        return len(os.listdir(f"/proc/{pid}/task"))
    except OSError:
        return None


def _wait_for_simulator(process: subprocess.Popen, stall_s: float | None, ready: Path | None = None) -> int | None:
    """Wait for the simulator to end and return its exit code; or, with ``stall_s``, return None
    once it has run ``STALLED_THREADS`` threads or fewer for that long while Kit starts (NVBug
    7042290). Kit has started once ``ready`` exists or the simulator has run more than
    ``STARTED_THREADS`` threads; from then on it is only waited for."""
    if stall_s is None:
        return process.wait()
    since = time.monotonic()
    while True:
        returncode = process.poll()
        if returncode is not None:
            return returncode
        threads = _thread_count(process.pid)
        if (threads is not None and threads > STARTED_THREADS) or (ready is not None and ready.exists()):
            return process.wait()
        now = time.monotonic()
        if threads is None or threads > STALLED_THREADS:
            since = now
        elif now - since >= stall_s:
            return None
        time.sleep(STARTUP_POLL_S)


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
    # A live session's listener is waited for on the first simulator; it is not restarted.
    guard = _startup_guard() and plan.mode != "live"
    stall_s = _startup_timeout() if guard else None
    _reserve_run_directory(plan)
    _write_profile_metadata(plan)
    _write_recording_metadata(plan)
    print(f"==> run dir {plan.run_dir}", flush=True)
    for note in plan.notes:
        print(f"==> {note}", flush=True)
    if plan.record is not None:
        plan.record.parent.mkdir(parents=True, exist_ok=True)
        print(f"==> recording {plan.record}", flush=True)
    _decline_telemetry()
    env = _child_env(plan)
    command = native_command(plan)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    pid_file = PID_DIR / f"{plan.workflow.name}.{os.getpid()}"
    pids: list[PidRecord] = []
    me = (os.getpid(), _start_time(os.getpid()))

    def remember(process: subprocess.Popen) -> None:
        # Read now: the child cannot be reaped, and its PID reused, before it is waited for.
        pids.append((process.pid, _start_time(process.pid)))
        _write_pid_file(pid_file, me, pids)

    def forget(process: subprocess.Popen) -> None:
        pids[:] = [record for record in pids if record[0] != process.pid]
        _write_pid_file(pid_file, me, pids)

    # Only Arena's policy runner imports i4h's environments after Kit has started; Isaac Lab's
    # record_demos.py and replay_demos.py import them before, so they never restart after a crash.
    ready = plan.run_dir / ".kit_started"
    retry_crash = guard and plan.output_dir is not None
    tool_env = {**env, KIT_READY_FILE: str(ready)} if retry_crash else env
    record_before = _file_state(plan.record)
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
        retries = 0
        while True:
            ready.unlink(missing_ok=True)
            tool = subprocess.Popen(command, cwd=ROOT, env=tool_env, start_new_session=True)
            remember(tool)
            if plan.mode == "live":
                _wait_for_port(8226, tool, plan.run_dir / "launcher.log")
                print("==> live listener ready on port 8226 (ownership verified)", flush=True)
            returncode = _wait_for_simulator(tool, stall_s, ready if retry_crash else None)
            if returncode is None:
                _stop_group(tool.pid, process=tool)
                if retries >= STARTUP_RETRIES or _file_state(plan.record) != record_before:
                    print(
                        f"!! the simulator {'again ' if retries else ''}made no progress for {stall_s:g} s after it "
                        "started; stopped it. "
                        "See TROUBLESHOOTING.md, 'Isaac Sim hangs while it starts'",
                        file=sys.stderr,
                        flush=True,
                    )
                    returncode = 124
                    break
                retries += 1
                print(
                    f"!! the simulator made no progress for {stall_s:g} s after it started, with "
                    f"{STALLED_THREADS} threads or fewer: the intermittent Kit plugin startup deadlock on "
                    "DGX Spark (NVBug 7042290); stopped it, starting it once more",
                    file=sys.stderr,
                    flush=True,
                )
                forget(tool)
                continue
            crashed_in_startup = (
                retry_crash
                and returncode in STARTUP_CRASH_CODES
                and not ready.exists()
                and _file_state(plan.record) == record_before
            )
            if not crashed_in_startup:
                break
            if retries >= STARTUP_RETRIES:
                print(
                    f"!! the simulator crashed again while Kit started (exit {returncode}); "
                    "see TROUBLESHOOTING.md, 'Isaac Sim exits 139 while it starts'",
                    file=sys.stderr,
                    flush=True,
                )
                break
            retries += 1
            print(
                f"!! the simulator crashed while Kit started (exit {returncode}), before the workflow ran: "
                "the intermittent NVIDIA driver crash in Kit's graphics startup on DGX Station and DGX Spark "
                "(NVBug 7049218); starting it once more",
                file=sys.stderr,
                flush=True,
            )
            _stop_group(tool.pid, process=tool)
            forget(tool)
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
        ready.unlink(missing_ok=True)
    summary = _summary(plan)
    if summary:
        print(f"==> {plan.workflow.name} [{plan.mode}]: {summary}", flush=True)
    # A tool ended by a signal exits as a shell reports it, 128 + the signal.
    return 128 - returncode if returncode < 0 else returncode


def _is_bridge_session(name: str, launcher: int) -> bool:
    """Whether ``launcher`` runs the live session local-agent/bridge.sh manages for scene ``name``."""
    try:
        managed = int((ROOT / ".run" / "local-agent-bridge" / f"{name}.pid").read_text())
        return managed in (launcher, os.getpgid(launcher))
    except (OSError, ValueError):
        return False


def stop(target: str) -> int:
    """Stop what this checkout's run.sh, train.sh and e2e visualizer started: all, or one name's.

    An entry is stopped only while its process is still the one recorded, by PID and start
    time; a PID the kernel has since given to another process is reported and left alone.

    The Local Agent's stop of a live session goes through bridge.sh, which keeps edits the user has
    not saved. It refused such a stop, and the agent then lost the edits with stop.sh (NVBug 7184853,
    WF-AI-078).
    """
    stopped = skipped = kept = 0
    for pid_file in sorted(PID_DIR.glob("*.*")) if PID_DIR.is_dir() else []:
        if pid_file.name.startswith(".") or not pid_file.is_file():
            continue  # .tmp/ holds pid files being written; stray dotfiles are not ours
        name, _, _ = pid_file.name.rpartition(".")
        if target != "all" and name != target:
            continue
        try:
            launcher, groups, legacy = _read_pid_file(pid_file)
        except (OSError, ValueError):
            print(f"removing unreadable pid file {pid_file.name}")
            pid_file.unlink(missing_ok=True)
            continue
        if legacy:
            # Without a start time nothing says these PIDs are still the ones recorded.
            alive = [pid for pid, _ in ([launcher] if launcher else []) + groups if _running(pid)]
            if alive:
                print(
                    f"{pid_file.name} predates start-time tracking; not stopping pid(s) {' '.join(map(str, alive))}."
                    " If they are this checkout's run, stop it with: kill -TERM <launcher pid>, or kill them by hand"
                )
                skipped += len(alive)
            pid_file.unlink(missing_ok=True)
            continue
        if (
            os.environ.get("I4H_LOCAL_AGENT") == "1"
            and launcher
            and _is_ours(*launcher)
            and _is_bridge_session(name, launcher[0])
        ):
            bridge = subprocess.run(["bash", str(ROOT / "local-agent" / "bridge.sh"), "stop", name], check=False)
            if bridge.returncode:
                kept += 1
            else:
                stopped += len(groups)
                pid_file.unlink(missing_ok=True)
            continue
        ours = []
        for pgid, start in groups:
            if _group_is_ours(pgid, start):
                ours.append((pgid, start))
            elif _group_running(pgid):
                print(
                    f"skipping process group {pgid} (from {pid_file.name}): "
                    "it is no longer the process this checkout started"
                )
                skipped += 1
        # The launcher stops what it started, as on Ctrl+C, and reports the episodes so far.
        # Whatever is left after it exits, or if it is gone, is stopped here.
        if launcher and _is_ours(*launcher):
            with contextlib.suppress(ProcessLookupError):
                os.kill(launcher[0], signal.SIGTERM)
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and _running(launcher[0]):
                time.sleep(0.5)
        elif launcher and _running(launcher[0]):
            print(
                f"skipping pid {launcher[0]} (from {pid_file.name}): it is no longer the process this checkout started"
            )
            skipped += 1
        for pgid, start in reversed(ours):
            # Checked again: the launcher may have taken up to a minute to exit.
            if _group_is_ours(pgid, start):
                _stop_group(pgid, grace_s=10.0)
            elif _group_running(pgid):
                print(
                    f"skipping process group {pgid}: its leader exited or was replaced; "
                    "stop its processes by hand if they are yours"
                )
        stopped += len(ours)
        pid_file.unlink(missing_ok=True)
    print(f"stopped {stopped} process group(s)")
    if skipped:
        entries = "entry that no longer belongs" if skipped == 1 else "entries that no longer belong"
        print(f"skipped {skipped} stale {entries} to this checkout")
    return 1 if kept else 0


#: Grace after SIGINT x5 (10 s) before SIGKILL: SIGTERM then waits this long, so a tracked
#: trainer is down by about 25 s. Callers such as scripts/liver_rl_minimal.py SIGKILL our
#: group 30 s after their SIGTERM.
TRACK_GRACE_S = 15.0


def tracked(name: str, command: list[str]) -> int:
    """Run ``command`` in its own session, recorded under ``.run/pids.d/`` as ``name``, as
    run.sh runs its tools: Ctrl+C, SIGTERM (stop.sh) or SIGHUP stops its whole group."""
    if not _valid_name(name):
        raise UsageError(f"track: invalid name {name!r} (letters, digits, '_' and '-')")
    if not command:
        raise UsageError("track: no command given")
    received: list[int] = []

    def on_signal(signum: int, _frame: Any) -> None:
        received.append(signum)
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    # A dropped SSH session stops the trainer as before; nohup keeps it running as before.
    if signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:
        signal.signal(signal.SIGHUP, on_signal)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    pid_file = PID_DIR / f"{name}.{os.getpid()}"
    child = None
    interrupted = False
    try:
        child = subprocess.Popen(command, start_new_session=True)
        _write_pid_file(pid_file, (os.getpid(), _start_time(os.getpid())), [(child.pid, _start_time(child.pid))])
        returncode = child.wait()
    except KeyboardInterrupt:
        interrupted = True
        returncode = 128 + (received[0] if received else signal.SIGINT)  # as a shell reports the signal
    except FileNotFoundError as error:
        print(f"train.sh: {error}", file=sys.stderr)
        returncode = 127
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        if interrupted:
            with contextlib.suppress(OSError):
                print("!! interrupted; stopping what this run started", file=sys.stderr, flush=True)
        if child is not None:
            _stop_group(child.pid, grace_s=TRACK_GRACE_S, process=child)
        pid_file.unlink(missing_ok=True)
    return 128 - returncode if returncode < 0 else returncode


def register(name: str, pid: int) -> int:
    """Record process group ``pid``, started elsewhere (viz.sh), so that stop.sh stops it."""
    if not _valid_name(name):
        raise UsageError(f"register: invalid name {name!r} (letters, digits, '_' and '-')")
    if not _running(pid):
        print(f"register: pid {pid} is not running", file=sys.stderr)
        return 1
    try:
        leads_group = os.getpgid(pid) == pid
    except ProcessLookupError:
        leads_group = False
    if not leads_group:
        print(f"register: pid {pid} does not lead its own process group", file=sys.stderr)
        return 1
    PID_DIR.mkdir(parents=True, exist_ok=True)
    _write_pid_file(PID_DIR / f"{name}.{pid}", None, [(pid, _start_time(pid))])
    return 0


def unregister(pid: int) -> int:
    """Remove the entries ``register`` wrote for ``pid``, once whoever started it stopped it."""
    for pid_file in PID_DIR.glob(f"*.{pid}") if PID_DIR.is_dir() else []:
        if pid_file.name.startswith(".") or not pid_file.is_file():
            continue
        try:
            launcher, groups, legacy = _read_pid_file(pid_file)
        except (OSError, ValueError):
            continue
        if not legacy and launcher is None and [group for group, _ in groups] == [pid]:
            pid_file.unlink(missing_ok=True)
    return 0


def _pid_argument(value: str) -> int:
    if not value.isdigit():
        raise UsageError(f"not a pid: {value!r}")
    return int(value)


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
            # Inspecting commands needs only common, even when Arena is not installed yet.
            show(plan(argv[1:], check_hardware=False))
            return 0
        if argv[0] == "stop":
            return stop(argv[1] if len(argv) > 1 else "all")
        # Internal, for train.sh and viz.sh; not in the usage text.
        if argv[0] == "track":
            if len(argv) < 4 or argv[2] != "--":
                raise UsageError("usage: track <name> -- <command...>")
            return tracked(argv[1], argv[3:])
        if argv[0] == "register":
            if len(argv) != 3:
                raise UsageError("usage: register <name> <pid>")
            return register(argv[1], _pid_argument(argv[2]))
        if argv[0] == "unregister":
            if len(argv) != 2:
                raise UsageError("usage: unregister <pid>")
            return unregister(_pid_argument(argv[1]))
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
  ./stop.sh [all | <workflow> | rl-<workflow>]
                                        stop what run.sh, train.sh and the e2e visualizer started in this checkout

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
  --fluoro-resolution N     square fluoroscopy detector edge in pixels (default 1024; keyboard teleop is tuned at 1024)
  --vessel-contrast         the contrast-filled vessel follows the deformable vessel (patient twins)
  --hu-to-mu PRESET         interventional or linear HU-to-attenuation preset for patient twins
  --fluoro-hardware-sampling  march the patient CT with hardware texture filtering (faster, slightly
                            different pixels; recorded, and replays follow the recording)
  --cloudxr-env PATH        start CloudXR with this environment file for XR teleop
  --nsys-range              open an Nsight capture range over steady-state steps, for
                            nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop
                            (not teleop or replay)
  --nsys-warmup N           steps to skip before that capture opens (default 20)
  --dry-run                 print the commands instead of running them
  -- ARGS                   passed on after the environment name
"""


def usage():
    from i4h_common.catheter_backend import backend_help

    return USAGE.replace("{backend_help()}", backend_help())


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
