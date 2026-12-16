# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lightweight RL profile loading; safe before a trainer or simulator starts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from i4h_rl.backend_loader import BACKEND_MODULES

FLUORO_DEVICES = ("cuda", "vulkan")
CATHETER_BACKENDS = ("numerical", "legacy")


class ProfileError(ValueError):
    """An RL training profile is incomplete or inconsistent."""


@dataclass(frozen=True, slots=True)
class SimulationProfile:
    """Simulator launch facts shared by trainer backends."""

    env_spacing: float
    presets: str
    enable_cameras: bool
    #: Slang device for patient-CT fluoroscopy, or ``None`` for the simulator's default.
    fluoro_device: str | None = None
    #: Square fluoroscopy detector edge in pixels, or ``None`` for the scene's.
    #: Checkpoint validation through ``run.sh`` should pass the same ``--fluoro-resolution``.
    fluoro_resolution: int | None = None
    #: March the patient CT with hardware texture filtering: faster, slightly different pixels.
    #: Checkpoint validation through ``run.sh`` should pass ``--fluoro-hardware-sampling`` to match.
    fluoro_hardware_sampling: bool = False
    #: Navigation catheter solver, or ``None`` for a scene without a catheter.
    #: Checkpoint validation through ``run.sh`` has to select the same solver.
    catheter_backend: str | None = None


@dataclass(frozen=True, slots=True)
class ResourceProfile:
    """Physical GPU placement for isolated RLinf processes."""

    model_gpu: str
    simulator_gpu: str
    allow_shared_gpu: bool


@dataclass(frozen=True, slots=True)
class RLProfile:
    schema_version: int
    workflow: str
    scene: str
    trainer: str
    algorithm: str
    adapter_module: str | None
    #: Repo-relative interpreter hosting the policy stack this profile trains.
    #: A GR00T generation is pinned per task venv, so profiles on different
    #: generations cannot share one runtime. ``None`` keeps the N1.5 default.
    model_runtime: str | None
    #: Whether this scene needs ``--patient-twin`` to produce a trainable
    #: environment. The catheter does: its route, target, and lumen widths all
    #: come from the twin, and without one the embodiment publishes no
    #: observation, event, reward, or termination config at all. Declaring it
    #: turns that into one refusal up front instead of a missing-key failure
    #: raised by the adapter after Isaac Sim has finished starting.
    requires_patient_twin: bool
    trainer_config: Path
    train_task_id: str
    eval_task_id: str
    task_description: str
    action_dof: int
    policy_action_dof: int
    cameras: tuple[str, ...]
    state_dof: int
    default_num_envs: int
    default_epochs: int
    simulation: SimulationProfile
    resources: ResourceProfile | None

    @classmethod
    def load(cls, path: Path) -> RLProfile:
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ProfileError(f"cannot read RL profile {path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ProfileError(f"{path}: expected a YAML mapping")

        allowed = {
            "schema_version",
            "workflow",
            "scene",
            "trainer",
            "algorithm",
            "adapter_module",
            "model_runtime",
            "requires_patient_twin",
            "trainer_config",
            "train_task_id",
            "eval_task_id",
            "task_description",
            "action_dof",
            "policy_action_dof",
            "state_dof",
            "cameras",
            "default_num_envs",
            "default_epochs",
            "simulation",
            "resources",
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ProfileError(f"{path}: unknown fields: {', '.join(unknown)}")

        def need(name: str, expected: type) -> Any:
            value = raw.get(name)
            if isinstance(value, bool) and expected in {int, float}:
                raise ProfileError(f"{path}: {name} must be {expected.__name__}")
            if not isinstance(value, expected) or (expected is str and not value.strip()):
                raise ProfileError(f"{path}: {name} must be {expected.__name__}")
            return value

        schema_version = need("schema_version", int)
        if schema_version != 1:
            raise ProfileError(f"{path}: unsupported schema_version {schema_version}; expected 1")
        workflow = need("workflow", str)
        if path.stem != workflow:
            raise ProfileError(f"{path}: filename must match workflow {workflow!r}")

        trainer_config = (path.parent / need("trainer_config", str)).resolve()
        if not trainer_config.is_file():
            raise ProfileError(f"{path}: trainer config does not exist: {trainer_config}")
        action_dof = int(need("action_dof", int))
        policy_action_dof = int(need("policy_action_dof", int))
        state_dof = int(need("state_dof", int))
        if action_dof <= 0 or policy_action_dof <= 0 or state_dof <= 0:
            raise ProfileError(f"{path}: action/state dimensions must be positive")
        if policy_action_dof > action_dof:
            raise ProfileError(f"{path}: policy_action_dof cannot exceed action_dof")
        cameras = need("cameras", list)
        if any(not isinstance(camera, str) or not camera for camera in cameras):
            raise ProfileError(f"{path}: cameras must be a string list")
        if len(cameras) != len(set(cameras)):
            raise ProfileError(f"{path}: cameras must not contain duplicates")
        trainer = need("trainer", str)
        if trainer not in BACKEND_MODULES:
            raise ProfileError(f"{path}: unsupported trainer {trainer!r}")
        adapter_module = raw.get("adapter_module")
        if adapter_module is not None:
            if not isinstance(adapter_module, str) or not adapter_module.strip():
                raise ProfileError(f"{path}: adapter_module must be a non-empty import path")
            if any(not part.isidentifier() for part in adapter_module.split(".")):
                raise ProfileError(f"{path}: invalid adapter_module import path {adapter_module!r}")
        if trainer == "rlinf" and not adapter_module:
            raise ProfileError(f"{path}: RLinf profiles require adapter_module")
        model_runtime = raw.get("model_runtime")
        if model_runtime is not None and (not isinstance(model_runtime, str) or not model_runtime.strip()):
            raise ProfileError(f"{path}: model_runtime must be a non-empty path")
        requires_patient_twin = raw.get("requires_patient_twin", False)
        if not isinstance(requires_patient_twin, bool):
            raise ProfileError(f"{path}: requires_patient_twin must be bool")
        if trainer_config.suffix != ".yaml":
            raise ProfileError(f"{path}: trainer_config must be a .yaml file")
        default_num_envs = int(need("default_num_envs", int))
        default_epochs = int(need("default_epochs", int))
        if default_num_envs <= 0 or default_epochs <= 0:
            raise ProfileError(f"{path}: default_num_envs and default_epochs must be positive")

        simulation_raw = need("simulation", dict)
        simulation_unknown = sorted(
            set(simulation_raw)
            - {
                "env_spacing",
                "presets",
                "enable_cameras",
                "fluoro_device",
                "fluoro_resolution",
                "fluoro_hardware_sampling",
                "catheter_backend",
            }
        )
        if simulation_unknown:
            raise ProfileError(f"{path}: unknown simulation fields: {', '.join(simulation_unknown)}")
        env_spacing = simulation_raw.get("env_spacing")
        if isinstance(env_spacing, bool) or not isinstance(env_spacing, int | float) or env_spacing <= 0:
            raise ProfileError(f"{path}: simulation.env_spacing must be positive")
        presets = simulation_raw.get("presets")
        if not isinstance(presets, str) or not presets.strip():
            raise ProfileError(f"{path}: simulation.presets must be a non-empty string")
        enable_cameras = simulation_raw.get("enable_cameras")
        if not isinstance(enable_cameras, bool):
            raise ProfileError(f"{path}: simulation.enable_cameras must be bool")
        if cameras and not enable_cameras:
            raise ProfileError(f"{path}: camera observations require simulation.enable_cameras=true")
        fluoro_device = simulation_raw.get("fluoro_device")
        if fluoro_device is not None and fluoro_device not in FLUORO_DEVICES:
            raise ProfileError(f"{path}: simulation.fluoro_device must be one of {', '.join(FLUORO_DEVICES)}")
        fluoro_resolution = simulation_raw.get("fluoro_resolution")
        if fluoro_resolution is not None:
            if isinstance(fluoro_resolution, bool) or not isinstance(fluoro_resolution, int) or fluoro_resolution <= 0:
                raise ProfileError(f"{path}: simulation.fluoro_resolution must be a positive pixel count")
            if trainer != "rlinf":
                raise ProfileError(f"{path}: simulation.fluoro_resolution is only supported for RLinf profiles")
            if "fluoroscopy" not in cameras:
                raise ProfileError(f"{path}: simulation.fluoro_resolution needs the fluoroscopy camera")
        fluoro_hardware_sampling = simulation_raw.get("fluoro_hardware_sampling", False)
        if not isinstance(fluoro_hardware_sampling, bool):
            raise ProfileError(f"{path}: simulation.fluoro_hardware_sampling must be bool")
        if fluoro_hardware_sampling:
            if trainer != "rlinf":
                raise ProfileError(f"{path}: simulation.fluoro_hardware_sampling is only supported for RLinf profiles")
            if "fluoroscopy" not in cameras:
                raise ProfileError(f"{path}: simulation.fluoro_hardware_sampling needs the fluoroscopy camera")
        catheter_backend = simulation_raw.get("catheter_backend")
        if catheter_backend is not None and catheter_backend not in CATHETER_BACKENDS:
            raise ProfileError(f"{path}: simulation.catheter_backend must be one of {', '.join(CATHETER_BACKENDS)}")

        navigation_scene = need("scene", str) in ("endoluminal_navigation", "endoluminal_navigation_arm")
        if navigation_scene and catheter_backend is None:
            raise ProfileError(f"{path}: navigation profiles require explicit simulation.catheter_backend")
        if not navigation_scene and catheter_backend is not None:
            raise ProfileError(f"{path}: simulation.catheter_backend applies only to navigation scenes")
        if navigation_scene and catheter_backend == "legacy":
            from i4h_common.catheter_backend import resolve_backend

            try:
                resolve_backend(catheter_backend, scene=raw["scene"])
            except ValueError as error:
                raise ProfileError(f"{path}: {error}") from error

        resources_raw = raw.get("resources")
        resources = None
        if resources_raw is not None:
            if trainer != "rlinf":
                raise ProfileError(f"{path}: resources is only supported for RLinf profiles")
            if not isinstance(resources_raw, dict):
                raise ProfileError(f"{path}: resources must be dict")
            resource_unknown = sorted(set(resources_raw) - {"model_gpu", "simulator_gpu", "allow_shared_gpu"})
            if resource_unknown:
                raise ProfileError(f"{path}: unknown resources fields: {', '.join(resource_unknown)}")
            model_gpu = resources_raw.get("model_gpu")
            simulator_gpu = resources_raw.get("simulator_gpu")
            allow_shared_gpu = resources_raw.get("allow_shared_gpu", False)
            if not isinstance(model_gpu, str) or not model_gpu.strip():
                raise ProfileError(f"{path}: resources.model_gpu must be a non-empty string")
            if not isinstance(simulator_gpu, str) or not simulator_gpu.strip():
                raise ProfileError(f"{path}: resources.simulator_gpu must be a non-empty string")
            if not isinstance(allow_shared_gpu, bool):
                raise ProfileError(f"{path}: resources.allow_shared_gpu must be bool")
            if model_gpu == simulator_gpu and not allow_shared_gpu:
                raise ProfileError(
                    f"{path}: identical model and simulator GPUs require resources.allow_shared_gpu=true"
                )
            resources = ResourceProfile(
                model_gpu=model_gpu.strip(),
                simulator_gpu=simulator_gpu.strip(),
                allow_shared_gpu=allow_shared_gpu,
            )
        return cls(
            schema_version=schema_version,
            workflow=workflow,
            scene=need("scene", str),
            trainer=trainer,
            algorithm=need("algorithm", str),
            adapter_module=adapter_module,
            model_runtime=model_runtime,
            requires_patient_twin=requires_patient_twin,
            trainer_config=trainer_config,
            train_task_id=need("train_task_id", str),
            eval_task_id=need("eval_task_id", str),
            task_description=need("task_description", str),
            action_dof=action_dof,
            policy_action_dof=policy_action_dof,
            cameras=tuple(cameras),
            state_dof=state_dof,
            default_num_envs=default_num_envs,
            default_epochs=default_epochs,
            simulation=SimulationProfile(
                env_spacing=float(env_spacing),
                presets=presets,
                enable_cameras=enable_cameras,
                fluoro_device=fluoro_device,
                fluoro_resolution=fluoro_resolution,
                fluoro_hardware_sampling=fluoro_hardware_sampling,
                catheter_backend=catheter_backend,
            ),
            resources=resources,
        )


def profile_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "profiles"


def available_profiles() -> dict[str, Path]:
    profiles: dict[str, Path] = {}
    for path in sorted(profile_dir().glob("*.yaml")):
        profile = RLProfile.load(path)
        if profile.workflow in profiles:
            raise ProfileError(f"duplicate RL profile for {profile.workflow!r}")
        profiles[profile.workflow] = path
    return profiles


def load_profile(workflow: str) -> RLProfile:
    profiles = available_profiles()
    try:
        return RLProfile.load(profiles[workflow])
    except KeyError as exc:
        known = ", ".join(sorted(profiles)) or "none"
        raise ProfileError(f"workflow {workflow!r} has no RL profile; available: {known}") from exc
