# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every i4h scene as an IsaacLab-Arena external environment.

Arena's runners load one external environment per run, named by its class path and
selected by its scene name::

    python -m isaaclab_arena.evaluation.policy_runner --policy_type zero_action --num_steps 100 \\
        --external_environment_class_path i4h_arena.environments:SoarmScissors soarm_scissors

Isaac Lab's scripts reach the same classes through Arena's registration callback::

    python third_party/IsaacLab-0e073af/scripts/tools/replay_demos.py \\
        --external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback \\
        --external_environment_class_path i4h_arena.environments:SoarmScissors --task soarm_scissors \\
        --dataset_file demos.hdf5

The class for scene ``soarm_scissors`` is ``SoarmScissors``: the scene name in CamelCase.
"""

from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
from typing import Any

from isaaclab_arena_environments.example_environment_base import ExampleEnvironmentBase

from i4h_arena.scenes.base import load_scene, scene_class, scene_specs

# Arena's policy runner imports this module only once Kit has started. run.sh's startup guard
# names a file here so that it can tell a crash in Kit's startup, which it starts again
# (NVBug 7049218), from one in the run.
if os.environ.get("I4H_KIT_READY_FILE"):
    try:
        Path(os.environ["I4H_KIT_READY_FILE"]).touch()
    except OSError:
        pass

#: Recorder terms that store observations, which a run records only into a requested dataset.
OBSERVATION_RECORDER_TERMS = (
    "record_pre_step_flat_policy_observations",
    "record_pre_step_flat_camera_observations",
    "record_fluoroscopy_frames",
    "record_joint_pos",
    "record_i4h_initial",
    "record_navigation_initial_state",
    "record_navigation_provenance",
    "record_aorta_diagnostics",
    "record_catheter_diagnostics",
)


#: The scene behind each environment built in this process, for its operator UI (see i4h_arena.ui.live).
_LIVE_SCENES: dict[str, Any] = {}


def live_scene(name: str) -> Any | None:
    """The scene a running environment was built from, by scene name."""
    return _LIVE_SCENES.get(name)


class SceneEnvironment(ExampleEnvironmentBase):
    """An i4h scene, built by its :class:`~i4h_arena.scenes.base.Scene` from the parsed CLI."""

    #: The scene name, which is also the Arena environment name and the gym id.
    name: str = ""

    def get_env(self, args_cli: argparse.Namespace) -> Any:
        scene = load_scene(self.name, args_cli)
        # Arena's runners parse the environment's options only after Kit starts, so run.sh refuses
        # this first; this check covers the runners when they are called directly.
        max_envs = getattr(scene.spec, "max_envs", None)
        num_envs = getattr(args_cli, "num_envs", None) or 1
        if max_envs is not None and num_envs > max_envs:
            raise ValueError(f"{self.name} supports {max_envs} environment(s) per session, not {num_envs}")
        _LIVE_SCENES[self.name] = scene
        arena_env = scene.arena_environment()
        tune = arena_env.env_cfg_callback

        # The workflow scene's own settings come last, as they did after the runner's build.
        # RL registers scenes through ``arena_environment`` directly and keeps the cfg without them.
        def env_cfg_callback(env_cfg: Any) -> Any:
            env_cfg = tune(env_cfg)
            scene.configure_env_cfg(env_cfg)
            recorders = getattr(env_cfg, "recorders", None)
            # The scene has now replaced the physics it needs (Newton for the catheter, numerical
            # and tablecloth scenes); Arena only asserts the class from here on.
            from i4h_arena.physics_provenance import (  # noqa: PLC0415
                physics_backend_of,
                requested_preset,
                update_run_metadata,
            )

            backend = physics_backend_of(env_cfg)
            preset = requested_preset(args_cli)
            physics = getattr(env_cfg.sim, "physics", None)
            print(f"[i4h] physics backend: {backend or f'unknown ({type(physics).__name__})'}", flush=True)
            metadata = os.environ.get("I4H_RECORDING_METADATA")
            if metadata:
                try:
                    update_run_metadata(Path(metadata), physics_preset=preset, physics_backend=backend)
                except (OSError, ValueError) as error:
                    print(f"[i4h] warning: could not record the physics backend in {metadata}: {error}", flush=True)
            if recorders is not None:
                from i4h_arena.embodiments.recorders import PhysicsBackendRecorderCfg  # noqa: PLC0415

                # Kept without a requested dataset too: the run's metrics/ files then carry it.
                recorders.record_physics_backend = PhysicsBackendRecorderCfg(preset=preset, backend=backend)
            # Time out after the scene manifest's step budget, the one its workflows were
            # validated against, counted in this env's own control steps. Isaac Lab rounds the
            # episode length up to whole steps, so half a step short lands exactly on the budget.
            steps = getattr(args_cli, "episode_steps", None) or scene.spec.max_steps
            env_cfg.episode_length_s = (steps - 0.5) * env_cfg.sim.dt * env_cfg.decimation
            _ensure_time_out(env_cfg)
            if getattr(args_cli, "enable_cameras", False):
                # Render the reset scene before the first observation, as Isaac Lab's camera
                # tasks do; otherwise the first frames after a reset show the previous episode.
                env_cfg.num_rerenders_on_reset = max(env_cfg.num_rerenders_on_reset, 3)
            run_directory = os.environ.get("I4H_RUN_DIR")
            if run_directory:
                env_cfg.sim.log_dir = str(Path(run_directory) / "simulator_logs")
                if recorders is not None and getattr(args_cli, "recorder_dataset_export_dir_path", None) is None:
                    recorders.dataset_export_dir_path = str(Path(run_directory) / "metrics")
            if getattr(env_cfg, "events", None) is not None:
                from isaaclab.managers import EventTermCfg  # noqa: PLC0415

                from i4h_arena.ui import live  # noqa: PLC0415

                # Registers the running env for teleoperation devices and opens the scene's
                # sensor panels when Kit has a window.
                env_cfg.events.i4h_live_ui = EventTermCfg(
                    func=live.attach, mode="startup", params={"scene_name": self.name}
                )
            if getattr(getattr(env_cfg, "observations", None), "camera_obs", None) is None:
                # Arena's demo recorder reads its camera group, which an embodiment observing its
                # cameras in the policy group lacks. Isaac Lab's record_demos.py then records
                # what the policy runner records into a dataset: the embodiment's own terms.
                env_cfg.demo_recorder_config = copy.deepcopy(recorders)
            demo = getattr(env_cfg, "demo_recorder_config", None)
            if (
                demo is not None
                and demo is not recorders
                and hasattr(demo, "dataset_export_dir_path")
                and getattr(demo, "record_physics_backend", None) is None
            ):
                # Arena's own camera demo recorder, which record_demos.py records with.
                from i4h_arena.embodiments.recorders import PhysicsBackendRecorderCfg  # noqa: PLC0415

                demo.record_physics_backend = PhysicsBackendRecorderCfg(preset=preset, backend=backend)
            joints = getattr(recorders, "record_joint_pos", None)
            if joints is not None and hasattr(demo, "dataset_export_dir_path"):
                # Arena's camera demo recorder has no obs/joint_pos, which the dataset converter
                # reads as the state. Record it with the embodiment's own term.
                if getattr(demo, "record_joint_pos", None) is None:
                    demo.record_joint_pos = copy.deepcopy(joints)
            if getattr(args_cli, "recorder_dataset_export_dir_path", None) is None and recorders is not None:
                # Arena records episode results independently of observation datasets. The
                # observations, camera frames included, are worth recording only into a dataset
                # someone asked for: Isaac Lab writes them at full size, compressed, at each reset.
                from i4h_arena.embodiments.recorders import CameraImageRecorderCfg  # noqa: PLC0415

                for term in OBSERVATION_RECORDER_TERMS:
                    if hasattr(recorders, term):
                        setattr(recorders, term, None)
                # Camera terms are named after the embodiment's cameras (with_camera_images).
                for term, cfg in list(vars(recorders).items()):
                    if isinstance(cfg, CameraImageRecorderCfg):
                        setattr(recorders, term, None)
            return env_cfg

        arena_env.env_cfg_callback = env_cfg_callback
        return arena_env

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        spec = scene_specs()[cls.name]
        parser.add_argument(
            "--episode_steps",
            type=int,
            default=None,
            help=f"Episode length in control steps (default {spec.max_steps}).",
        )
        # Arena's builder reads these two by name; its runners do not expose them.
        parser.add_argument(
            "--recorder_dataset_export_dir_path",
            default=None,
            help="Directory the recorded HDF5 dataset is written to (Arena default /tmp/isaaclab/logs).",
        )
        parser.add_argument(
            "--recorder_dataset_filename",
            default=None,
            help="Recorded dataset file name without .hdf5 (Arena default dataset_<time>_rank<r>).",
        )
        scene_class(cls.name).add_cli_args(parser)


def _ensure_time_out(env_cfg: Any) -> None:
    """Give ``env_cfg`` Isaac Lab's ``time_out`` termination if it has no termination terms.

    An episode length only ends an episode through a ``time_out`` term. Arena adds one
    for a task that names ``timeout_s``, but a scene with no task (a new blank scene)
    gets Arena's ``NoTask`` and no terms at all, so its step budget would never end an
    episode and a policy run would never finish. A task that declares its own terms
    keeps them as they are, even without a time-out: liver_reach_retract passes
    ``timeout_s=None`` on purpose and ends its episodes through its own deadline.
    """
    terminations = getattr(env_cfg, "terminations", None)
    if terminations is None:
        return
    if any(term is not None for term in vars(terminations).values()):
        return
    from isaaclab.envs import mdp  # noqa: PLC0415
    from isaaclab.managers import TerminationTermCfg  # noqa: PLC0415

    terminations.time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)


def _class_name(scene: str) -> str:
    return "".join(part.capitalize() for part in scene.split("_"))


for _scene in scene_specs():
    globals()[_class_name(_scene)] = type(_class_name(_scene), (SceneEnvironment,), {"name": _scene})
