# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evaluate a workflow-owned RSL-RL checkpoint in Isaac Lab."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import sys
import traceback
from importlib import metadata
from pathlib import Path

from i4h_common.catheter_backend import backend_argument
from i4h_rl.profile import CATHETER_BACKENDS


def _parser() -> argparse.ArgumentParser:
    from isaaclab.app import AppLauncher
    from isaaclab_arena.cli.isaaclab_arena_cli import add_isaac_lab_cli_args, add_isaaclab_arena_cli_args

    parser = argparse.ArgumentParser(description=__doc__)
    AppLauncher.add_app_launcher_args(parser)
    add_isaac_lab_cli_args(parser)
    add_isaaclab_arena_cli_args(parser)
    parser.add_argument("--task", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--output", required=True)
    parser.add_argument("--export-policy", help="optional TorchScript policy.pt output path")
    parser.add_argument("--adapter-module", help="optional workflow adapter exposing evaluation_metrics(env)")
    parser.add_argument(
        "--patient-twin",
        action="append",
        default=None,
        help="patient-twin YAML used to construct the scene; repeat once per environment for one patient each",
    )
    parser.add_argument("--fluoro-backend", default=None)
    parser.add_argument("--fluoro-device", default=None)
    parser.add_argument(
        "--catheter-backend", dest="catheter_backend", choices=CATHETER_BACKENDS, type=backend_argument, default=None
    )
    parser.add_argument(
        "--hu-to-mu",
        choices=("interventional", "linear"),
        default=None,
        help="HU-to-attenuation preset for patient twins (default: interventional)",
    )
    return parser


def _metric_values(module_name: str | None, env) -> dict[str, object]:
    if not module_name:
        return {}
    adapter = importlib.import_module(module_name)
    evaluation_metrics = getattr(adapter, "evaluation_metrics", None)
    if not callable(evaluation_metrics):
        return {}
    values = evaluation_metrics(env)
    if not isinstance(values, dict) or any(not isinstance(name, str) or not name for name in values):
        raise TypeError(f"{module_name}.evaluation_metrics() must return a string-keyed mapping")
    return values


def _terminal_result(module_name, env, extras, env_id):
    if module_name:
        adapter = importlib.import_module(module_name)
        reader = getattr(adapter, "terminal_result", None)
        if callable(reader):
            return reader(extras, env_id)
    rows = [row for row in extras.get("terminal_results", []) if row["env_id"] == env_id]
    if rows:
        if len(rows) != 1:
            raise RuntimeError("duplicate terminal result")
        return dict(rows[0])
    # Legacy tasks still expose an explicit success term after autoreset.
    manager = getattr(env, "termination_manager", None)
    if manager is None or "success" not in manager.active_terms:
        raise RuntimeError("evaluation requires an explicit success term or pre-reset terminal result")
    return {"objective": "task_success", "success": bool(manager.get_term("success")[env_id].item())}


class PatientEpisodeQuota:
    """Spread the requested episodes evenly over environments that each hold their own patient.

    Environment ``i`` contributes ``episodes // num_envs`` episodes, one more for
    the first ``episodes % num_envs``. Without the quota a fast environment
    would fill the whole request before a slower patient finishes once.
    """

    def __init__(self, episodes: int, num_envs: int):
        if episodes < num_envs:
            raise ValueError(f"evaluating {num_envs} per-environment patients needs at least {num_envs} episodes")
        base, extra = divmod(episodes, num_envs)
        self.quotas = [base + (1 if env_id < extra else 0) for env_id in range(num_envs)]
        self.taken = [0] * num_envs

    def accept(self, env_id: int) -> bool:
        """Count an episode that ``env_id`` finished, unless its patient already has its share."""
        if self.taken[env_id] >= self.quotas[env_id]:
            return False
        self.taken[env_id] += 1
        return True


def main() -> int:
    from isaaclab.app import AppLauncher

    args = _parser().parse_args()
    if args.episodes < 1:
        raise SystemExit("--episodes must be positive")
    if args.num_envs < 1:
        raise SystemExit("--num-envs must be positive")

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise SystemExit(f"checkpoint does not exist: {checkpoint}")
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    launcher = AppLauncher(args)
    simulation_app = launcher.app
    try:
        # RSL-RL imports configclass as a submodule before Arena imports the
        # decorator. Restore the public package attribute for Arena config
        # declarations, matching the training registration callback.
        import isaaclab.utils as isaaclab_utils
        from isaaclab.utils.configclass import configclass

        isaaclab_utils.configclass = configclass

        import gymnasium as gym
        import torch
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
        from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
        from rsl_rl.runners import OnPolicyRunner

        from i4h_arena.scenes.base import load_scene
        from i4h_rl.artifacts import scene_patient_twin

        args.patient_twin = scene_patient_twin(args.patient_twin)
        args.episode_steps = 0
        args.no_cameras = True
        args.rl_observations = True
        args.rl_training_mode = False
        scene = load_scene(args.task, args)
        scene.configure_args(args)
        gym_id, env_cfg, *runtime_kwargs = scene.gym_spec()
        agent_cfg = load_cfg_from_registry(gym_id, "rsl_rl_cfg_entry_point")
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
        # Evaluation never updates; use the runtime's base PPO loader rather than
        # a training-only subclass that requires qualification and update callbacks.
        agent_cfg.algorithm.class_name = "rsl_rl.algorithms:PPO"
        env_cfg.scene.num_envs = args.num_envs
        # Evaluation writes its own result JSON. Embodiment and metric recorder
        # terms would otherwise export every episode to /tmp/isaaclab/logs.
        env_cfg.recorders = None

        raw_env = gym.make(gym_id, cfg=env_cfg, **(runtime_kwargs[0] if runtime_kwargs else {}))
        env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        if args.export_policy:
            export_policy = Path(args.export_policy).expanduser().resolve()
            export_policy.parent.mkdir(parents=True, exist_ok=True)
            runner.export_policy_to_jit(path=str(export_policy.parent), filename=export_policy.name)
            if not export_policy.is_file():
                raise RuntimeError(f"RSL-RL export did not create {export_policy}")
            if args.adapter_module:
                adapter = importlib.import_module(args.adapter_module)
                export_contract = getattr(adapter, "export_contract", None)
                if callable(export_contract):
                    export_contract(env.unwrapped, runner.alg.get_policy(), checkpoint, export_policy)
            print(f"exported TorchScript policy: {export_policy}")

        obs = env.get_observations()
        initial_metrics = _metric_values(args.adapter_module, env.unwrapped)
        metric_finals = {name: torch.zeros((env.num_envs,), device=env.device) for name in initial_metrics}
        metric_minima = {name: torch.full_like(value, float("inf")) for name, value in metric_finals.items()}
        metric_maxima = {name: torch.full_like(value, -float("inf")) for name, value in metric_finals.items()}
        episode_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        completed: list[dict[str, float | int | bool]] = []
        quota = PatientEpisodeQuota(args.episodes, env.num_envs) if isinstance(args.patient_twin, tuple) else None
        max_steps = env.max_episode_length * (args.episodes // env.num_envs + 2)

        with torch.inference_mode():
            for _ in range(max_steps):
                actions = policy(obs)
                obs, _, dones, extras = env.step(actions)
                episode_steps += 1
                current_metrics = _metric_values(args.adapter_module, env.unwrapped)
                if set(current_metrics) != set(metric_minima):
                    raise RuntimeError("evaluation metric names changed during an episode")
                for name, value in current_metrics.items():
                    if not isinstance(value, torch.Tensor) or value.shape != (env.num_envs,):
                        raise TypeError(f"evaluation metric {name!r} must be a tensor shaped ({env.num_envs},)")
                    metric_minima[name] = torch.minimum(metric_minima[name], value)
                    metric_maxima[name] = torch.maximum(metric_maxima[name], value)
                    metric_finals[name].copy_(value)
                done_ids = torch.nonzero(dones.bool(), as_tuple=False).flatten().tolist()
                for env_id in done_ids:
                    if quota is not None and not quota.accept(env_id):
                        continue
                    episode = _terminal_result(args.adapter_module, env.unwrapped, extras, env_id)
                    episode["steps"] = int(episode_steps[env_id].item())
                    # New hosts publish terminal values/extrema before autoreset. Legacy
                    # getters are retained as diagnostics with their sampling limitation.
                    for label, values in (("min", metric_minima), ("max", metric_maxima), ("final", metric_finals)):
                        episode.update(
                            {f"{label}_{name}": float(value[env_id].item()) for name, value in values.items()}
                        )
                    if quota is not None:
                        episode["env_id"] = env_id
                    completed.append(episode)
                    if len(completed) >= args.episodes:
                        break
                if done_ids:
                    reset_ids = torch.as_tensor(done_ids, device=env.device)
                    for values in metric_minima.values():
                        values[reset_ids] = float("inf")
                    for values in metric_maxima.values():
                        values[reset_ids] = -float("inf")
                    episode_steps[reset_ids] = 0
                    policy.reset(dones)
                if len(completed) >= args.episodes:
                    break

        completed = completed[: args.episodes]
        if len(completed) != args.episodes:
            raise RuntimeError(f"evaluation collected {len(completed)}/{args.episodes} episodes")
        successes = sum(bool(item["success"]) for item in completed)
        result: dict[str, object] = {
            "schema_version": 1,
            "task": args.task,
            "checkpoint": str(checkpoint),
            "episodes": args.episodes,
            "successes": successes,
            "success_rate": successes / args.episodes,
            "results": completed,
        }
        if isinstance(args.patient_twin, str):
            result["patient_twin"] = str(Path(args.patient_twin).expanduser().resolve())
        elif args.patient_twin is not None:
            twins = [str(Path(twin).expanduser().resolve()) for twin in args.patient_twin]
            result["patient_twin"] = twins[0]
            result["patient_twins"] = twins
        for name in metric_minima:
            result[f"mean_min_{name}"] = sum(float(item[f"min_{name}"]) for item in completed) / args.episodes
        if args.export_policy:
            result["exported_policy"] = str(Path(args.export_policy).expanduser().resolve())
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in result.items() if key != "results"}, indent=2))
        env.close()
        return 0
    except BaseException:
        # The active physics backend installs a native shutdown handler that
        # may replace a Python failure with exit status 0. Emit the original
        # traceback and exit before that handler can hide it.
        traceback.print_exc()
        with contextlib.suppress(Exception):
            simulation_app.close()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        with contextlib.suppress(Exception):
            simulation_app.close()


if __name__ == "__main__":
    sys.exit(main())
