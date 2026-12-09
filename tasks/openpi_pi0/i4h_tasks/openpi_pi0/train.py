# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Finetuning entry for the openpi PI0 stack.

    uv run --project tasks/openpi_pi0 i4h-tasks-openpi-pi0-train \
        --task openpi_pi0/ultrasound_liver_scan --dataset <lerobot-dir>

openpi owns its own training loop and config registry, so this is a thin shim:
it resolves defaults from the task manifest — the same block the inference
server reads — and hands off.

openpi trains on every GPU JAX can see: data parallel over the GPUs, with each
model sharded over ``--num-gpus`` of them (``fsdp_devices``). It also checks the
batch against that count. The shim therefore pins CUDA_VISIBLE_DEVICES to the
first ``--num-gpus`` GPUs before CUDA starts, unless the caller set it, as the
N1.6 trainer does (NVBug 7049367).

Weights & Biases logging is opt-in, as it is for the GR00T trainers. openpi's
``TrainConfig`` turns it on by default and then logs in at start-up, which on a
host without a W&B account ends the run before the first step. Turn it on with
``--wandb`` or ``train.wandb: true`` in the task manifest; the shell's
environment never decides it. ``WANDB_MODE`` still says how a requested run
logs: ``offline`` writes it locally without an account, and ``disabled`` turns
logging off.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from i4h_tasks.openpi_pi0.runtime import (
    configure_memory,
    configure_xla,
    cuda_compute_capability,
    cuda_device_count,
    cuda_device_integrated,
    visible_devices,
)

logger = logging.getLogger("i4h_tasks.openpi_pi0.train")

#: openpi's experiment name for every fine-tune this shim starts; checkpoints
#: land in ``<output_dir>/<config>/<EXP_NAME>``.
EXP_NAME = "finetune"

#: Environment override of the low-memory mode, for runs started by a driver such as scripts/e2e/run.sh.
LOW_MEMORY_ENV = "I4H_PI0_LOW_MEMORY"
_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="openpi-pi0-train", description="Finetune a PI0 checkpoint.")
    parser.add_argument("--task", required=True, help="task id, e.g. openpi_pi0/ultrasound_liver_scan")
    parser.add_argument(
        "--dataset",
        "--dataset-path",
        dest="dataset",
        required=True,
        help="local LeRobot dataset directory",
    )
    parser.add_argument("--config", default=None, help="openpi training config name; defaults to [task.train].config")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=1,
        help="GPUs to train on, with the model sharded (FSDP) across them; pins CUDA_VISIBLE_DEVICES to the first N "
        "unless it is already set (default: 1)",
    )
    parser.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="log to Weights & Biases (default: the task manifest's train.wandb, else off)",
    )
    parser.add_argument(
        "--low-memory",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=f"train without an EMA copy of the weights and save only the inference params, which cannot be resumed "
        f"(default: {LOW_MEMORY_ENV} if set, else on for a GPU that shares the host's memory, such as DGX Spark)",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def wandb_enabled(
    flag: bool | None, train: Mapping[str, Any], environ: Mapping[str, str] = os.environ
) -> tuple[bool, str]:
    """Whether to log to W&B, and what decided it.

    ``--wandb``/``--no-wandb`` wins, then the manifest's ``train.wandb``; both
    default to off. A requested run still honours ``WANDB_MODE=disabled``, so
    openpi records no W&B run id that a later resume would look for.
    """
    if flag is not None:
        enabled, reason = flag, ("--wandb" if flag else "--no-wandb")
    else:
        declared = train.get("wandb", False)
        if not isinstance(declared, bool):
            raise ValueError(f"train.wandb must be true or false, got {declared!r}")
        enabled, reason = declared, f"train.wandb: {str(declared).lower()} in the task manifest"
    mode = environ.get("WANDB_MODE", "").strip().lower()
    if enabled and mode == "disabled":
        return False, "WANDB_MODE=disabled"
    if enabled and mode == "offline":
        reason += ", WANDB_MODE=offline"
    return enabled, reason


def resumes_without_wandb_run(checkpoint_dir: Path, *, overwrite: bool) -> bool:
    """Whether openpi will resume a run that was trained with W&B off.

    openpi resumes when the checkpoint directory holds a step past 0, and then
    reads the W&B run id from ``wandb_id.txt``, which it writes only when W&B
    is on. Turning W&B on for such a resume fails with ``FileNotFoundError``.
    """
    if overwrite:
        return False
    return saved_steps(checkpoint_dir) not in ([], [0]) and not (checkpoint_dir / "wandb_id.txt").is_file()


def low_memory_mode(
    flag: bool | None, integrated: bool | None, environ: Mapping[str, str] = os.environ
) -> tuple[bool | None, str]:
    """Whether to train in the low-memory mode, and what decided it (NVBug 7010646).

    ``--low-memory``/``--no-low-memory`` wins, then ``I4H_PI0_LOW_MEMORY``, then
    the GPU: on for one that shares the host's memory. None while the GPU is
    not yet known (``integrated`` is None and nothing else decided).
    """
    if flag is not None:
        return flag, ("--low-memory" if flag else "--no-low-memory")
    value = environ.get(LOW_MEMORY_ENV, "").strip().lower()
    if value in _TRUE:
        return True, f"{LOW_MEMORY_ENV}={value}"
    if value in _FALSE:
        return False, f"{LOW_MEMORY_ENV}={value}"
    if value:
        raise ValueError(f"{LOW_MEMORY_ENV} must be 1 or 0, got {environ[LOW_MEMORY_ENV]!r}")
    if integrated:
        return True, "the GPU shares the host's memory"
    if integrated is None:
        return None, "on if the GPU shares the host's memory"
    return False, "the GPU has its own memory"


def saved_steps(checkpoint_dir: Path) -> list[int]:
    """Steps openpi saved under ``checkpoint_dir``; a partial ``<step>.orbax-checkpoint-tmp-*`` save is not one."""
    if not checkpoint_dir.is_dir():
        return []
    return sorted(int(path.name) for path in checkpoint_dir.iterdir() if path.is_dir() and path.name.isdigit())


def _unresumable(checkpoint_dir: Path, *, overwrite: bool, low_memory: bool | None) -> str | None:
    """Why a run cannot start in ``checkpoint_dir``, if it cannot.

    openpi resumes from its latest saved step past 0 unless ``--overwrite``
    wipes it, and its resume fails only after the data loader and train state
    are built. A low-memory run resumes nothing: a low-memory checkpoint holds
    no optimizer state, and a full one was trained with EMA weights the
    low-memory mode does not keep. Any run refuses a latest step that holds no
    ``train_state``, which is what a low-memory run saves. ``low_memory`` is
    None while the GPU has not decided the mode yet.
    """
    steps = saved_steps(checkpoint_dir)
    if overwrite or steps in ([], [0]):
        return None
    if low_memory:
        return (
            f"{checkpoint_dir} holds a checkpoint, and the low-memory mode cannot resume one; "
            "pass --overwrite to replace it or a new --output-dir"
        )
    if not (checkpoint_dir / str(steps[-1]) / "train_state").is_dir():
        return (
            f"{checkpoint_dir} holds a low-memory checkpoint (step {steps[-1]} has only the inference params), "
            "which cannot be resumed; pass --overwrite to replace it or a new --output-dir"
        )
    return None


def save_params_only(checkpoint_manager: Any, state: Any, data_loader: Any, step: int) -> None:
    """openpi's ``save_state`` without the ``train_state`` item (NVBug 7010646).

    Orbax copies every saved array to host memory before it writes any. The
    ``train_state`` item holds the optimizer state, twice the size of the
    weights, and on a GPU that shares the host's memory that copy does not fit
    next to the live device state. The inference server reads only ``params``
    and ``assets``.
    """
    from openpi.shared import array_typing as at  # noqa: PLC0415
    from openpi.shared import normalize  # noqa: PLC0415
    from openpi.training import checkpoints  # noqa: PLC0415

    def save_assets(directory: Any) -> None:
        data_config = data_loader.data_config()
        if data_config.norm_stats is not None and data_config.asset_id is not None:
            normalize.save(directory / data_config.asset_id, data_config.norm_stats)

    with at.disable_typechecking():
        _train_state, params = checkpoints._split_params(state)
    checkpoint_manager.save(step, {"assets": save_assets, "params": {"params": params}})


def install_params_only_save(openpi_train: Any, openpi_checkpoints: Any) -> None:
    """Make openpi's train loop save with :func:`save_params_only`.

    The loop calls ``_checkpoints.save_state`` through its module alias at each
    save, so replacing the module attribute is enough. An openpi that saves any
    other way would keep writing the full train state, the save that does not
    fit on a GPU sharing the host's memory, so refuse to train with it.
    """
    if getattr(openpi_train, "_checkpoints", None) is not openpi_checkpoints or not all(
        callable(getattr(openpi_checkpoints, name, None)) for name in ("save_state", "_split_params")
    ):
        raise RuntimeError(
            "this openpi does not save through openpi.training.checkpoints.save_state and _split_params, "
            "so the low-memory mode cannot replace its save; update save_params_only for it or pass --no-low-memory"
        )
    openpi_checkpoints.save_state = save_params_only


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="[openpi-pi0-train] %(message)s")

    from i4h_common.training import require_trainable

    try:
        spec = require_trainable(args.task)
    except KeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    project = args.task.partition("/")[0]
    if project != "openpi_pi0":
        print(f"error: {args.task} is served by {project!r}, not 'openpi_pi0'.", file=sys.stderr)
        return 2

    dataset = Path(args.dataset).expanduser().resolve()
    if not dataset.is_dir():
        print(f"error: local LeRobot dataset not found: {dataset}", file=sys.stderr)
        return 2

    # LeRobot resolves <LEROBOT_HOME>/<repo_id>. A converted local dataset is
    # conventionally <root>/<owner>/<name>, so expose those two pieces.
    repo_id = f"{dataset.parent.name}/{dataset.name}"
    os.environ["LEROBOT_HOME"] = str(dataset.parent.parent)
    os.environ.setdefault("HF_LEROBOT_HOME", str(dataset.parent.parent))

    config_name = args.config or str(spec.train.get("config", "robotic_ultrasound"))
    output_dir = Path(args.output_dir or spec.train.get("output_dir", "/tmp/pi0_liver_scan")).expanduser().resolve()
    max_steps = args.max_steps if args.max_steps is not None else int(spec.train.get("max_steps", 30_000))
    batch_size = args.batch_size if args.batch_size is not None else int(spec.train.get("batch_size", 32))
    try:
        use_wandb, wandb_reason = wandb_enabled(args.wandb, spec.train)
    except ValueError as exc:
        print(f"error: {args.task}: {exc}", file=sys.stderr)
        return 2
    try:
        low_memory, low_memory_reason = low_memory_mode(args.low_memory, None)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    checkpoint_dir = output_dir / config_name / EXP_NAME
    if use_wandb and resumes_without_wandb_run(checkpoint_dir, overwrite=args.overwrite):
        logger.warning(
            "%s holds a run trained without Weights & Biases, so there is no W&B run to resume; logging stays "
            "off. Pass --overwrite or a new --output-dir to start a logged run.",
            checkpoint_dir,
        )
        use_wandb, wandb_reason = False, "resuming a run trained without W&B"

    if args.num_gpus < 1:
        print("error: --num-gpus must be at least 1", file=sys.stderr)
        return 2
    if batch_size % args.num_gpus:
        print(
            f"error: --batch-size {batch_size} must be divisible by --num-gpus {args.num_gpus} "
            "(openpi splits each batch across the GPUs)",
            file=sys.stderr,
        )
        return 2
    gpus = visible_devices(args.num_gpus)

    resolved = {
        "task": args.task,
        "config": config_name,
        "dataset": str(dataset),
        "repo_id": repo_id,
        "output_dir": str(output_dir),
        "max_steps": max_steps,
        "batch_size": batch_size,
        "num_gpus": args.num_gpus,
        "cuda_visible_devices": gpus,
        "wandb": use_wandb,
        "wandb_reason": wandb_reason,
        "low_memory": low_memory,
        "low_memory_reason": low_memory_reason,
    }
    if problem := _unresumable(checkpoint_dir, overwrite=args.overwrite, low_memory=low_memory):
        print(f"error: {problem}", file=sys.stderr)
        return 2
    if args.dry_run:
        for key, value in resolved.items():
            print(f"  {key} = {value!r}")
        return 0

    logger.info("finetuning %s with openpi config %s", args.task, config_name)
    if use_wandb:
        logger.info("Weights & Biases logging is on (%s)", wandb_reason)
    else:
        logger.info("Weights & Biases logging is off (%s); pass --wandb to log there", wandb_reason)
    # openpi trains data parallel over every GPU JAX can see, with fsdp_devices per model, and checks the
    # batch against jax.device_count(). Pin --num-gpus GPUs before CUDA starts unless the caller chose (NVBug 7049367).
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus
    count = cuda_device_count()
    if count is not None:
        problem = None
        if count < args.num_gpus:
            problem = f"requested {args.num_gpus} GPUs but only {count} available (CUDA_VISIBLE_DEVICES={gpus!r})"
        elif count % args.num_gpus:
            problem = (
                f"CUDA_VISIBLE_DEVICES={gpus!r} leaves {count} GPUs visible, which --num-gpus {args.num_gpus} "
                "does not divide (openpi shards each model over --num-gpus GPUs and data-parallels over the rest)"
            )
        elif batch_size % count:
            problem = (
                f"--batch-size {batch_size} must be divisible by the {count} GPUs "
                f"CUDA_VISIBLE_DEVICES={gpus!r} leaves visible (openpi splits each batch across all of them)"
            )
        if problem:
            print(f"error: {problem}", file=sys.stderr)
            return 2
        if count > args.num_gpus:
            logger.warning(
                "CUDA_VISIBLE_DEVICES=%r leaves %d GPUs visible; openpi trains data parallel over all of them "
                "(mesh %d x %d). Unset it to train on --num-gpus %d.",
                gpus,
                count,
                count // args.num_gpus,
                args.num_gpus,
                args.num_gpus,
            )
    logger.info("training on CUDA_VISIBLE_DEVICES=%s (fsdp_devices=%d)", gpus, args.num_gpus)
    configure_xla(cuda_compute_capability())
    integrated = cuda_device_integrated()
    # JAX reserves 75% of an integrated GPU's memory, which is the host's, unless told otherwise (NVBug 7074718).
    configure_memory(integrated)
    if low_memory is None:
        low_memory, low_memory_reason = low_memory_mode(args.low_memory, integrated)
        if low_memory and (problem := _unresumable(checkpoint_dir, overwrite=args.overwrite, low_memory=True)):
            print(f"error: {problem}", file=sys.stderr)
            return 2
    if low_memory:
        logger.info(
            "low-memory mode (%s): no EMA weights, and checkpoints hold only the inference params, "
            "so this run cannot be resumed",
            low_memory_reason,
        )
    from openpi import train as openpi_train  # noqa: PLC0415
    from openpi.training import checkpoints as openpi_checkpoints  # noqa: PLC0415
    from openpi.training.config import DataConfigFactory  # noqa: PLC0415

    from i4h_tasks.openpi_pi0.ultrasound.config import get_config  # noqa: PLC0415
    from i4h_tasks.openpi_pi0.ultrasound.utils import compute_normalization_stats  # noqa: PLC0415

    overrides = {
        "checkpoint_base_dir": str(output_dir),
        "assets_base_dir": str(output_dir / "assets"),
        "batch_size": batch_size,
        "num_train_steps": max_steps,
        "fsdp_devices": args.num_gpus,
        "overwrite": args.overwrite,
        "resume": not args.overwrite,
        "wandb_enabled": use_wandb,
    }
    if args.save_steps is not None:
        overrides.update(save_interval=args.save_steps, keep_period=None)
    if low_memory:
        # The EMA weights are a second full copy of the model on the device and in every save.
        overrides["ema_decay"] = None
        install_params_only_save(openpi_train, openpi_checkpoints)
    cfg = dataclasses.replace(
        get_config(name=config_name, repo_id=repo_id, exp_name=EXP_NAME),
        **overrides,
    )

    data_config = cfg.data
    if isinstance(data_config, DataConfigFactory):
        data_config = data_config.create(cfg.assets_dirs, cfg.model)
    stats_file = cfg.assets_dirs / str(data_config.repo_id) / "norm_stats.json"
    if not stats_file.exists():
        compute_normalization_stats(cfg)
    openpi_train.main(cfg)
    print(f"finetuned {args.task} -> {output_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
