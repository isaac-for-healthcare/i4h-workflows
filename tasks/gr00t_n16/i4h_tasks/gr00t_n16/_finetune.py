# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.6 fine-tuning body for G1 loco-manipulation tasks."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from i4h_common.paths import workflow_root
from i4h_common.training import default_base_model, pin_training_gpus, train_default

logger = logging.getLogger("i4h_tasks.gr00t_n16.train")
_TASK_ID = "gr00t_n16/locomanip_tray_pick_and_place"


@dataclass
class TrainConfig:
    """Fine-tune GR00T N1.6 on a G1 locomanip dataset."""

    dataset_path: list[str]
    output_dir: str = field(default_factory=lambda: train_default(_TASK_ID, "output_dir", "/tmp/gr00t_g1"))

    base_model_path: str = field(default_factory=lambda: default_base_model(_TASK_ID, "nvidia/GR00T-N1.6-3B"))
    embodiment_tag: str = "NEW_EMBODIMENT"
    modality_config_path: str | None = None
    video_backend: str = "decord"

    batch_size: int = field(default_factory=lambda: train_default(_TASK_ID, "batch_size", 32))
    max_steps: int = field(default_factory=lambda: train_default(_TASK_ID, "max_steps", 20000))
    save_steps: int = field(default_factory=lambda: train_default(_TASK_ID, "save_steps", 2000))
    num_gpus: int = 1

    tune_llm: bool = False
    tune_visual: bool = field(default_factory=lambda: train_default(_TASK_ID, "tune_visual", True))
    tune_projector: bool = True
    tune_diffusion_model: bool = True

    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    warmup_ratio: float = 0.05

    dataloader_num_workers: int = 8
    # The trainer gets report_to="wandb" for wandb and "none" otherwise, so the
    # loss goes to the console only; there is no TensorBoard option.
    report_to: Literal["none", "wandb"] = "none"

    color_jitter_params: list[str] = field(
        default_factory=lambda: ["brightness", "0.3", "contrast", "0.4", "saturation", "0.5", "hue", "0.08"]
    )


def _groot_root() -> Path:
    return workflow_root() / "third_party" / "Isaac-GR00T-1.6"


# The fallback when a task manifest names no ``train.modality_config_path``;
# the shipped G1 manifests name this same file. Head camera only: what the G1
# scenes record and the base checkpoints were trained on. A dual-camera config
# would ask for a ``room`` video that no shipped G1 recording has.
DEFAULT_MODALITY_CONFIG = Path(__file__).resolve().parent / "locomanip" / "config_head.py"


def resolve_modality_config_path(value: str | None) -> Path:
    """Resolve a configured modality config path, relative to the workflow root."""
    if value:
        path = Path(value).expanduser()
        return path.resolve() if path.is_absolute() else (workflow_root() / path).resolve()
    return DEFAULT_MODALITY_CONFIG


def _modality_config_path(cfg: TrainConfig) -> Path:
    return resolve_modality_config_path(cfg.modality_config_path)


def _load_modality_config(modality_config_path: Path) -> None:
    import importlib.util

    if not modality_config_path.exists() or modality_config_path.suffix != ".py":
        raise FileNotFoundError(f"Modality config path does not exist: {modality_config_path}")
    spec = importlib.util.spec_from_file_location(modality_config_path.stem, modality_config_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load modality config: {modality_config_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    logger.info("Loaded modality config: %s", modality_config_path)


def requested_video_keys(embodiment_tag: str) -> list[str]:
    """Video keys the loaded modality config asks for."""
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

    config = MODALITY_CONFIGS.get(embodiment_tag.lower(), {})
    video = config.get("video")
    return list(video.modality_keys) if video is not None else []


def check_dataset_videos(dataset_path: str, video_keys: list[str], modality_config_path: Path) -> None:
    """Fail before training when the dataset lacks a video the modality config needs.

    GR00T only opens the videos when the first batch loads, so a mismatch
    otherwise surfaces as an assertion inside a DataLoader worker after the
    statistics pass. A Hub repo id that is not on disk is not checked here; a
    local dataset without the metadata GR00T reads is an error.
    """
    root = Path(dataset_path).expanduser()
    if not root.exists():
        return
    meta = root / "meta"
    absent = [f"meta/{name}" for name in ("info.json", "modality.json") if not (meta / name).is_file()]
    if not root.is_dir() or absent:
        reason = "not a directory; " if not root.is_dir() else ""
        raise SystemExit(
            f"{dataset_path}: not a GR00T LeRobot dataset; {reason}it has no {' or '.join(absent)}. Convert the recording "
            "with `uv run --project tools/dataset i4h-dataset convert <recording.hdf5> <out> --robot g1`."
        )
    features = json.loads((meta / "info.json").read_text(encoding="utf-8")).get("features", {})
    videos = json.loads((meta / "modality.json").read_text(encoding="utf-8")).get("video", {})
    recorded = sorted(name for name in features if name.startswith("observation.images."))
    missing = []
    for key in video_keys:
        if key not in videos:
            missing.append(f"{key!r} (no entry in meta/modality.json)")
            continue
        original_key = videos[key].get("original_key", f"observation.images.{key}")
        if original_key not in features:
            missing.append(f"{key!r} ({original_key}, not in meta/info.json)")
    if missing:
        raise SystemExit(
            f"{dataset_path}: {modality_config_path.name} requests video {', '.join(missing)}, but the dataset "
            f"records {recorded or 'no cameras'}. Pass --modality-config-path with a config whose video keys "
            f"match the recording (default: {DEFAULT_MODALITY_CONFIG.name})."
        )


def check_datasets(cfg: TrainConfig) -> None:
    """Load the modality config and check every local dataset against it."""
    modality_config_path = _modality_config_path(cfg)
    _load_modality_config(modality_config_path)
    keys = requested_video_keys(cfg.embodiment_tag)
    for dataset_path in cfg.dataset_path:
        check_dataset_videos(dataset_path, keys, modality_config_path)


def _color_jitter_params(raw: list[str]) -> dict[str, float] | None:
    if not raw:
        return None
    if len(raw) % 2:
        raise ValueError("color_jitter_params must contain key/value pairs")
    return {raw[i]: float(raw[i + 1]) for i in range(0, len(raw), 2)}


def _build_gr00t_config(cfg: TrainConfig):
    from gr00t.configs.base_config import get_default_config

    config = get_default_config().load_dict(
        {
            "data": {
                "download_cache": False,
                "datasets": [
                    {
                        # One spec for every dataset: GR00T mixes its paths, weighting each by
                        # its number of 1024-step shards (rounded up), not by its frame count.
                        "dataset_paths": list(cfg.dataset_path),
                        "mix_ratio": 1.0,
                        "embodiment_tag": cfg.embodiment_tag.lower(),
                    }
                ],
            }
        }
    )
    config.load_config_path = None

    config.model.tune_llm = cfg.tune_llm
    config.model.tune_visual = cfg.tune_visual
    config.model.tune_projector = cfg.tune_projector
    config.model.tune_diffusion_model = cfg.tune_diffusion_model
    config.model.color_jitter_params = _color_jitter_params(cfg.color_jitter_params)

    config.model.load_bf16 = False
    config.model.reproject_vision = False
    config.model.eagle_collator = True
    config.model.model_name = "nvidia/Eagle-Block2A-2B-v2"
    config.model.backbone_trainable_params_fp32 = True
    config.model.use_relative_action = True

    config.training.start_from_checkpoint = cfg.base_model_path
    config.training.optim = "adamw_torch"
    config.training.global_batch_size = cfg.batch_size
    config.training.dataloader_num_workers = cfg.dataloader_num_workers
    config.training.learning_rate = cfg.learning_rate
    config.training.gradient_accumulation_steps = 1
    config.training.output_dir = cfg.output_dir
    config.training.save_steps = cfg.save_steps
    config.training.num_gpus = cfg.num_gpus
    config.training.use_wandb = cfg.report_to == "wandb"
    config.training.max_steps = cfg.max_steps
    config.training.weight_decay = cfg.weight_decay
    config.training.warmup_ratio = cfg.warmup_ratio
    config.training.wandb_project = "finetune-gr00t-n1d6"

    config.data.shard_size = 2**10
    config.data.episode_sampling_rate = 0.1
    config.data.num_shards_per_epoch = int(1e5)
    config.data.video_backend = cfg.video_backend
    return config


def _run_gr00t_training(config) -> None:
    import warnings

    import torch
    import torch.distributed as dist
    import wandb
    from gr00t.experiment.experiment import setup_logging, warn_configs
    from gr00t.experiment.trainer import Gr00tTrainer
    from gr00t.experiment.utils import BestMetricCheckpointCallback, CheckpointFormatCallback
    from gr00t.model import MODEL_REGISTRY
    from gr00t.utils.initial_actions import INITIAL_ACTIONS_FILENAME, save_initial_actions
    from omegaconf import OmegaConf
    from transformers import TrainingArguments, set_seed

    warn_configs(config)
    if dist.is_initialized():
        global_rank = dist.get_rank()
    elif "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        global_rank = dist.get_rank()
    else:
        global_rank = 0

    setup_logging()
    set_seed(config.data.seed)
    config.validate()

    output_dir = Path(config.training.output_dir)
    if config.training.experiment_name is not None:
        output_dir = output_dir / config.training.experiment_name
    experiment_name = config.training.experiment_name or output_dir.name
    output_dir.mkdir(parents=True, exist_ok=True)

    save_cfg_dir = output_dir / "experiment_cfg"
    processor_dir = output_dir / "processor"
    config.save(save_cfg_dir / "config.yaml")
    omegaconf_config = OmegaConf.create(config.__dict__)
    omegaconf_config["max_steps"] = config.training.max_steps
    omegaconf_config["save_steps"] = config.training.save_steps
    OmegaConf.save(omegaconf_config, save_cfg_dir / "conf.yaml", resolve=True)
    with open(output_dir / "wandb_config.json", "w") as f:
        json.dump({"project": config.training.wandb_project, "run_id": experiment_name}, f)

    if config.training.use_wandb and global_rank == 0:
        wandb.init(
            project=config.training.wandb_project,
            name=experiment_name,
            config={**config.__dict__, "git_commit_hash": os.environ.get("GROOT_COMMIT_HASH", "unknown")},
            tags=[config.data.mode],
        )

    pipeline = MODEL_REGISTRY.get(type(config.model))(config, save_cfg_dir)
    pipeline.setup()
    model = pipeline.return_model()
    train_dataset, eval_dataset = pipeline.return_dataset()
    data_collator = pipeline.return_collator()
    processor = pipeline.return_processor()
    processor.save_pretrained(processor_dir)

    if config.training.num_gpus > 1 and not config.training.use_ddp:
        deepspeed_config = config.get_deepspeed_config()
    else:
        deepspeed_config = None
    if config.training.batch_size is not None:
        warnings.warn("batch_size overrides global_batch_size", stacklevel=2)
        per_device_train_batch_size = config.training.batch_size
    else:
        per_device_train_batch_size = config.training.global_batch_size // config.training.num_gpus

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        max_steps=config.training.max_steps,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=config.training.eval_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        lr_scheduler_type=config.training.lr_scheduler_type,
        weight_decay=config.training.weight_decay,
        warmup_ratio=config.training.warmup_ratio,
        max_grad_norm=config.training.max_grad_norm,
        logging_steps=config.training.logging_steps,
        save_steps=config.training.save_steps,
        save_total_limit=config.training.save_total_limit,
        fp16=config.training.fp16,
        bf16=config.training.bf16,
        tf32=config.training.tf32,
        gradient_checkpointing=config.training.gradient_checkpointing,
        optim=config.training.optim,
        dataloader_num_workers=config.training.dataloader_num_workers,
        report_to="wandb" if config.training.use_wandb else "none",
        seed=config.data.seed,
        deepspeed=deepspeed_config,
        ddp_find_unused_parameters=False,
        ddp_bucket_cap_mb=config.training.ddp_bucket_cap_mb,
        eval_strategy=config.training.eval_strategy,
        eval_steps=config.training.eval_steps,
        batch_eval_metrics=True,
        remove_unused_columns=config.training.remove_unused_columns,
        ignore_data_skip=True,
    )

    trainer = Gr00tTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        multiprocessing_context=config.data.multiprocessing_context,
    )
    trainer.add_callback(
        CheckpointFormatCallback(run_name=experiment_name, exp_cfg_dir=save_cfg_dir, processor_dir=processor_dir)
    )
    if config.training.save_best_eval_metric_name != "":
        trainer.add_callback(
            BestMetricCheckpointCallback(
                metric_name=config.training.save_best_eval_metric_name,
                greater_is_better=config.training.save_best_eval_metric_greater_is_better,
                exp_cfg_dir=save_cfg_dir,
            )
        )

    if hasattr(train_dataset, "get_initial_actions"):
        initial_actions = train_dataset.get_initial_actions()
        if initial_actions:
            save_initial_actions(initial_actions, save_cfg_dir / INITIAL_ACTIONS_FILENAME)

    logger.info("Starting GR00T training")
    trainer.train(resume_from_checkpoint=True)
    trainer.save_model()
    logger.info("Model saved to %s", output_dir)

    if (
        config.training.assert_loss_less_than is not None
        and trainer.loss.item() > config.training.assert_loss_less_than
    ):
        raise AssertionError(f"Loss too high: {trainer.loss.item()} vs {config.training.assert_loss_less_than})")

    if hasattr(train_dataset, "close"):
        train_dataset.close()
    if eval_dataset is not None and hasattr(eval_dataset, "close"):
        eval_dataset.close()


def _available_gpus() -> int:
    import torch

    return torch.cuda.device_count() if torch.cuda.is_available() else 1


def run(cfg: TrainConfig) -> None:
    if not cfg.dataset_path:
        raise SystemExit("--dataset-path is required")
    # Pin visibility before the first CUDA runtime query. Otherwise a
    # single-GPU request on a multi-GPU host can still expose every device to
    # Transformers and silently activate incompatible DataParallel behavior.
    # A list the caller set for a multi-GPU run is left alone.
    if cfg.num_gpus == 1 or "CUDA_VISIBLE_DEVICES" not in os.environ:
        pin_training_gpus(cfg.num_gpus)
    available_gpus = _available_gpus()
    if cfg.num_gpus > available_gpus:
        raise SystemExit(f"requested {cfg.num_gpus} GPUs but only {available_gpus} available")

    groot_root = _groot_root()
    if not (groot_root / "gr00t").exists():
        raise SystemExit(f"Isaac-GR00T-1.6 source not found at {groot_root}. Run ./setup.sh first.")

    logger.info("GR00T N1.6 locomanip fine-tune configuration:")
    for k, v in vars(cfg).items():
        logger.info("  %s = %s", k, v)

    check_datasets(cfg)
    config = _build_gr00t_config(cfg)
    logger.info("Running GR00T training directly (CUDA_VISIBLE_DEVICES=%s)", os.environ.get("CUDA_VISIBLE_DEVICES"))
    _run_gr00t_training(config)


def run_cli(config_cls: type[TrainConfig] = TrainConfig) -> None:
    import tyro

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s %(levelname)s: %(message)s")
    run(tyro.cli(config_cls))


def make_main(config_cls: type[TrainConfig]):
    def _main() -> None:
        run_cli(config_cls)

    return _main


def main() -> None:
    run_cli(TrainConfig)


if __name__ == "__main__":
    main()
