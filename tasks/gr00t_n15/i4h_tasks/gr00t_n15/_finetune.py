# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GR00T fine-tuning body for the gr00t_n15 stack.

Defaults come from the task manifest, so `[task.model]` is the single place a
checkpoint's hyper-parameters live — the same block the inference server reads.

Runs in-process via ``GR00T_N1_5.from_pretrained`` + ``TrainRunner`` (no
subprocess into Isaac-GR00T's launch_finetune.py — that helper is N1.7-only),
while preserving the released SO-ARM training defaults.
"""

from __future__ import annotations

import importlib.util
import logging
import math
import os
import subprocess
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from i4h_common.training import default_base_model, task_default, train_default

logger = logging.getLogger("i4h_tasks.gr00t_n15.train")
#: Set by the CLI before TrainConfig is instantiated.
_TASK_ID = "gr00t_n15/scissor_pick_and_place"


def _quiet_noisy_dependencies() -> None:
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

    for module, message in (
        (r"torchvision\.io\._video_deprecation_warning", "The video decoding and encoding capabilities.*"),
        (r"albumentations.*", "A new version of Albumentations is available.*"),
        (r"torch\.backends.*", "Please use the new API settings to control TF32 behavior.*"),
    ):
        warnings.filterwarnings("ignore", message=message, category=UserWarning, module=module)
    logging.getLogger("transformers_modules.eagle2_hg_model").setLevel(logging.WARNING)


@dataclass
class TrainConfig:
    dataset_path: list[str]

    output_dir: str = train_default(_TASK_ID, "output_dir", "/tmp/gr00t_so_arm")
    data_config: str = task_default(_TASK_ID, "data_config", "so100_dualcam")
    action_head_future_tokens: int = task_default(_TASK_ID, "action_head_future_tokens", 0)

    batch_size: int = 32
    max_steps: int = train_default(_TASK_ID, "max_steps", 10000)
    save_steps: int = train_default(_TASK_ID, "save_steps", 1000)
    num_gpus: int = 1

    base_model_path: str = field(default_factory=lambda: default_base_model(_TASK_ID, "nvidia/GR00T-N1.5-3B"))

    tune_llm: bool = False
    tune_visual: bool = False
    tune_projector: bool = True
    tune_diffusion_model: bool = True

    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    warmup_ratio: float = 0.05

    lora_rank: int = 0
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_full_model: bool = False

    dataloader_num_workers: int = 8
    report_to: Literal["wandb", "tensorboard"] = "tensorboard"
    embodiment_tag: str = "new_embodiment"
    video_backend: Literal["decord", "torchvision_av"] = "decord"
    resume: bool = False
    balance_dataset_weights: bool = True
    balance_trajectory_weights: bool = True
    save_final_model: bool = False


def _train(cfg: TrainConfig) -> None:
    from gr00t.data.dataset import LeRobotMixtureDataset, LeRobotSingleDataset
    from gr00t.data.schema import EmbodimentTag
    from gr00t.experiment import runner as gr00t_runner
    from gr00t.experiment.data_config import DATA_CONFIG_MAP
    from gr00t.model.gr00t_n1 import GR00T_N1_5
    from gr00t.utils.peft import get_lora_model
    from transformers import TrainerCallback, TrainingArguments

    embodiment_tag = EmbodimentTag(cfg.embodiment_tag)
    data_config_cls = DATA_CONFIG_MAP[cfg.data_config]
    data_config_cls.video_keys = ["video.room", "video.wrist"]
    modality_configs = data_config_cls.modality_config()
    transforms = data_config_cls.transform()

    def single_dataset(path: str) -> LeRobotSingleDataset:
        return LeRobotSingleDataset(
            dataset_path=path,
            modality_configs=modality_configs,
            transforms=transforms,
            embodiment_tag=embodiment_tag,
            video_backend=cfg.video_backend,
        )

    if len(cfg.dataset_path) == 1:
        train_dataset = single_dataset(_resolve_dataset_path(cfg.dataset_path[0]))
    else:
        single = [single_dataset(_resolve_dataset_path(path)) for path in cfg.dataset_path]
        train_dataset = LeRobotMixtureDataset(
            data_mixture=[(d, 1.0) for d in single],
            mode="train",
            balance_dataset_weights=cfg.balance_dataset_weights,
            balance_trajectory_weights=cfg.balance_trajectory_weights,
            seed=42,
            metadata_config={"percentile_mixing_method": "weighted_average"},
        )

    model = GR00T_N1_5.from_pretrained(
        pretrained_model_name_or_path=cfg.base_model_path,
        tune_llm=cfg.tune_llm,
        tune_visual=cfg.tune_visual,
        tune_projector=cfg.tune_projector,
        tune_diffusion_model=cfg.tune_diffusion_model,
        action_head_future_tokens=cfg.action_head_future_tokens,
    )
    model.compute_dtype = "bfloat16"
    model.config.compute_dtype = "bfloat16"

    if cfg.lora_rank > 0:
        model = get_lora_model(
            model,
            rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            action_head_only=not cfg.lora_full_model,
        )

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        run_name=None,
        remove_unused_columns=False,
        deepspeed="",
        gradient_checkpointing=False,
        bf16=True,
        tf32=True,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=1,
        dataloader_num_workers=cfg.dataloader_num_workers,
        dataloader_pin_memory=False,
        dataloader_persistent_workers=cfg.dataloader_num_workers > 0,
        optim="adamw_torch",
        adam_beta1=0.95,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=10.0,
        num_train_epochs=300,
        max_steps=cfg.max_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=8,
        report_to=cfg.report_to,
        seed=42,
        do_eval=False,
        ddp_find_unused_parameters=False,
        ddp_bucket_cap_mb=100,
        torch_compile_mode=None,
    )

    if not cfg.save_final_model:

        def _skip_final_model_save(*, trainer, output_dir):
            print(
                f"Skipping duplicate final model save at {output_dir}; use checkpoint-* instead.",
                flush=True,
            )

        gr00t_runner.safe_save_model_for_hf_trainer = _skip_final_model_save

    class FiniteTrainingCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            for name in ("loss", "grad_norm"):
                value = (logs or {}).get(name)
                if value is not None and not math.isfinite(float(value)):
                    raise FloatingPointError(f"non-finite {name} at training step {state.global_step}: {value}")

    runner = gr00t_runner.TrainRunner(
        train_dataset=train_dataset,
        model=model,
        training_args=training_args,
        resume_from_checkpoint=cfg.resume,
    )
    runner.trainer.add_callback(FiniteTrainingCallback())
    runner.train()


def _resolve_dataset_path(path_or_repo_id: str) -> str:
    from huggingface_hub.constants import HF_HOME

    path = Path(path_or_repo_id).expanduser()
    if path.exists():
        return str(path)

    cached_path = Path(os.getenv("HF_LEROBOT_HOME", Path(HF_HOME) / "lerobot")) / path_or_repo_id
    if cached_path.exists():
        return str(cached_path)

    raise SystemExit(f"dataset path does not exist: {path_or_repo_id}")


def _validate(cfg: TrainConfig, *, check_datasets: bool = True) -> None:
    """Reject a configuration the trainer cannot run; ``check_datasets=False`` leaves datasets unresolved (dry run)."""
    if not cfg.dataset_path:
        raise SystemExit("--dataset-path is required")
    if check_datasets:
        for path in cfg.dataset_path:
            _resolve_dataset_path(path)
    if cfg.num_gpus < 1:
        raise SystemExit("--num-gpus must be >= 1")
    if cfg.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")
    if cfg.max_steps < 1:
        raise SystemExit("--max-steps must be >= 1")
    if cfg.save_steps < 1:
        raise SystemExit("--save-steps must be >= 1")
    if cfg.action_head_future_tokens < 0:
        raise SystemExit("--action-head-future-tokens must be >= 0")
    if cfg.video_backend == "decord" and importlib.util.find_spec("decord") is None:
        raise SystemExit(
            "decord is not installed; use --video-backend torchvision_av if torchvision VideoReader exists"
        )
    if cfg.video_backend == "torchvision_av":
        import torchvision

        if not hasattr(torchvision.io, "VideoReader"):
            raise SystemExit("torchvision_av requires torchvision.io.VideoReader; use --video-backend decord")


def _available_gpus() -> int:
    import torch

    return torch.cuda.device_count() if torch.cuda.is_available() else 1


def _pin_single_gpu() -> None:
    """Prevent Transformers from silently enabling incompatible DataParallel."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")


def _torchrun_command(cfg: TrainConfig, *, module: str | None = None) -> list[str]:
    """The torchrun command that relaunches the process that called it.

    ``sys.argv[1:]`` belongs to that process, so the entry point it names has to be the
    one that parses them: this file when it was run directly, or the ``module`` (the
    train.py console script) when it was reached through ``run``. Relaunching this file
    with train.py's ``--task`` and ``--dataset`` made every rank exit 2.
    """
    target = ["-m", module] if module else [str(Path(__file__).absolute())]
    return [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={cfg.num_gpus}",
        "--nnodes=1",
        *target,
        *sys.argv[1:],
    ]


def _run_torchrun(cfg: TrainConfig, *, module: str | None = None) -> int:
    if cfg.num_gpus > _available_gpus():
        raise SystemExit(f"requested {cfg.num_gpus} GPUs but only {_available_gpus()} available")

    # Keep the caller's CUDA_VISIBLE_DEVICES: dropping it would let the ranks land on
    # physical GPUs 0..n-1, which may belong to another job.
    env = os.environ.copy()
    env["IS_TORCHRUN"] = "1"
    return subprocess.run(_torchrun_command(cfg, module=module), env=env).returncode


def main() -> None:
    import tyro

    _quiet_noisy_dependencies()
    cfg = tyro.cli(TrainConfig)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s %(levelname)s: %(message)s")
    _validate(cfg)

    logger.info("GR00T N1.5 SO-ARM finetune configuration")
    for k, v in vars(cfg).items():
        logger.info("%s = %s", k, v)

    if cfg.num_gpus == 1:
        _pin_single_gpu()
        _train(cfg)
        return

    if os.environ.get("IS_TORCHRUN", "0") == "1":
        _train(cfg)
        return

    sys.exit(_run_torchrun(cfg))


if __name__ == "__main__":
    main()


def run(cfg: TrainConfig) -> None:
    """Stable entry point for train.py, independent of this module's internals."""
    _validate(cfg)
    if cfg.num_gpus > 1:
        # Each rank torchrun starts re-enters train.py and arrives here with IS_TORCHRUN set.
        if os.environ.get("IS_TORCHRUN", "0") != "1":
            raise SystemExit(_run_torchrun(cfg, module="i4h_tasks.gr00t_n15.train"))
        _train(cfg)
        return
    _pin_single_gpu()
    _train(cfg)
