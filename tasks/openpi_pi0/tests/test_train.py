# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PI0 finetuning runs without a Weights & Biases account unless one is asked for (NVBug 6941887).

These tests drive openpi itself; ``test_openpi_pi0_train_options.py`` holds the
ones the light CI suite can run without it.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from i4h_tasks.openpi_pi0 import runtime, train


def _finetune(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *argv: str,
    integrated: bool | None = False,
    environ: dict[str, str] | None = None,
) -> object:
    """Run the shim up to openpi's training loop and return the config it would train with.

    ``integrated`` is what the driver answers when asked whether the GPU shares the host's memory.
    """
    from openpi import train as openpi_train
    from openpi.training import checkpoints

    from i4h_tasks.openpi_pi0.ultrasound import utils

    # The low-memory mode replaces openpi's save_state, and allocator variables are set for an integrated GPU.
    monkeypatch.setattr(checkpoints, "save_state", checkpoints.save_state)
    for name in (*runtime.XLA_ALLOCATOR_VARIABLES, "I4H_PI0_LOW_MEMORY"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    for name, value in (environ or {}).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(train, "cuda_device_integrated", lambda: integrated)

    captured: list[object] = []
    monkeypatch.setattr(openpi_train, "main", captured.append)
    monkeypatch.setattr(utils, "compute_normalization_stats", lambda _cfg: None)
    monkeypatch.setattr(utils.LeRobotDataConfig, "create", lambda self, *_: SimpleNamespace(repo_id="local/demo"))
    # main() pins CUDA_VISIBLE_DEVICES and asks the driver how many GPUs that leaves; keep both out of these tests.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setattr(train, "cuda_device_count", lambda: None)
    dataset = tmp_path / "lerobot" / "local" / "demo"
    dataset.mkdir(parents=True)

    code = train.main(
        [
            "--task",
            "openpi_pi0/ultrasound_liver_scan",
            "--dataset",
            str(dataset),
            "--output-dir",
            str(tmp_path / "checkpoints"),
            "--max-steps",
            "2",
            *argv,
        ]
    )

    assert code == 0
    (cfg,) = captured
    return cfg


def test_a_host_without_wandb_trains_with_logging_off(monkeypatch, tmp_path) -> None:
    """openpi's TrainConfig defaults to wandb_enabled=True; the shim must not inherit that."""
    monkeypatch.delenv("WANDB_API_KEY", raising=False)

    cfg = _finetune(monkeypatch, tmp_path)

    assert cfg.wandb_enabled is False
    assert cfg.num_train_steps == 2


def test_wandb_follows_the_flag_not_the_environment(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.setenv("WANDB_API_KEY", "key")

    assert _finetune(monkeypatch, tmp_path / "key").wandb_enabled is False
    assert _finetune(monkeypatch, tmp_path / "flag", "--wandb").wandb_enabled is True


def test_the_shim_predicts_openpis_checkpoint_directory(monkeypatch, tmp_path) -> None:
    """The resume check looks where openpi will resume from."""
    cfg = _finetune(monkeypatch, tmp_path)

    assert cfg.checkpoint_dir == (tmp_path / "checkpoints" / "robotic_ultrasound" / train.EXP_NAME).resolve()


def test_a_resume_with_wandb_of_a_run_trained_without_it_does_not_crash(monkeypatch, tmp_path) -> None:
    """openpi's init_wandb read the missing wandb_id.txt and raised FileNotFoundError."""
    from openpi import train as openpi_train

    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    checkpoints = tmp_path / "checkpoints" / "robotic_ultrasound" / train.EXP_NAME
    (checkpoints / "100" / "train_state").mkdir(parents=True)

    cfg = _finetune(monkeypatch, tmp_path, "--wandb")

    assert cfg.wandb_enabled is False
    openpi_train.init_wandb(cfg, resuming=True, enabled=cfg.wandb_enabled)


def test_openpi_starts_without_an_account_when_logging_is_off(monkeypatch, tmp_path) -> None:
    """The call that raised ``UsageError: No API key configured`` succeeds with logging off."""
    from openpi import train as openpi_train

    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("NETRC", str(tmp_path / "no-netrc"))
    cfg = _finetune(monkeypatch, tmp_path)

    openpi_train.init_wandb(cfg, resuming=False, enabled=cfg.wandb_enabled)


def test_base_weights_come_from_the_public_gcs_bucket(monkeypatch, tmp_path) -> None:
    """openpi's S3 bucket is gone; the PI0 base weights are in the GCS bucket of that name (NVBug 7049365)."""
    from openpi.models import model as openpi_model
    from openpi.shared import download
    from openpi.training import weight_loaders

    from i4h_tasks.openpi_pi0.ultrasound.config import get_config

    requested: list[tuple[str, dict]] = []

    def maybe_download(url: str, **kwargs) -> Path:
        requested.append((url, kwargs))
        return tmp_path

    monkeypatch.setattr(download, "maybe_download", maybe_download)
    monkeypatch.setattr(openpi_model, "restore_params", lambda path, restore_type: {"params": path})
    monkeypatch.setattr(weight_loaders, "_merge_params", lambda loaded, params, missing_regex: loaded)

    loaded = get_config("robotic_ultrasound", "local/demo").weight_loader.load({})

    # Read anonymously, as openpi reads its other public buckets; openpi's own lookup then finds the download.
    params = "gs://openpi-assets/checkpoints/pi0_base/params"
    assert requested == [(params, {"gs": {"token": "anon"}}), (params, {})]
    assert loaded == {"params": tmp_path}


def test_a_gpu_with_its_own_memory_trains_as_before(monkeypatch, tmp_path) -> None:
    from openpi.training import checkpoints

    openpi_save_state = checkpoints.save_state
    cfg = _finetune(monkeypatch, tmp_path, integrated=False)

    assert cfg.ema_decay == 0.99
    assert checkpoints.save_state is openpi_save_state
    assert "XLA_PYTHON_CLIENT_PREALLOCATE" not in os.environ


def test_an_integrated_gpu_trains_in_the_low_memory_mode(monkeypatch, tmp_path, caplog) -> None:
    """DGX Spark's GB10 shares the host's memory, and the full save was OOM-killed there (NVBug 7010646)."""
    from openpi.training import checkpoints

    with caplog.at_level("INFO"):
        cfg = _finetune(monkeypatch, tmp_path, integrated=True)

    assert cfg.ema_decay is None
    assert checkpoints.save_state is train.save_params_only
    # JAX allocates on demand instead of reserving 75% of the host's memory (NVBug 7074718).
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert "low-memory mode (the GPU shares the host's memory)" in caplog.text


@pytest.mark.parametrize(
    ("argv", "environ", "integrated", "expected"),
    [
        (("--low-memory",), {}, False, True),
        (("--no-low-memory",), {}, True, False),
        ((), {"I4H_PI0_LOW_MEMORY": "1"}, False, True),
        ((), {"I4H_PI0_LOW_MEMORY": "0"}, True, False),
    ],
)
def test_the_low_memory_mode_can_be_forced_either_way(monkeypatch, tmp_path, argv, environ, integrated, expected):
    from openpi.training import checkpoints

    openpi_save_state = checkpoints.save_state
    cfg = _finetune(monkeypatch, tmp_path, *argv, integrated=integrated, environ=environ)

    assert (cfg.ema_decay is None) is expected
    assert (checkpoints.save_state is train.save_params_only) is expected
    assert (checkpoints.save_state is openpi_save_state) is not expected


@dataclasses.dataclass(frozen=True)
class _State:
    """The two fields of openpi's TrainState that its save splits."""

    params: dict
    ema_params: dict | None
    opt_state: dict


def test_the_low_memory_save_writes_only_what_the_server_loads(tmp_path) -> None:
    """A real Orbax save on the CPU: params and assets, no train_state, and openpi's restore_params reads it."""
    import jax.numpy as jnp
    import numpy as np
    from openpi.models import model as openpi_model
    from openpi.shared import normalize
    from openpi.training import checkpoints

    manager, resuming = checkpoints.initialize_checkpoint_dir(
        tmp_path / "finetune", keep_period=None, overwrite=False, resume=True
    )
    assert not resuming
    weights = {"layer": {"kernel": jnp.arange(6, dtype=jnp.float32).reshape(2, 3)}}
    state = _State(params=weights, ema_params=None, opt_state={"mu": jnp.ones((2, 3))})
    stats = {"state": normalize.NormStats(mean=np.zeros(2), std=np.ones(2))}
    loader = SimpleNamespace(data_config=lambda: SimpleNamespace(norm_stats=stats, asset_id="local/demo"))

    train.save_params_only(manager, state, loader, 19)
    manager.wait_until_finished()

    step = tmp_path / "finetune" / "19"
    assert sorted(path.name for path in step.iterdir() if path.is_dir()) == ["assets", "params"]
    assert (step / "assets" / "local" / "demo" / "norm_stats.json").is_file()
    restored = openpi_model.restore_params(step / "params", restore_type=np.ndarray)
    np.testing.assert_array_equal(restored["layer"]["kernel"], np.arange(6).reshape(2, 3))
