# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PI0 fine-tuning logs to Weights & Biases only when asked to (NVBug 6941887).

These tests need neither openpi nor JAX, so the light CI suite runs them from
the ``workflows`` environment; ``test_train.py`` covers the openpi hand-off.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from i4h_tasks.openpi_pi0 import train  # noqa: E402

TASK = "openpi_pi0/ultrasound_liver_scan"


@pytest.mark.parametrize(
    ("flag", "manifest", "environ", "expected"),
    [
        # The environment never turns logging on: not a key, a login, or a mode.
        (None, {}, {}, False),
        (None, {}, {"WANDB_API_KEY": "key"}, False),
        (None, {}, {"WANDB_MODE": "offline"}, False),
        (None, {"wandb": False}, {"WANDB_API_KEY": "key"}, False),
        # The manifest, then the flag, do.
        (None, {"wandb": True}, {}, True),
        (True, {}, {}, True),
        (True, {"wandb": False}, {}, True),
        (False, {"wandb": True}, {"WANDB_API_KEY": "key"}, False),
        # A requested run honours WANDB_MODE.
        (True, {}, {"WANDB_MODE": "offline"}, True),
        (True, {}, {"WANDB_MODE": "disabled"}, False),
        (None, {"wandb": True}, {"WANDB_MODE": "Disabled "}, False),
    ],
)
def test_wandb_is_an_explicit_opt_in(flag, manifest, environ, expected) -> None:
    enabled, _reason = train.wandb_enabled(flag, manifest, environ)

    assert enabled is expected


def test_the_decision_names_what_made_it() -> None:
    assert train.wandb_enabled(None, {}, {})[1] == "train.wandb: false in the task manifest"
    assert train.wandb_enabled(True, {}, {"WANDB_MODE": "offline"})[1] == "--wandb, WANDB_MODE=offline"
    assert train.wandb_enabled(True, {}, {"WANDB_MODE": "disabled"})[1] == "WANDB_MODE=disabled"


def test_a_non_boolean_manifest_value_is_rejected() -> None:
    with pytest.raises(ValueError, match="train.wandb must be true or false"):
        train.wandb_enabled(None, {"wandb": "yes"}, {})


def _checkpoints(root: Path, *steps: int, wandb_id: bool = False, train_state: bool = True) -> Path:
    """openpi's checkpoint layout; ``train_state=False`` is what a low-memory run saves."""
    directory = root / "robotic_ultrasound" / train.EXP_NAME
    directory.mkdir(parents=True)
    for step in steps:
        (directory / str(step) / "params").mkdir(parents=True)
        if train_state:
            (directory / str(step) / "train_state").mkdir()
    (directory / f"{max(steps, default=0)}.orbax-checkpoint-tmp-1").mkdir()
    if wandb_id:
        (directory / "wandb_id.txt").write_text("abc123")
    return directory


def test_a_resume_of_a_run_trained_without_wandb_is_recognised(tmp_path) -> None:
    """openpi reads wandb_id.txt on resume, and writes it only when W&B was on."""
    assert train.resumes_without_wandb_run(_checkpoints(tmp_path / "off", 0, 1000), overwrite=False)
    assert not train.resumes_without_wandb_run(_checkpoints(tmp_path / "on", 1000, wandb_id=True), overwrite=False)
    # openpi does not resume these: nothing, or only step 0, was saved; or --overwrite wipes it.
    assert not train.resumes_without_wandb_run(_checkpoints(tmp_path / "empty"), overwrite=False)
    assert not train.resumes_without_wandb_run(_checkpoints(tmp_path / "zero", 0), overwrite=False)
    assert not train.resumes_without_wandb_run(_checkpoints(tmp_path / "wiped", 1000), overwrite=True)
    assert not train.resumes_without_wandb_run(tmp_path / "missing", overwrite=False)


def _dry_run(tmp_path: Path, capsys, *argv: str) -> str:
    dataset = tmp_path / "lerobot" / "local" / "demo"
    dataset.mkdir(parents=True, exist_ok=True)
    code = train.main(
        ["--task", TASK, "--dataset", str(dataset), "--output-dir", str(tmp_path / "out"), "--dry-run", *argv]
    )
    assert code == 0
    return capsys.readouterr().out


def test_dry_run_reports_the_wandb_decision(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setenv("WANDB_API_KEY", "key")
    monkeypatch.delenv("WANDB_MODE", raising=False)

    assert "wandb = False" in _dry_run(tmp_path, capsys)
    assert "wandb = True" in _dry_run(tmp_path, capsys, "--wandb")


def test_wandb_stays_off_when_resuming_a_run_trained_without_it(monkeypatch, tmp_path, capsys, caplog) -> None:
    monkeypatch.delenv("WANDB_MODE", raising=False)
    _checkpoints(tmp_path / "out", 0, 100)

    with caplog.at_level("WARNING"):
        out = _dry_run(tmp_path, capsys, "--wandb")

    assert "wandb = False" in out
    assert "resuming a run trained without W&B" in out
    assert "no W&B run to resume" in caplog.text


@pytest.mark.parametrize(
    ("flag", "integrated", "environ", "expected"),
    [
        # A GPU that shares the host's memory (DGX Spark's GB10) trains in the low-memory mode (NVBug 7010646).
        (None, True, {}, True),
        # A GPU with its own memory keeps openpi's defaults; an unknown one is decided once CUDA answers.
        (None, False, {}, False),
        (None, None, {}, None),
        # The flag, then I4H_PI0_LOW_MEMORY, override the GPU either way.
        (True, False, {}, True),
        (False, True, {}, False),
        (None, False, {"I4H_PI0_LOW_MEMORY": "1"}, True),
        (None, None, {"I4H_PI0_LOW_MEMORY": " On"}, True),
        (None, True, {"I4H_PI0_LOW_MEMORY": "0"}, False),
        (False, False, {"I4H_PI0_LOW_MEMORY": "1"}, False),
        (None, True, {"I4H_PI0_LOW_MEMORY": ""}, True),
    ],
)
def test_the_low_memory_mode_follows_the_gpu_unless_overridden(flag, integrated, environ, expected) -> None:
    enabled, _reason = train.low_memory_mode(flag, integrated, environ)

    assert enabled is expected


def test_the_low_memory_decision_names_what_made_it() -> None:
    assert train.low_memory_mode(None, True, {})[1] == "the GPU shares the host's memory"
    assert train.low_memory_mode(True, False, {})[1] == "--low-memory"
    assert train.low_memory_mode(None, False, {"I4H_PI0_LOW_MEMORY": "1"})[1] == "I4H_PI0_LOW_MEMORY=1"


def test_a_malformed_low_memory_override_is_rejected(monkeypatch, tmp_path, capsys) -> None:
    with pytest.raises(ValueError, match="I4H_PI0_LOW_MEMORY must be 1 or 0"):
        train.low_memory_mode(None, True, {"I4H_PI0_LOW_MEMORY": "maybe"})

    monkeypatch.setenv("I4H_PI0_LOW_MEMORY", "maybe")
    dataset = tmp_path / "lerobot" / "local" / "demo"
    dataset.mkdir(parents=True)
    code = train.main(["--task", TASK, "--dataset", str(dataset), "--output-dir", str(tmp_path / "out"), "--dry-run"])

    assert code == 2
    assert "I4H_PI0_LOW_MEMORY must be 1 or 0" in capsys.readouterr().err


def test_dry_run_reports_the_low_memory_decision(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.delenv("I4H_PI0_LOW_MEMORY", raising=False)

    # The dry run starts no CUDA, so the GPU decides only at training time.
    assert "low_memory = None" in _dry_run(tmp_path, capsys)
    assert "low_memory = True" in _dry_run(tmp_path, capsys, "--low-memory")
    monkeypatch.setenv("I4H_PI0_LOW_MEMORY", "0")
    assert "low_memory = False" in _dry_run(tmp_path, capsys)


def test_a_low_memory_run_refuses_to_resume_a_checkpoint(monkeypatch, tmp_path, capsys) -> None:
    """A low-memory checkpoint has no optimizer state; openpi's resume would fail after loading the data."""
    monkeypatch.delenv("I4H_PI0_LOW_MEMORY", raising=False)
    _checkpoints(tmp_path / "out", 20)
    dataset = tmp_path / "lerobot" / "local" / "demo"
    dataset.mkdir(parents=True)
    argv = ["--task", TASK, "--dataset", str(dataset), "--output-dir", str(tmp_path / "out"), "--dry-run"]

    assert train.main([*argv, "--low-memory"]) == 2
    assert "the low-memory mode cannot resume one; pass --overwrite" in capsys.readouterr().err
    # --overwrite wipes it, and a full-memory run resumes it as before.
    assert train.main([*argv, "--low-memory", "--overwrite"]) == 0
    assert train.main([*argv, "--no-low-memory"]) == 0


@pytest.mark.parametrize("mode", [["--no-low-memory"], []])
def test_no_run_resumes_a_low_memory_checkpoint(monkeypatch, tmp_path, capsys, mode) -> None:
    """A checkpoint without train_state fails openpi's resume late, so a full-memory run refuses it too."""
    monkeypatch.delenv("I4H_PI0_LOW_MEMORY", raising=False)
    _checkpoints(tmp_path / "out", 20, train_state=False)
    dataset = tmp_path / "lerobot" / "local" / "demo"
    dataset.mkdir(parents=True)
    argv = ["--task", TASK, "--dataset", str(dataset), "--output-dir", str(tmp_path / "out"), "--dry-run", *mode]

    assert train.main(argv) == 2
    assert "step 20 has only the inference params), which cannot be resumed; pass --overwrite" in (
        capsys.readouterr().err
    )
    assert train.main([*argv, "--overwrite"]) == 0


def test_only_the_latest_step_decides_the_resume(tmp_path) -> None:
    """openpi resumes the latest step, so an older params-only step does not matter, and step 0 alone is no resume."""
    full = _checkpoints(tmp_path / "full", 10, 20)
    (full / "30" / "params").mkdir(parents=True)
    assert "step 30" in train._unresumable(full, overwrite=False, low_memory=False)
    (full / "30" / "train_state").mkdir()
    assert train._unresumable(full, overwrite=False, low_memory=False) is None
    assert (
        train._unresumable(_checkpoints(tmp_path / "zero", 0, train_state=False), overwrite=False, low_memory=None)
        is None
    )


def test_a_partial_save_is_not_a_saved_step(tmp_path) -> None:
    """A trainer killed in its save leaves ``<step>.orbax-checkpoint-tmp-*``, which openpi does not resume."""
    assert train.saved_steps(_checkpoints(tmp_path / "killed")) == []
    assert train.saved_steps(_checkpoints(tmp_path / "saved", 0, 20)) == [0, 20]
    assert train.saved_steps(tmp_path / "missing") == []


def test_the_params_only_save_replaces_the_one_openpi_calls() -> None:
    """openpi's loop calls _checkpoints.save_state; an openpi that saves otherwise is refused, not silently kept."""
    checkpoints = SimpleNamespace(save_state=lambda *args: None, _split_params=lambda state: state)
    openpi_train = SimpleNamespace(_checkpoints=checkpoints)

    train.install_params_only_save(openpi_train, checkpoints)

    assert openpi_train._checkpoints.save_state is train.save_params_only
    for renamed in (
        SimpleNamespace(_checkpoints=SimpleNamespace(save_state=None, _split_params=None)),
        SimpleNamespace(save_state=checkpoints.save_state),
    ):
        with pytest.raises(RuntimeError, match="the low-memory mode cannot replace its save"):
            train.install_params_only_save(renamed, checkpoints)
    with pytest.raises(RuntimeError, match="cannot replace its save"):
        train.install_params_only_save(
            SimpleNamespace(_checkpoints=(split_gone := SimpleNamespace(save_state=print))), split_gone
        )
