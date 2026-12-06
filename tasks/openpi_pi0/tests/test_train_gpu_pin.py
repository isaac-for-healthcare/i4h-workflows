# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PI0 fine-tuning trains on ``--num-gpus`` GPUs, not every GPU on the host (NVBug 7049367).

openpi trains data parallel over every GPU JAX can see and checks the batch
against that count, so ``--num-gpus 1 --batch-size 1`` failed on a two-GPU
host. The shim pins CUDA_VISIBLE_DEVICES before CUDA starts and checks what
openpi would reject late. These tests need neither openpi, JAX nor a GPU: the
driver queries are stubbed, and the run stops where CUDA would first start.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from i4h_tasks.openpi_pi0 import runtime, train  # noqa: E402

TASK = "openpi_pi0/ultrasound_liver_scan"


class _CudaStarted(Exception):
    """Raised where the trainer first asks CUDA for device 0, after the GPUs are chosen."""


@pytest.fixture(autouse=True)
def _isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    # Setting then deleting registers each variable with monkeypatch, so what main() writes is undone.
    for name in ("CUDA_VISIBLE_DEVICES", "LEROBOT_HOME", "HF_LEROBOT_HOME"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def visible_count(host_gpus: int, cuda_visible_devices: str | None) -> int:
    """GPUs the driver sees on a host with ``host_gpus``: CUDA stops at the first index the host lacks."""
    if cuda_visible_devices is None:
        return host_gpus
    count = 0
    for entry in cuda_visible_devices.split(","):
        if not entry.strip().isdigit() or int(entry) >= host_gpus:
            break
        count += 1
    return count


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *argv: str, host_gpus: int = 2):
    """Run the trainer until CUDA would start; return its exit code (or the sentinel) and the GPUs each query saw.

    The driver stub answers as a host with ``host_gpus`` GPUs would, for the CUDA_VISIBLE_DEVICES it is asked under.
    """
    dataset = tmp_path / "lerobot" / "local" / "demo"
    dataset.mkdir(parents=True, exist_ok=True)
    seen: dict[str, str | None] = {}

    def device_count() -> int | None:
        seen["cuda_device_count"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        return visible_count(host_gpus, seen["cuda_device_count"])

    def compute_capability():
        seen["cuda_compute_capability"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        raise _CudaStarted

    monkeypatch.setattr(train, "cuda_device_count", device_count, raising=False)
    monkeypatch.setattr(train, "cuda_compute_capability", compute_capability)
    try:
        result = train.main(["--task", TASK, "--dataset", str(dataset), "--output-dir", str(tmp_path / "out"), *argv])
    except _CudaStarted:
        result = _CudaStarted
    return result, seen


def test_a_one_gpu_run_pins_gpu_0_before_cuda_starts(tmp_path, monkeypatch) -> None:
    """The reported case: two GPUs, --num-gpus left at 1, --batch-size 1."""
    result, seen = _run(tmp_path, monkeypatch, "--batch-size", "1", host_gpus=2)

    assert result is _CudaStarted
    assert seen == {"cuda_device_count": "0", "cuda_compute_capability": "0"}


def test_num_gpus_pins_the_first_n_gpus(tmp_path, monkeypatch) -> None:
    result, seen = _run(tmp_path, monkeypatch, "--num-gpus", "2", "--batch-size", "2", host_gpus=2)

    assert result is _CudaStarted
    assert seen == {"cuda_device_count": "0,1", "cuda_compute_capability": "0,1"}


def test_the_callers_choice_of_gpus_is_kept(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")

    result, seen = _run(tmp_path, monkeypatch, "--batch-size", "1", host_gpus=2)

    assert result is _CudaStarted
    assert seen == {"cuda_device_count": "1", "cuda_compute_capability": "1"}


def test_the_dry_run_reports_the_gpus_and_sets_nothing(tmp_path, monkeypatch, capsys) -> None:
    result, seen = _run(tmp_path, monkeypatch, "--batch-size", "1", "--dry-run")

    assert result == 0
    assert "cuda_visible_devices = '0'" in capsys.readouterr().out
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert seen == {}


@pytest.mark.parametrize("dry_run", [(), ("--dry-run",)])
def test_a_batch_num_gpus_does_not_divide_is_refused(tmp_path, monkeypatch, capsys, dry_run) -> None:
    result, seen = _run(tmp_path, monkeypatch, "--num-gpus", "2", "--batch-size", "1", *dry_run)

    assert result == 2
    assert "must be divisible by --num-gpus 2" in capsys.readouterr().err
    assert seen == {}


def test_num_gpus_must_be_positive(tmp_path, monkeypatch, capsys) -> None:
    result, seen = _run(tmp_path, monkeypatch, "--num-gpus", "0", "--batch-size", "1")

    assert result == 2
    assert "at least 1" in capsys.readouterr().err
    assert seen == {}


def test_more_gpus_than_the_host_has_are_refused(tmp_path, monkeypatch, capsys) -> None:
    result, seen = _run(tmp_path, monkeypatch, "--num-gpus", "2", "--batch-size", "2", host_gpus=1)

    assert result == 2
    assert "only 1 available" in capsys.readouterr().err
    assert seen == {"cuda_device_count": "0,1"}


def test_an_empty_choice_of_gpus_is_kept_and_refused(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    result, seen = _run(tmp_path, monkeypatch, "--batch-size", "1", host_gpus=2)

    assert result == 2
    assert "only 0 available" in capsys.readouterr().err
    assert seen == {"cuda_device_count": ""}


def test_a_batch_the_visible_gpus_do_not_divide_is_refused(tmp_path, monkeypatch, capsys) -> None:
    """The reported case with the caller's two GPUs: openpi would refuse it after computing norm stats."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")

    result, _seen = _run(tmp_path, monkeypatch, "--batch-size", "1", host_gpus=2)

    assert result == 2
    assert "divisible by the 2 GPUs" in capsys.readouterr().err


def test_visible_gpus_num_gpus_does_not_divide_are_refused(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2")

    result, _seen = _run(tmp_path, monkeypatch, "--num-gpus", "2", "--batch-size", "6", host_gpus=3)

    assert result == 2
    assert "does not divide" in capsys.readouterr().err


def test_extra_visible_gpus_train_data_parallel_with_a_warning(tmp_path, monkeypatch, caplog) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")

    with caplog.at_level("WARNING"):
        result, seen = _run(tmp_path, monkeypatch, "--batch-size", "2", host_gpus=2)

    assert result is _CudaStarted
    assert seen["cuda_compute_capability"] == "0,1"
    assert "data parallel over all of them (mesh 2 x 1)" in caplog.text


@pytest.mark.parametrize(
    ("num_gpus", "environ", "expected"),
    [
        (1, {}, "0"),
        (2, {}, "0,1"),
        (2, {"CUDA_VISIBLE_DEVICES": "3"}, "3"),
        (1, {"CUDA_VISIBLE_DEVICES": ""}, ""),
    ],
)
def test_visible_devices(num_gpus, environ, expected) -> None:
    assert runtime.visible_devices(num_gpus, environ) == expected


class FakeLibcuda:
    """The driver calls ``cuda_device_count`` makes."""

    def __init__(self, count: int = 2, *, init_error: int = 0, count_error: int = 0) -> None:
        self.count = count
        self.init_error = init_error
        self.count_error = count_error

    def cuInit(self, _flags) -> int:
        return self.init_error

    def cuDeviceGetCount(self, count) -> int:
        if self.count_error:
            return self.count_error
        count._obj.value = self.count
        return 0


@pytest.mark.parametrize(
    ("libcuda", "expected"),
    [
        (None, None),  # no driver, as on CPU CI
        (FakeLibcuda(init_error=100), 0),  # CUDA_ERROR_NO_DEVICE: nothing visible
        (FakeLibcuda(init_error=999), None),
        (FakeLibcuda(count_error=1), None),
        (FakeLibcuda(2), 2),
    ],
)
def test_the_driver_counts_the_visible_gpus(monkeypatch, libcuda, expected) -> None:
    def load(_name):
        if libcuda is None:
            raise OSError("libcuda.so.1: cannot open shared object file")
        return libcuda

    monkeypatch.setattr(runtime.ctypes, "CDLL", load)

    assert runtime.cuda_device_count() == expected
