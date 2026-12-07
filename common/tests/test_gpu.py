# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU preflight uses physical identities for RL and runtime ordinals for Kit."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from i4h_common import gpu


@pytest.mark.parametrize("count,device,valid", [(0, "cuda", False), (2, "cuda:1", True), (2, "cuda:9", False)])
def test_runtime_cuda_count_controls_ordinal_validity(monkeypatch, count, device, valid):
    def probe(command, **kwargs):
        assert command[0] == "/runtime/bin/python"
        assert "torch.cuda.device_count()" in command[2]
        assert kwargs["timeout"] == 30
        return SimpleNamespace(stdout=str(count))

    monkeypatch.setattr(gpu.subprocess, "run", probe)
    if valid:
        gpu.validate_cuda_device(device, Path("/runtime/bin/python"))
    else:
        with pytest.raises(ValueError, match="unavailable"):
            gpu.validate_cuda_device(device, Path("/runtime/bin/python"))


def test_cpu_needs_no_gpu_probe(monkeypatch):
    monkeypatch.setattr(gpu.subprocess, "run", lambda *a, **k: pytest.fail("CPU must not query CUDA"))
    gpu.validate_cuda_device("cpu", Path("/missing/runtime"))


@pytest.mark.parametrize("error", [FileNotFoundError(), subprocess.TimeoutExpired("probe", 30)])
def test_failed_cuda_probe_does_not_report_success(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(gpu.subprocess, "run", fail)
    with pytest.raises(ValueError, match="cannot validate 'cuda:9'"):
        gpu.validate_cuda_device("cuda:9", Path("/missing/runtime"))


def test_physical_gpu_indices_and_uuid_aliases_resolve_to_one_identity(monkeypatch):
    monkeypatch.setattr(gpu.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="0, GPU-aaaa\n1, GPU-bbbb\n"))
    inventory = gpu.physical_gpu_ids()
    assert gpu.physical_gpu_identity("0", inventory) == gpu.physical_gpu_identity("GPU-aaa", inventory)
    with pytest.raises(ValueError, match="unavailable"):
        gpu.physical_gpu_identity("9", inventory)
    with pytest.raises(ValueError, match="ambiguous"):
        gpu.physical_gpu_identity("GPU-", inventory)
