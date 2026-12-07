# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures for CPU-only RL configuration and worker-boundary tests."""

import pytest


@pytest.fixture
def two_gpus(monkeypatch):
    """Resolve placement against a fixed inventory without querying the host driver."""
    from i4h_rl.backends import rlinf

    monkeypatch.setattr(rlinf, "physical_gpu_ids", lambda: {"0": "GPU-aaaa", "1": "GPU-bbbb"})
    monkeypatch.delenv("I4H_RL_MODEL_GPU", raising=False)
    monkeypatch.delenv("I4H_RL_SIM_GPU", raising=False)
