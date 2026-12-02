# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared phase ranges remain disabled outside an explicitly profiled rollout."""

from __future__ import annotations

import pytest
import torch

from i4h_arena import profiling as nvtx


@pytest.fixture
def nvtx_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda name: calls.append(("push", name)))
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: calls.append(("pop",)))
    yield calls
    monkeypatch.undo()


def test_ranges_cost_no_nvtx_call_when_off(nvtx_calls):
    with nvtx.phase("fluoroscopy.update"):
        pass
    assert nvtx_calls == []


def test_ranges_are_pushed_and_popped_when_on(monkeypatch, nvtx_calls):
    with nvtx.phases_enabled(), nvtx.phase("fluoroscopy.update"):
        with nvtx.phase("fluoroscopy.drr"):
            pass
    assert nvtx_calls == [
        ("push", "fluoroscopy.update"),
        ("push", "fluoroscopy.drr"),
        ("pop",),
        ("pop",),
    ]


def test_a_range_is_popped_when_its_block_raises(monkeypatch, nvtx_calls):
    with pytest.raises(RuntimeError), nvtx.phases_enabled():
        with nvtx.phase("catheter.diagnostics"):
            raise RuntimeError("boom")
    assert nvtx_calls == [("push", "catheter.diagnostics"), ("pop",)]
