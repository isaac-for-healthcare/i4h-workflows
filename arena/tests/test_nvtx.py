# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The catheter workflow's NVTX ranges stay off unless ``I4H_NVTX`` asks for them."""

from __future__ import annotations

import importlib

import pytest
import torch

from i4h_arena.medical import nvtx


@pytest.fixture
def nvtx_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda name: calls.append(("push", name)))
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: calls.append(("pop",)))
    yield calls
    monkeypatch.undo()
    importlib.reload(nvtx)


@pytest.mark.parametrize("value", ["", "0", "off"])
def test_ranges_cost_no_nvtx_call_when_off(monkeypatch, nvtx_calls, value):
    monkeypatch.setenv("I4H_NVTX", value)
    importlib.reload(nvtx)
    with nvtx.nvtx_range("fluoroscopy.update"):
        pass
    assert nvtx_calls == []


def test_ranges_are_pushed_and_popped_when_on(monkeypatch, nvtx_calls):
    monkeypatch.setenv("I4H_NVTX", "1")
    importlib.reload(nvtx)
    with nvtx.nvtx_range("fluoroscopy.update"):
        with nvtx.nvtx_range("fluoroscopy.drr"):
            pass
    assert nvtx_calls == [
        ("push", "fluoroscopy.update"),
        ("push", "fluoroscopy.drr"),
        ("pop",),
        ("pop",),
    ]


def test_a_range_is_popped_when_its_block_raises(monkeypatch, nvtx_calls):
    monkeypatch.setenv("I4H_NVTX", "1")
    importlib.reload(nvtx)
    with pytest.raises(RuntimeError):
        with nvtx.nvtx_range("catheter.diagnostics"):
            raise RuntimeError("boom")
    assert nvtx_calls == [("push", "catheter.diagnostics"), ("pop",)]
