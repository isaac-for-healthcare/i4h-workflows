# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVTX ranges for the catheter workflow's per-step phases.

The solver's own work shows up in an Nsight Systems capture as Warp kernels,
but the fluoroscopy render, its host round trip for the guidance overlays, and
the recorder's diagnostics are launched from Python and read as an
undifferentiated kernel list without a range around each. ``I4H_NVTX=1`` turns
the ranges on; without it every range is a ``nullcontext`` and costs no CUDA
call, because these sit on paths that run every step for every environment
batch.
"""

from __future__ import annotations

import os
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Iterator

ENABLED = os.environ.get("I4H_NVTX", "").strip().lower() in ("1", "true", "yes", "on")


@contextmanager
def _range(name: str) -> Iterator[None]:
    import torch

    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


def nvtx_range(name: str) -> AbstractContextManager[None]:
    """Mark ``name`` as an NVTX range when ``I4H_NVTX`` is set, and do nothing otherwise."""
    return _range(name) if ENABLED else nullcontext()
