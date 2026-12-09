# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check CUDA ordinals in the selected runtime before starting Kit or a trainer."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path


def physical_gpu_ids() -> dict[str, str]:
    """Physical index to UUID on the current host/container, without a simulator runtime."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        return dict(
            tuple(part.strip() for part in line.split(",", 1)) for line in result.stdout.splitlines() if line.strip()
        )
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise ValueError("cannot enumerate physical GPUs with nvidia-smi") from error


def physical_gpu_identity(selector: str, inventory: dict[str, str]) -> str:
    """Resolve one physical index or unambiguous GPU UUID prefix, as used in child masks."""
    if selector in inventory:
        return inventory[selector]
    matches = [uuid for uuid in inventory.values() if selector.startswith("GPU-") and uuid.startswith(selector)]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(
        f"GPU {selector!r} is unavailable or ambiguous; physical indices: {', '.join(inventory) or 'none'}"
    )


def validate_cuda_device(device: str, python: Path) -> None:
    """Use the runtime's CUDA enumeration, including its visibility mask, without importing Kit.

    The subprocess inherits the caller's visibility mask. Torch remains in the selected
    environment, not this lightweight package.
    """
    if device == "cpu":
        return
    match = re.fullmatch(r"cuda(?::([0-9]+))?", device)
    if match is None:
        raise ValueError(f"unsupported simulation device {device!r}; use cpu, cuda or cuda:N")
    index = int(match.group(1) or 0)
    try:
        result = subprocess.run(
            [str(python), "-c", "import torch; print(torch.cuda.device_count())"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        count = int(result.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise ValueError(f"cannot validate {device!r} with {python}; check that runtime's Torch/CUDA setup") from error
    if index >= count:
        raise ValueError(f"device {device!r} is unavailable: the selected runtime sees {count} CUDA device(s)")
