# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every documented ``nsys profile`` capture of ``--nsys-range`` lets the run finish.

nsys's default ``--capture-range-end`` is ``stop-shutdown``: when the capture
closes at ``cudaProfilerStop`` it stops the application, so the run never logs
the closed line and Arena never writes its evaluation report (NVBug 7184860).
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = (
    "README.md",
    "arena/i4h_arena/profiling.py",
    "skills/i4h-workflow-profile/SKILL.md",
    "skills/i4h-workflow-profile/evals/evals.json",
)


def _commands(text: str) -> list[str]:
    """Logical lines (backslash continuations joined) that run an nsys capture range."""
    joined = re.sub(r"\\\n\s*", " ", text)
    lines = joined.splitlines()
    return [line for line in lines if "nsys profile" in line and "--capture-range=cudaProfilerApi" in line]


def test_documented_commands_are_found() -> None:
    for name in DOCUMENTS:
        assert _commands((ROOT / name).read_text(encoding="utf-8")), f"{name} no longer documents the capture command"


def test_documented_captures_let_the_run_finish() -> None:
    missing = [
        f"{name}: {command.strip()}"
        for name in DOCUMENTS
        for command in _commands((ROOT / name).read_text(encoding="utf-8"))
        if "--capture-range-end=stop" not in command
    ]
    assert not missing, "nsys commands without --capture-range-end=stop:\n" + "\n".join(missing)
