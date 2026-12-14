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
#: The option with the value ``stop`` exactly: ``stop-shutdown`` (nsys's default) is the bug.
LETS_THE_RUN_FINISH = re.compile(r"--capture-range-end[= ]stop(?![-\w])")
DOCUMENTS = (
    "README.md",
    "docs/workflows/endoluminal-profiling-audit.md",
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
        if not LETS_THE_RUN_FINISH.search(command)
    ]
    assert not missing, "nsys commands without --capture-range-end=stop:\n" + "\n".join(missing)


def test_only_the_stop_value_counts() -> None:
    assert LETS_THE_RUN_FINISH.search("nsys profile --capture-range-end=stop ./run.sh x")
    assert LETS_THE_RUN_FINISH.search('"... --capture-range-end=stop"')
    assert not LETS_THE_RUN_FINISH.search("nsys profile --capture-range-end=stop-shutdown ./run.sh x")
    assert not LETS_THE_RUN_FINISH.search("nsys profile --capture-range-end=stop-shutdown:2 ./run.sh x")
    assert not LETS_THE_RUN_FINISH.search("nsys profile --capture-range=cudaProfilerApi ./run.sh x")
