# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""docker/README.md's run.sh commands work as written (NVBug 7173566)."""

from __future__ import annotations

import importlib.util
import re
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "docker" / "README.md"
SPEC = importlib.util.spec_from_file_location("i4h_run_workflow_docker_readme", ROOT / "scripts" / "run_workflow.py")
run_workflow = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = run_workflow
SPEC.loader.exec_module(run_workflow)


def _run_sh_commands(text: str) -> list[list[str]]:
    """The arguments of each ``i4h-docker ./run.sh ...`` line."""
    prefix = "i4h-docker ./run.sh "
    return [shlex.split(line[len(prefix) :]) for line in text.splitlines() if line.startswith(prefix)]


def test_run_sh_accepts_every_command_in_the_readme() -> None:
    commands = _run_sh_commands(README.read_text())
    assert commands
    for argv in commands:
        run_workflow.plan(argv)  # argparse exits 2 on an option run.sh does not take


def test_visual_validation_records_the_file_the_annotator_grades() -> None:
    section = README.read_text().split("\n## Visual validation\n", 1)[1].split("\n## ", 1)[0]
    commands = _run_sh_commands(section)
    assert len(commands) == 1, "Visual validation names no complete ./run.sh recording command"
    built = run_workflow.plan(commands[0])
    graded = re.search(r"i4h-annotator .* offline (\S+)", section)
    assert graded is not None
    assert built.record == Path(graded.group(1))
