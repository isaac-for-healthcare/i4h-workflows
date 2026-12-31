# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Local Agent's OpenCode skill gate (NVBug 7184853).

Local Agent sessions ran with no skill call: the routing gate in agent-guidance.md was prose only.
local-agent/opencode-plugin/skill-gate.js refuses shell, file and subagent tools until the session has
loaded a repository skill; its node tests drive the plugin's hooks.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "local-agent" / "opencode-plugin"
GUIDANCE = ROOT / "local-agent" / "agent-guidance.md"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js 18 or newer")
def test_the_plugin_hooks() -> None:
    done = subprocess.run(
        ["node", "--test", str(PLUGIN / "skill-gate.test.mjs"), str(PLUGIN / "profile-approval.test.mjs")],
        capture_output=True,
        text=True,
        timeout=300,  # the 114 tests start bash and python many times: about a minute on 4 cores
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_plugin_directory_is_an_es_module_package() -> None:
    # skill-gate.js uses import/export. Without "type": "module" Node 18 and Node 20 before 20.19 load it
    # as CommonJS, and the node tests fail on the named import before any test runs. OpenCode (Bun) loads it
    # either way.
    assert json.loads((PLUGIN / "package.json").read_text())["type"] == "module"


def test_the_refusal_lists_every_skill_in_the_routing_table() -> None:
    # The plugin builds its message from the table; a reformatted table would leave it empty.
    rows = re.findall(r"^\|\s*([^|]+?)\s*\|\s*`([a-z0-9-]+)`\s*\|$", GUIDANCE.read_text(), re.M)
    skills = {skill for _, skill in rows}
    assert skills == {path.parent.name for path in (ROOT / "skills").glob("*/SKILL.md")}
    assert "i4h-workflow" in skills


def test_the_guidance_says_the_gate_is_enforced() -> None:
    gate = GUIDANCE.read_text().split("\n## Mandatory routing gate\n", 1)[1].split("\n## ", 1)[0]
    assert "refuses" in gate
    assert "I4H_AGENT_SKILL_GATE=0" not in gate  # an opt-out for the user, not a hint for the model
