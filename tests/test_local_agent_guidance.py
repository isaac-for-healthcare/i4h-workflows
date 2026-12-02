# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``local-agent/agent-guidance.md``, the instructions OpenCode gives the Local Agent on every turn."""

from __future__ import annotations

from pathlib import Path

GUIDANCE = Path(__file__).resolve().parents[1] / "local-agent" / "agent-guidance.md"


def _section(title: str) -> str:
    return GUIDANCE.read_text().split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]


def test_the_live_session_is_stopped_only_when_the_user_says_so() -> None:
    # NVBug 7074657: an unconditional last step stopped the live scene after every edit or bake.
    live = _section("Live scene editing")
    stops = [line for line in live.splitlines() if "bridge.sh stop" in line]
    assert stops
    assert all("user says stop or exit" in line for line in stops), stops
    assert "Baking does not imply stop" in live


def test_the_agent_is_told_not_to_print_api_keys() -> None:
    # NVBug 7074720: every agent command can read I4H_AGENT_VL_API_KEY, and the agent echoed it into its session.
    rules = [line for line in _section("Root layout and commands").splitlines() if "Never print" in line]
    assert len(rules) == 1, rules
    assert "API key" in rules[0] and "`I4H_AGENT_VL_API_KEY`" in rules[0]
    assert '`[ -n "$I4H_AGENT_VL_API_KEY" ]`' in rules[0]
