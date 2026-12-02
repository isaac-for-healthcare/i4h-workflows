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
