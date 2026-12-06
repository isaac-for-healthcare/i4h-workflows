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
    # NVBug 7074720: the agent echoed the vision key into its session; commands now get only its file.
    rules = [line for line in _section("Root layout and commands").splitlines() if "Never print" in line]
    assert len(rules) == 1, rules
    for text in ("API key", "cat", "`opencode.json`", "`I4H_AGENT_VL_API_KEY_FILE`", "vlcheck.py"):
        assert text in rules[0], text
    assert '[ -n "$I4H_AGENT_VL_API_KEY" ]' not in rules[0]


AGENTS = Path(__file__).resolve().parents[1] / "AGENTS.md"


def test_the_agent_guide_run_examples_add_no_unrequested_options() -> None:
    # NVBug 7187538: the agent copied the only run examples, which carried --headless --record, into a plain request.
    guide = AGENTS.read_text()
    first_checks = guide.split("\n## First Checks\n", 1)[1].split("\n## ", 1)[0]
    blocks = [block.split("```", 1)[0] for block in first_checks.split("```bash\n")[1:]]
    runs = [line for block in blocks for line in block.splitlines() if line.startswith("./run.sh ")]
    # the workflow launches the agent copies, not only ./run.sh list
    assert any("--rule-based" in line for line in runs) and any("--policy" in line for line in runs), runs
    assert not any(flag in line for line in runs for flag in ("--headless", "--record", "--no-cameras")), runs
    assert "opens the simulator window by default" in guide


def test_the_agent_adds_no_run_options_on_its_own() -> None:
    # NVBug 7187538: the Local Agent launched headless unasked, then retried with xvfb-run, EGL and --no-cameras.
    runs = _section("Run requests")
    for option in ("`--headless`", "`--no-cameras`", "`xvfb-run`"):
        assert option in runs, option
    assert "before launch" in runs


def test_a_failed_run_is_reported_not_retried_with_other_options() -> None:
    # NVBug 7187538: after GLXBadFBConfig the agent tried ten option variants without asking.
    runs = _section("Run requests")
    assert "Do not retry with other options" in runs
    assert "unless the user agrees" in runs
    assert "not worked around" in _section("Completion standard")


def test_the_agent_never_deletes_earlier_runs() -> None:
    # NVBug 7187538: the agent ran rm -rf runs/surgical_reach_psm/20261202_* between retries.
    runs = _section("Run requests")
    assert "Never delete or overwrite earlier run directories under `runs/`" in runs


SKILLS = Path(__file__).resolve().parents[1] / "skills"


def test_every_skill_has_a_row_in_the_routing_table() -> None:
    # NVBug 7191760: i4h-workflow-profile was added without a row, so profiling requests had no direct route.
    table = _section("Load the matching skill first")
    skills = sorted(path.parent.name for path in SKILLS.glob("*/SKILL.md"))
    assert skills
    assert [skill for skill in skills if f"| `{skill}` |" not in table] == []
