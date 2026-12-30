# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``local-agent/agent-guidance.md``, the instructions OpenCode gives the Local Agent on every turn."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
GUIDANCE = ROOT / "local-agent" / "agent-guidance.md"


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


GATE_CHECK = "Before the final reply, check it against every item below: give each one, or say why it does not apply."


def test_the_final_reply_is_checked_against_the_completion_gate() -> None:
    # NVBug 7074730: final replies left out gate items; the only closing rule asked for a "concise" outcome.
    done = _section("Completion standard")
    for text in ("`## Completion gate`", "item by item", "why it does not apply", "never drop a gate item"):
        assert text in done, text
    assert "If no skill was loaded, say so." in done
    assert "concise user-facing outcome" not in done


def test_the_agent_guide_has_the_same_final_report_rule() -> None:
    # NVBug 7074730: Claude Code, Codex and Cursor read AGENTS.md, not the Local Agent guidance.
    report = AGENTS.read_text().split("\n## Final Report\n", 1)[1].split("\n## ", 1)[0]
    for text in ("`## Completion gate`", "item by item", "why it does not apply", "Never drop a gate item"):
        assert text in report, text


def test_every_skill_gate_starts_with_the_reply_check() -> None:
    # NVBug 7074730: the gate sits at the end of a long skill, read many tool calls before the reply.
    skills = sorted(SKILLS.glob("*/SKILL.md"))
    assert skills
    missing = []
    for path in skills:
        gate = path.read_text().split("\n## Completion gate\n", 1)
        if len(gate) != 2 or not gate[1].lstrip().startswith(GATE_CHECK):
            missing.append(path.parent.name)
    assert missing == []


def test_every_skill_stays_under_the_nv_base_size_limit() -> None:
    # NVBug 7177307: nv-base counts a SKILL.md as len(text) // 4 tokens and fails one of 5000 or more.
    sizes = {path.parent.name: len(path.read_text()) // 4 for path in SKILLS.glob("*/SKILL.md")}
    assert {name: tokens for name, tokens in sizes.items() if tokens >= 5000} == {}


def test_a_live_edit_is_baked_only_when_the_user_asks() -> None:
    # NVBug 7083316: "Add a blue cube" exported the live stage and patched the scene's sources in 2 of 3 runs.
    live = _section("Live scene editing")
    for text in ("never run `live_scene_edit.py export-scene`", "`authoring_info.py snapshot`", "report the live"):
        assert text in live, text
    assert "./local-agent/bridge.sh bake <scene>" in live
    assert "never with `pkill`, `killall`" in live

    create = (SKILLS / "i4h-workflow-create" / "SKILL.md").read_text()
    assert "then bake the confirmed scene" not in create
    assert "bake the confirmed scene only when the user asks to bake, save, or persist" in create

    scene_edit = (SKILLS / "i4h-workflow-scene-edit" / "SKILL.md").read_text()
    bake = scene_edit.split("\n## Iterate live, then let the coding agent bake\n", 1)[1].split("```", 1)[0]
    assert "report it and wait" in bake
    assert "./local-agent/bridge.sh bake <scene>" in bake

    guide = AGENTS.read_text()
    export = guide[: guide.index("live_scene_edit.py export-scene")]
    assert re.split(r"\.\s+", export)[-1].startswith("Only when the user asks to bake, save, or persist"), export[-300:]
    assert "An edit request changes only the live stage" in guide


def test_scene_edit_verification_names_the_tools_that_do_it() -> None:
    # NVBug 7184853: the agent ran no vlcheck.py and no bake-vs-live check; the skill never named vlcheck.py
    # and described the comparison as a manual stop, reopen, inspect and capture sequence.
    visual = _section("Live scene editing")
    for text in ('`--check "<bounded rubric>"`', "`<capture>.vlcheck.json`", "never call a scene visually verified"):
        assert text in visual, text
    assert "`live_scene_edit.py verify-bake`" in visual

    scene_edit = (SKILLS / "i4h-workflow-scene-edit" / "SKILL.md").read_text()
    assert "local-agent/vlcheck.py" in scene_edit
    validate = scene_edit.split("\n## Validate\n", 1)[1].split("\n## ", 1)[0]
    assert "live_scene_edit.py verify-bake --workflow <scene> --snapshot" in validate
    gate = scene_edit.split("\n## Completion gate\n", 1)[1]
    assert "`vlcheck` verdicts (or deferred)" in gate
    assert "`verify-bake` result" in gate


def test_a_task_or_run_mode_names_its_modules_policy_and_checks() -> None:
    # NVBug 7184853 (WF-AI-004): the agent imported isaaclab_arena.envcfg, used HoldPolicy and skipped the light suite.
    rules = _section("Tasks, policies and run modes")
    for text in (
        "`arena/i4h_arena/envcfg/<scene>.py`",
        "`PolicyBase` in `arena/i4h_arena/policies/`",
        "`HoldPolicy` only holds",
        "`TASKS`",
        "do not run `./setup.sh`",
        "`python3 scripts/run_tests.py --suite light`",
    ):
        assert text in rules, text


def test_the_task_example_is_complete_and_names_what_exists() -> None:
    # NVBug 7184853 (WF-AI-004 at 8777325e): with no example the agent guessed Arena's Task API over 15 failed launches.
    assert "`local-agent/references/arena-task-example.md`" in _section("Tasks, policies and run modes")
    example = (ROOT / "local-agent" / "references" / "arena-task-example.md").read_text()
    task, policy, scene = re.findall(r"```python\n(.*?)```", example, re.S)
    classes = {
        node.name: {item.name for item in node.body if isinstance(item, ast.FunctionDef)}
        for source in (task, policy)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ClassDef)
    }
    abstract = {"get_scene_cfg", "get_termination_cfg", "get_events_cfg", "get_mimic_env_cfg"}
    assert abstract <= classes["ClinicWalkTask"]
    assert {"get_action", "reset"} <= classes["ClinicWalkPolicy"]
    # Its imports from this repository exist, apart from the example scene's own modules.
    for module, names in re.findall(r"^from (i4h_arena[\w.]*) import (.+)$", task + policy, re.M):
        if module.endswith(".clinic_walk"):
            continue
        source = (ROOT / "arena" / Path(*module.split("."))).with_suffix(".py").read_text()
        for name in names.split(", "):
            assert re.search(rf"^(?:class|def) {name}\b", source, re.M), f"{module}.{name}"
    assert "ClinicWalkTask(table_box(AUTHORED_ITEMS))" in scene
    modes = yaml.safe_load("".join(re.findall(r"```yaml\n(.*?)```", example, re.S)))["modes"]
    assert modes["rule-based"]["policy"] == "i4h_arena.policies.clinic_walk.ClinicWalkPolicy"
    assert modes["policy"]["server"]["stack"] == "gr00t_n16"


def test_the_general_skill_is_the_last_row_of_the_routing_table() -> None:
    # NVBug 7184853: as the first row it was loaded for edit requests, before the row that matches them.
    rows = [line for line in _section("Load the matching skill first").splitlines() if line.startswith("| ")]
    assert rows[-1].endswith("| `i4h-workflow` |")
