# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a user's message allows the Local Agent (NVBugs 7083316, 7184853), one message per line of the JSON table."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "local-agent" / "user_request.py"
spec = importlib.util.spec_from_file_location("user_request", SCRIPT)
user_request = importlib.util.module_from_spec(spec)
spec.loader.exec_module(user_request)

MESSAGES = json.loads((Path(__file__).parent / "local_agent_requests.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("allowed", MESSAGES)
def test_a_message_allows_what_it_instructs_and_nothing_else(allowed: str) -> None:
    wrong = {}
    as_opencode_run = [
        json.dumps(message, ensure_ascii=False).replace("\\n", "\n")
        for message in MESSAGES[allowed]
        if message[0] != '"'
    ]
    for message in MESSAGES[allowed] + as_opencode_run:
        found = ["save"] if user_request.bake_words(message) else []
        found += [user_request.stop_request(message)] if user_request.stop_request(message) else []
        found += ["source"] if user_request.asks_for_source_work(message) else []
        if (" + ".join(found) or "nothing") != allowed:
            wrong[message] = found
    assert not wrong


def _read(message: str, *args: str) -> dict:
    run = subprocess.run(
        [sys.executable, "-I", SCRIPT, *args], input=message, capture_output=True, text=True, check=True
    )
    return json.loads(run.stdout)


@pytest.mark.parametrize(
    ("message", "words", "own"),
    [
        ("Move G1. Save the scene, stop, and reopen.", "Save the scene, stop, and reopen.", True),
        ("Move G1. Save the scene, stop, and reopen.", "save the scene", False),  # not the whole sentence
        ("Move G1. Save the scene.", "Persist the edits.", False),  # the agent's words, not the user's
        ("Save the scene. No, do not save it.", "Save the scene.", False),  # taken back
        ('If I say "save it" later, will the pose survive?', "save it", False),  # only mentioned
        ('Add a lamp, then "Save the scene."', "Save the scene.", True),
        ("Add a table.\n  - Bake all changes and stop.", "- bake all changes and stop.", True),
        ("Should I save it?", "Save it", False),
    ],
)
def test_the_words_of_a_bake_are_the_users_own_request(message: str, words: str, own: bool) -> None:
    assert _read(message, f"--words={words}")["words"] is own


def test_the_answer_names_the_sentence_that_asks() -> None:
    assert _read("Move the cart. Save the scene. Then stop.")["bake"] == "save the scene."
    assert _read("") == {"bake": "", "stop": "", "source": False, "stay": False}


@pytest.mark.parametrize(
    ("message", "stays"),
    [
        ("Move G1. Refresh and check both images, then leave the bridge running.", True),
        ("Report the measured joint pose, but leave the bridge running.", True),
        ("Leave the bridge running and report the measured joints.", True),
        ("Move the cart. Do not stop the session.", True),
        ("Bake it, but keep the live session open.", True),
        ("Move the cart. Keep the gripper open.", False),
        ("Do not leave the bridge running.", False),
        ("Should I leave the bridge running?", False),
        ("Stop the bridge.", False),
        ("Leave the bridge running. No, stop the bridge.", False),
        ("Move the cart.", False),
    ],
)
def test_a_request_to_leave_the_session_running_is_recognized(message: str, stays: bool) -> None:
    assert _read(message)["stay"] is stays
