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


def _allows(message: str) -> tuple[bool, bool, bool]:
    asks = user_request.bake_words, user_request.stop_request, user_request.asks_for_source_work
    return tuple(bool(ask(message)) for ask in asks)


@pytest.mark.parametrize("joint", [", then ", ". Then ", "\nThen ", " and then "])
@pytest.mark.parametrize(
    "quote", ["Save the scene. Stop the bridge.", "Move G1. Save the scene and stop.", "Edit g1_cart.py."]
)
def test_a_quoted_instruction_counts_only_as_the_sentence_around_it_does(quote: str, joint: str) -> None:
    waits = ["If I approve", "Unless I object", "Move G1 and wait for my ok", "Only when I say so"]
    after = [" once I approve.", " \u2014 only if I approve.", ", but only after I say so."]
    for message in [f'{lead}{joint}"{quote}"' for lead in waits] + [f'Move G1{joint}"{quote}"{end}' for end in after]:
        assert _allows(message) == (False, False, False), message
    plain = (quote.startswith(("Save", "Move")),) * 2 + (quote.startswith("Edit"),)
    for lead in ("Move the box", "When both cameras match"):
        assert _allows(f'{lead}{joint}"{quote}"') == plain, lead


HOLDS = ["Only if I approve.", "Wait for my approval.", "Ask me first.", "Ask for my OK.", "Unless I object."]


@pytest.mark.parametrize("hold", HOLDS)
@pytest.mark.parametrize(
    "form",
    [
        "{hold} {asks}",
        "{asks} {hold}",
        "Move G1. {hold}\n{asks}",
        "1) Move G1.\n2) {hold}\n3) {asks}",
        '{hold} Then "{asks}"',
        'Move G1, then "{asks}" {hold}',
        "{hold}\n\nMove the box.\n\n{asks}",
    ],
)
def test_a_message_that_keeps_a_decision_for_the_user_allows_nothing(form: str, hold: str) -> None:
    for asks in ("Save the scene.", "Stop the bridge.", "Save the scene and stop.", "Edit g1_cart.py."):
        message = form.format(hold=hold, asks=asks)
        assert _allows(message) == (False, False, False), message


def test_words_said_only_under_a_condition_do_not_authorize_a_bake() -> None:
    message = 'Save the scene. If I approve, then "Save the scene and stop."'
    assert not user_request.allows_words("Save the scene.", message)  # which of the two it covers is not guessed
    assert not user_request.allows_words("Save the scene and stop.", message)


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


@pytest.mark.parametrize(
    ("message", "only"),
    [
        ("Stop.", True),
        ("Stop the bridge.", True),
        ("Save the scene, then stop.", True),
        ("Great, thanks. Stop the session.", True),
        ("Bake all changes and stop. Report what was saved.", True),
        ("Stop the bridge and open the scene again.", False),
        ("Save it, stop, and reopen it.", False),
        ("Stop the bridge. Then add a lamp to g1_cart live.", False),
        ("Move the cart.", False),
        ("Do not stop the bridge.", False),
    ],
)
def test_a_message_that_asks_only_for_the_stop_is_recognized(message: str, only: bool) -> None:
    assert _read(message)["only_stop"] is only


def test_the_answer_names_the_sentence_that_asks() -> None:
    assert _read("Move the cart. Save the scene. Then stop.")["bake"] == "save the scene."
    assert _read("") == {"bake": "", "stop": "", "source": False, "stay": False, "only_stop": False}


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
