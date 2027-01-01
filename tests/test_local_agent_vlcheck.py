# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``local-agent/vlcheck.py`` reports the requests it made, not its retry budget (NVBug 7048358)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VLCHECK = ROOT / "local-agent" / "vlcheck.py"


@pytest.fixture
def endpoint():
    """A chat-completions stub that answers every POST with ``state["status"]`` and counts them."""
    state = {"status": 200, "requests": 0, "authorization": None, "limits": [], "replies": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - http.server's naming
            request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            state["requests"] += 1
            state["limits"].append(request.get("max_tokens"))
            state["authorization"] = self.headers.get("Authorization")
            reply = state["replies"].pop(0) if state["replies"] else {"message": {"content": "PASS"}}
            body = json.dumps({"choices": [reply]}).encode() if state["status"] == 200 else b"{}"
            self.send_response(state["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", state
    finally:
        server.shutdown()
        server.server_close()


def _vlcheck(tmp_path, url, *, key=None, key_file=None):
    image = tmp_path / "capture.jpg"
    image.write_bytes(b"\xff\xd8\xff\xd9")
    env = {k: v for k, v in os.environ.items() if not k.startswith("I4H_AGENT_")}
    if key is not None:
        env["I4H_AGENT_VL_API_KEY"] = key
    if key_file is not None:
        env["I4H_AGENT_VL_API_KEY_FILE"] = str(key_file)
    return subprocess.run(
        [sys.executable, str(VLCHECK), "--image", str(image), "--prompt", "rubric", "--url", url, "--retries", "3"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize("status", [401, 403])
def test_an_auth_error_reports_one_attempt_and_names_the_key(tmp_path, endpoint, status) -> None:
    url, state = endpoint
    state["status"] = status

    result = _vlcheck(tmp_path, url, key="not-a-real-key")

    assert result.returncode == 1
    assert state["requests"] == 1
    assert f"VLCHECK ERROR ({url}) after 1 attempt(s): HTTP Error {status}" in result.stderr
    assert result.stderr.rstrip().endswith("; not retried; check I4H_AGENT_VL_API_KEY")
    assert "not-a-real-key" not in result.stderr


def test_an_auth_error_without_a_key_says_none_is_set(tmp_path, endpoint) -> None:
    url, state = endpoint
    state["status"] = 401

    result = _vlcheck(tmp_path, url)

    assert "after 1 attempt(s)" in result.stderr
    assert "I4H_AGENT_VL_API_KEY is not set (outside the local agent, export it" in result.stderr
    assert "I4H_AGENT_VL_API_KEY_FILE is unset or empty" in result.stderr


def test_another_client_error_is_not_retried(tmp_path, endpoint) -> None:
    url, state = endpoint
    state["status"] = 404

    result = _vlcheck(tmp_path, url)

    assert state["requests"] == 1
    assert result.stderr.rstrip().endswith("after 1 attempt(s): HTTP Error 404: Not Found; not retried")


def test_a_server_error_is_retried_and_reports_every_attempt(tmp_path, endpoint) -> None:
    url, state = endpoint
    state["status"] = 503

    result = _vlcheck(tmp_path, url)

    assert result.returncode == 1
    assert state["requests"] == 3
    assert f"VLCHECK ERROR ({url}) after 3 attempt(s): HTTP Error 503" in result.stderr
    assert "not retried" not in result.stderr


def test_a_verdict_is_printed(tmp_path, endpoint) -> None:
    url, _ = endpoint

    result = _vlcheck(tmp_path, url)

    assert result.returncode == 0
    assert result.stdout.strip() == "PASS"


# NVBug 7074720: under the Local Agent the key arrives only as I4H_AGENT_VL_API_KEY_FILE.


def test_a_key_from_the_file_alone_is_sent(tmp_path, endpoint) -> None:
    url, state = endpoint
    key_file = tmp_path / "vl-key"
    key_file.write_text("file-key\n")

    result = _vlcheck(tmp_path, url, key_file=key_file)

    assert result.returncode == 0, result.stderr
    assert state["authorization"] == "Bearer file-key"  # the trailing newline is stripped


def test_the_environment_key_wins_over_the_file(tmp_path, endpoint) -> None:
    url, state = endpoint
    key_file = tmp_path / "vl-key"
    key_file.write_text("file-key")

    result = _vlcheck(tmp_path, url, key="env-key", key_file=key_file)

    assert result.returncode == 0, result.stderr
    assert state["authorization"] == "Bearer env-key"


@pytest.mark.parametrize("problem", ["missing", "unreadable"])
def test_an_unreadable_key_file_fails_before_any_request(tmp_path, endpoint, problem) -> None:
    url, state = endpoint
    key_file = tmp_path / "vl-key"
    if problem == "unreadable":
        if os.geteuid() == 0:
            pytest.skip("root reads a mode-000 file")
        key_file.write_text("secret-file-key")
        key_file.chmod(0)

    result = _vlcheck(tmp_path, url, key_file=key_file)

    assert result.returncode == 1
    assert state["requests"] == 0
    assert f"cannot read I4H_AGENT_VL_API_KEY_FILE ({key_file})" in result.stderr
    assert "secret-file-key" not in result.stderr


def test_an_empty_key_file_counts_as_no_key(tmp_path, endpoint) -> None:
    url, state = endpoint
    state["status"] = 401
    key_file = tmp_path / "vl-key"
    key_file.write_text("\n")

    result = _vlcheck(tmp_path, url, key_file=key_file)

    assert state["authorization"] is None
    assert "I4H_AGENT_VL_API_KEY is not set" in result.stderr
    assert "I4H_AGENT_VL_API_KEY_FILE is unset or empty" in result.stderr


def test_an_auth_error_with_a_file_key_names_the_file(tmp_path, endpoint) -> None:
    url, state = endpoint
    state["status"] = 401
    key_file = tmp_path / "vl-key"
    key_file.write_text("not-a-real-key")

    result = _vlcheck(tmp_path, url, key_file=key_file)

    assert result.returncode == 1
    assert state["requests"] == 1
    assert "; not retried; check the key in I4H_AGENT_VL_API_KEY_FILE" in result.stderr
    assert "not-a-real-key" not in result.stderr


@pytest.mark.parametrize("content", [None, "", "The user asks whether the table is"])
def test_a_reply_cut_off_at_the_limit_is_asked_again_with_more_room(tmp_path, endpoint, content) -> None:
    """NVBug 7184853 (WF-AI-004): a reasoning model spent all 500 tokens before its answer, so no verdict came back."""
    url, state = endpoint
    state["replies"] = [{"message": {"content": content}, "finish_reason": "length"}]

    result = _vlcheck(tmp_path, url)

    assert (result.returncode, result.stdout) == (0, "PASS\n")
    assert state["limits"] == [2048, 4096]


def test_a_reply_that_never_ends_is_an_error_not_a_verdict(tmp_path, endpoint) -> None:
    url, state = endpoint
    state["replies"] = [{"message": {"content": "YES or"}, "finish_reason": "length"}] * 3

    result = _vlcheck(tmp_path, url)

    assert (result.returncode, result.stdout) == (1, "")
    assert "after 3 attempt(s): the reply was cut off at --max-tokens 8192" in result.stderr


def test_an_empty_reply_is_retried_then_an_error(tmp_path, endpoint) -> None:
    url, state = endpoint
    state["replies"] = [{"message": {"content": None}, "finish_reason": "stop"}] * 3

    result = _vlcheck(tmp_path, url)

    assert (result.returncode, result.stdout) == (1, "")
    assert "the model returned an empty reply" in result.stderr
    assert state["limits"] == [2048] * 3
