# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``tools/annotator/scripts/vllm.sh`` with ``docker`` and ``uname`` stubbed (NVBug 7035673).

The ``docker`` stub records its arguments instead of starting a container, or reports the annotator's
container as running, and ``uname`` reports x86_64 so the script never takes its DGX Spark branch. The
health checks run against a ``curl`` stub that records each URL, and against the real ``curl`` with a
stand-in vLLM server and a proxy that refuses every connection.
"""

from __future__ import annotations

import http.server
import os
import shutil
import socket
import socketserver
import subprocess
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VLLM_SH = ROOT / "tools" / "annotator" / "scripts" / "vllm.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not installed")


def _start(tmp_path: Path, **overrides: str) -> list[str]:
    stub = tmp_path / "stub"
    stub.mkdir()
    for name, body in (("docker", 'printf \'%s\\n\' "$@" > "$STUB/docker_args"\n'), ("uname", "echo x86_64\n")):
        (stub / name).write_text(f"#!/bin/sh\n{body}")
        (stub / name).chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("I4H_ANNOTATOR_VLLM_")}
    env.update(PATH=f"{stub}:{env['PATH']}", HOME=str(tmp_path), STUB=str(stub), **overrides)
    result = subprocess.run(
        ["bash", str(VLLM_SH), "start"], env=env, capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 0, result.stderr
    return (stub / "docker_args").read_text().splitlines()


@pytest.mark.parametrize(
    ("overrides", "host"),
    [
        ({}, "127.0.0.1"),
        ({"I4H_ANNOTATOR_VLLM_HOST": "0.0.0.0"}, "0.0.0.0"),
        ({"I4H_ANNOTATOR_VLLM_HOST": "192.0.2.10"}, "192.0.2.10"),
    ],
    ids=["default", "wildcard", "specific-address"],
)
def test_vllm_listens_on_loopback_unless_asked(tmp_path, overrides, host) -> None:
    # The container shares the host's network, so --host is the host's own bind address.
    args = _start(tmp_path, **overrides)

    assert args[0] == "run" and "--network=host" in args
    serve = args[args.index("serve") + 1 :]
    assert serve[0] == "Qwen/Qwen3-VL-8B-Instruct"
    assert serve[serve.index("--host") + 1] == host


@pytest.mark.parametrize("mode", ["status", "wait", "ensure"])
@pytest.mark.parametrize(
    ("host", "url_host"),
    [
        ("127.0.0.1", "127.0.0.1"),
        ("192.0.2.10", "192.0.2.10"),
        ("0.0.0.0", "127.0.0.1"),
        ("::", "[::1]"),
        ("2001:db8::10", "[2001:db8::10]"),
    ],
)
def test_health_checks_follow_the_bind_address(tmp_path, mode, host, url_host) -> None:
    stub = tmp_path / "stub"
    stub.mkdir()
    for name, body in {
        "docker": 'echo "fake-container Up i4h-workflows-annotator-vllm"\n',
        "curl": (
            'for arg in "$@"; do\n'
            '  case "$arg" in\n'
            '    http://*) printf "%s\\n" "$arg" >> "$STUB/urls" ;;\n'
            "  esac\n"
            "done\n"
            'case "$arg" in */health) printf 200 ;; *) printf "{}" ;; esac\n'
        ),
    }.items():
        (stub / name).write_text(f"#!/bin/sh\n{body}")
        (stub / name).chmod(0o755)
    env = dict(
        os.environ,
        PATH=f"{stub}:{os.environ['PATH']}",
        STUB=str(stub),
        I4H_ANNOTATOR_VLLM_HOST=host,
        I4H_ANNOTATOR_VLLM_PORT="8123",
        I4H_ANNOTATOR_VLLM_WAIT_TIMEOUT="1",
    )

    result = subprocess.run(["bash", str(VLLM_SH), mode], env=env, capture_output=True, text=True, timeout=10)

    assert result.returncode == 0, result.stdout + result.stderr
    expected = [f"http://{url_host}:8123/health"]
    if mode != "wait":
        expected.append(f"http://{url_host}:8123/v1/models")
    assert (stub / "urls").read_text().splitlines() == expected


class _StandInVllm(http.server.BaseHTTPRequestHandler):
    """Answers like a ready vLLM server and records each path it is asked."""

    def do_GET(self) -> None:
        self.server.paths.append(self.path)
        body = b'{"object": "list", "data": []}' if self.path == "/v1/models" else b""
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def stand_in_vllm() -> Iterator[socketserver.ThreadingTCPServer]:
    # vLLM's default bind. A plain TCP server, unlike http.server's, binds without looking up the host's name.
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _StandInVllm)
    server.daemon_threads = True
    server.paths = []
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join(timeout=10)


@pytest.fixture
def refusing_proxy() -> Iterator[str]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))  # bound but never listening, so every connection to it is refused
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is not installed")
@pytest.mark.parametrize("mode", ["status", "wait", "ensure"])
@pytest.mark.parametrize("no_proxy", [None, "localhost", "127.0.0.1", "127.0.0.0/8"], ids=lambda v: f"no_proxy={v}")
@pytest.mark.parametrize("proxy_from", ["http_proxy", "all_proxy", "curlrc"])
def test_health_checks_reach_vllm_directly_whatever_the_proxy_settings(
    tmp_path, stand_in_vllm, refusing_proxy, proxy_from, no_proxy, mode
) -> None:
    # vLLM runs on this host, so the checks must not go through a proxy, whichever hosts no_proxy exempts.
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "docker").write_text('#!/bin/sh\necho "fake-container Up i4h-workflows-annotator-vllm"\n')
    (stub / "docker").chmod(0o755)
    # Built from scratch, so neither the host's proxy settings nor its ~/.curlrc reach curl.
    env = {
        "PATH": f"{stub}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "I4H_ANNOTATOR_VLLM_PORT": str(stand_in_vllm.server_address[1]),
        "I4H_ANNOTATOR_VLLM_WAIT_TIMEOUT": "2",
    }
    if proxy_from == "curlrc":
        curlrc = f'proxy = "{refusing_proxy}"\n' + (f'noproxy = "{no_proxy}"\n' if no_proxy else "")
        (tmp_path / ".curlrc").write_text(curlrc)
    else:
        env[proxy_from] = refusing_proxy
        if no_proxy is not None:
            env["no_proxy"] = no_proxy

    result = subprocess.run(
        ["bash", str(VLLM_SH), mode], env=env, capture_output=True, text=True, timeout=60, check=False
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert stand_in_vllm.paths == (["/health"] if mode == "wait" else ["/health", "/v1/models"])
