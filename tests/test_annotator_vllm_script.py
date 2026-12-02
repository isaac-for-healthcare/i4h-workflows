# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``tools/annotator/scripts/vllm.sh start`` with ``docker`` and ``uname`` stubbed (NVBug 7035673).

The ``docker`` stub records its arguments instead of starting a container, and ``uname`` reports
x86_64 so the script never takes its DGX Spark branch.
"""

from __future__ import annotations

import os
import shutil
import subprocess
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
