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
    [({}, "127.0.0.1"), ({"I4H_ANNOTATOR_VLLM_HOST": "0.0.0.0"}, "0.0.0.0")],
    ids=["default", "I4H_ANNOTATOR_VLLM_HOST"],
)
def test_vllm_listens_on_loopback_unless_asked(tmp_path, overrides, host) -> None:
    # The container shares the host's network, so --host is the host's own bind address.
    args = _start(tmp_path, **overrides)

    assert args[0] == "run" and "--network=host" in args
    serve = args[args.index("serve") + 1 :]
    assert serve[0] == "Qwen/Qwen3-VL-8B-Instruct"
    assert serve[serve.index("--host") + 1] == host
