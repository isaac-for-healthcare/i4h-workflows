# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``i4h-docker`` function docker/README.md asks users to define (NVBug 7173598)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "docker" / "README.md"


def _docker_run_args(tmp_path: Path, **env: str) -> list[str]:
    """The arguments ``i4h-docker ./run.sh list`` passes to ``docker``, with a stub docker on PATH."""
    text = README.read_text()
    function = text[text.index("i4h-docker() {") :]
    function = function[: function.index("\n}\n") + 3]
    stub = tmp_path / "bin"
    stub.mkdir(exist_ok=True)
    (stub / "docker").write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    (stub / "docker").chmod(0o755)
    xauthority = tmp_path / "Xauthority"
    xauthority.touch()
    environment = {key: value for key, value in os.environ.items() if not key.startswith("I4H_")}
    environment.update(PATH=f"{stub}:{environment['PATH']}", XAUTHORITY=str(xauthority), **env)
    result = subprocess.run(
        ["bash", "-c", f"{function}\ni4h-docker ./run.sh list\n"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return result.stdout.splitlines()


def test_the_host_cache_form_raises_the_open_file_limit_for_its_copies(tmp_path) -> None:
    args = _docker_run_args(tmp_path, I4H_HOST_UV_CACHE=str(tmp_path / "uv-cache"))
    pairs = list(zip(args, args[1:], strict=False))
    assert ("-e", "UV_LINK_MODE=copy") in pairs
    assert ("--ulimit", "nofile=524288:524288") in pairs
    assert args[-3:] == ["i4h-workflows:local", "./run.sh", "list"]


def test_the_default_form_keeps_dockers_limits(tmp_path) -> None:
    args = _docker_run_args(tmp_path)
    assert "--ulimit" not in args
    assert "UV_LINK_MODE=copy" not in args
    assert args[-3:] == ["i4h-workflows:local", "./run.sh", "list"]
