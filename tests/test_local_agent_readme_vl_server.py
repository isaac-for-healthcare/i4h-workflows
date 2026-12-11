# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""local-agent/README.md's vision-server ``docker run`` works for any account (NVBug 7226791)."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "local-agent" / "README.md"


def _vl_server_argv() -> list[str]:
    blocks = re.findall(r"```bash\n(.*?)```", README.read_text(), flags=re.S)
    block = next(b for b in blocks if "--name i4h_vl" in b)
    command = block.replace("\\\n", " ")
    line = next(part for part in command.splitlines() if "docker run" in part)
    return shlex.split(line[line.index("docker run") :])


def _env(argv: list[str]) -> dict[str, str]:
    values = [argv[i + 1] for i, arg in enumerate(argv) if arg == "-e" and i + 1 < len(argv)]
    return dict(v.partition("=")[::2] for v in values)


def test_vl_server_runs_as_the_caller() -> None:
    assert "--user" in _vl_server_argv()


def test_vl_server_names_the_user_the_image_does_not_know() -> None:
    env = _env(_vl_server_argv())
    # --user with an unlisted uid: getpass.getuser() reads LOGNAME / USER, else pwd.getpwuid raises KeyError.
    assert env.get("USER"), "no -e USER: vLLM exits with KeyError getpwuid() for an unknown uid"
    assert env.get("LOGNAME"), "no -e LOGNAME: vLLM exits with KeyError getpwuid() for an unknown uid"
    assert env.get("HOME") == "/tmp"


def test_vl_server_user_value_never_empty() -> None:
    env = _env(_vl_server_argv())
    # An empty USER (cron, env -i) must fall back, as local-agent/run.sh does.
    for name in ("USER", "LOGNAME"):
        assert env[name] == "${USER:-i4h}"


def test_vl_server_matches_run_sh() -> None:
    run_sh = (ROOT / "local-agent" / "run.sh").read_text()
    env = _env(_vl_server_argv())
    for name in ("USER", "LOGNAME"):
        # Read run.sh's value, then compare: a change on either side must fail here.
        values = set(re.findall(rf'-e "{name}=([^"]+)"', run_sh))
        assert len(values) == 1, f"run.sh sets {name} to {sorted(values)}; expected one value"
        assert env[name] == values.pop()
