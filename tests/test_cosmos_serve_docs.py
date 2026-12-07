# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""tools/cosmos/scripts/serve.sh documents the transfer request it promises."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVE = ROOT / "tools" / "cosmos" / "scripts" / "serve.sh"


def _header() -> list[str]:
    lines = SERVE.read_text(encoding="utf-8").splitlines()
    return [line for line in lines[: lines.index("set -euo pipefail")] if line.startswith("#")]


def _documented_command(start: str) -> str:
    """The commented-out shell command that begins with ``start``, joined across its continuations."""
    header = [line[1:].strip() for line in _header()]
    first = next(i for i, line in enumerate(header) if line.startswith(start))
    command = [header[first]]
    while command[-1].endswith("\\"):
        command.append(header[first + len(command)])
    return "\n".join(command)


def test_header_gives_the_transfer_request_for_an_exported_clip() -> None:
    # NVBug 7067142: serve.sh promised transfer-control video-to-video but gave no request.
    curl = _documented_command("curl ")
    assert "/v1/videos/sync" in curl
    assert "input_reference=@out/demo_0__room.mp4" in curl
    assert "num_frames=N" in curl and '"max_frames": N' in curl and '"edge": true' in curl
    # The documented command is valid shell once N is filled in.
    subprocess.run(["bash", "-n"], input=curl.replace("N", "533"), text=True, check=True)
    subprocess.run(["bash", "-n"], input=_documented_command("ffmpeg "), text=True, check=True)


def test_header_states_the_import_constraints_and_pins_its_references() -> None:
    header = " ".join(line[1:].strip() for line in _header())
    assert "control_path" in header and "control_reference" in header
    assert "num_video_frames_per_chunk" in header
    assert "resize the clip back to the camera's size" in header
    links = re.findall(r"https://github\.com/\S+", header)
    assert len(links) == 3, links
    assert all(re.search(r"/blob/[0-9a-f]{8,40}/", link) for link in links), links
    assert "one transfer request per clip" in (ROOT / "DESIGN.md").read_text(encoding="utf-8")


def test_script_still_parses() -> None:
    subprocess.run(["bash", "-n", str(SERVE)], check=True)
