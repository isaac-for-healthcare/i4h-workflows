#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage the locked GR00T N1.5 wheel on the CPU runner and verify it on both runners."""

import argparse
import hashlib
import subprocess
import tomllib
from pathlib import Path

LOCK = Path(__file__).resolve().parents[1] / "tasks/gr00t_n15/uv.lock"


def locked_wheel() -> tuple[str, str]:
    with LOCK.open("rb") as stream:
        packages = tomllib.load(stream)["package"]
    (wheel,) = (
        wheel
        for package in packages
        if package["name"] == "flash-attn"
        for wheel in package.get("wheels", [])
        if wheel["url"].endswith("_x86_64.whl")
    )
    return wheel["url"], wheel["hash"]


def stage(directory: Path, *, download: bool) -> Path:
    url, expected = locked_wheel()
    wheel = directory / Path(url).name
    if download:
        directory.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["curl", "-fsSL", "--retry", "2", "--connect-timeout", "15", "--max-time", "150", "-o", wheel, url],
            check=True,
        )
    with wheel.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if f"sha256:{actual}" != expected:
        raise ValueError(f"{wheel} does not match {LOCK}")
    return wheel


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    print(stage(args.directory, download=args.download))
