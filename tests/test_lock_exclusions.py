# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep packages with unpatched vulnerabilities out of every committed lock."""

import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Component projects sit one or two levels below the root (arena/, tasks/<stack>/, tools/<tool>/).
LOCKS = sorted(
    path
    for pattern in ("*/uv.lock", "*/*/uv.lock")
    for path in ROOT.glob(pattern)
    if path.relative_to(ROOT).parts[0] != "third_party"
)
# orjson: unpatched critical CVEs (NVBug 7232792). tensordict, which requests it, falls back to json.
EXCLUDED = ("orjson",)


def test_the_component_locks_are_found():
    assert {"arena/uv.lock", "rl/uv.lock"} <= {str(path.relative_to(ROOT)) for path in LOCKS}


@pytest.mark.parametrize("lock", LOCKS, ids=lambda path: str(path.relative_to(ROOT)))
def test_no_lock_resolves_an_excluded_package(lock):
    resolved = {package["name"] for package in tomllib.loads(lock.read_text()).get("package", [])}
    found = sorted(resolved.intersection(EXCLUDED))
    assert not found, (
        f"{lock.relative_to(ROOT)} resolves {found}; add them to [tool.uv] exclude-dependencies "
        "in its pyproject.toml and relock"
    )
