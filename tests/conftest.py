# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures shared by the repository-level tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True, scope="session")
def _private_pid_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Keep the launches under test out of the checkout's .run/, where real runs track their backends."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("I4H_PID_DIR", str(tmp_path_factory.mktemp("pids.d")))
        yield


@pytest.fixture(autouse=True)
def _outside_the_local_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run each test as outside the Local Agent; a test of its guards sets I4H_LOCAL_AGENT itself.

    The scene-edit skill validates with the test suite from inside the Local Agent, whose shell exports
    I4H_LOCAL_AGENT=1 (local-agent/run.sh); the helpers' and bridge's agent guards then refused the tests' own
    fixtures (WF-AI-078: 22 failures unrelated to the change being validated).
    """
    # WF-AI-023 at 770cc215: the agent's shell also names the message it answers and a receipt for its own bake.
    for name in ("I4H_LOCAL_AGENT", "I4H_USER_MESSAGE", "I4H_BAKE_SNAPSHOT_RECEIPT"):
        monkeypatch.delenv(name, raising=False)
