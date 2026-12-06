# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Trocar checkpoint download waits out the Hub's rate limit instead of failing the run.

On 2026-12-02 a Blossom GPU smoke failed before its first episode: the Hub answered the
checkpoint's file listing with HTTP 429, and with nothing cached ``snapshot_download``
raised ``LocalEntryNotFoundError`` from that ``HfHubHTTPError``. These tests stand in for
``huggingface_hub``, which the light suite does not install.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from i4h_tasks.gr00t_n15 import _hub  # noqa: E402

REPO = "nvidia/GR00T-N1.5-RL-Rheo-AssembleTrocar"
REVISION = "b54e14286ed3f8392d614741748739e09c7fefe4"


class _HTTPError(Exception):
    """Like ``HfHubHTTPError``: carries the Hub's response."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"{status_code} Client Error")
        self.response = types.SimpleNamespace(status_code=status_code)


class _LocalEntryNotFound(Exception):
    """Like ``LocalEntryNotFoundError``: an HTTP error class with no response of its own."""

    response = None


def _rate_limited_listing() -> Exception:
    """What snapshot_download raised on CI: the cache miss, from the Hub's 429."""
    try:
        raise _HTTPError(429)
    except _HTTPError as refused:
        try:
            raise _LocalEntryNotFound("cannot find the requested files in the local cache") from refused
        except _LocalEntryNotFound as missing:
            return missing


def _hub_answers(monkeypatch, *outcomes) -> list[dict]:
    """Install a huggingface_hub whose snapshot_download raises or returns each outcome in turn."""
    calls: list[dict] = []
    pending = list(outcomes)

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        outcome = pending.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    return calls


def test_a_rate_limited_download_waits_and_tries_again(monkeypatch, tmp_path: Path) -> None:
    calls = _hub_answers(monkeypatch, _rate_limited_listing(), _rate_limited_listing(), str(tmp_path))
    waits: list[float] = []

    path = _hub.snapshot_download(REPO, revision=REVISION, cache_dir=str(tmp_path), sleep=waits.append)

    assert path == tmp_path
    assert waits == list(_hub.RATE_LIMIT_WAITS_S[:2])
    assert calls == [{"repo_id": REPO, "revision": REVISION, "cache_dir": str(tmp_path)}] * 3


def test_the_waits_outlast_one_five_minute_rate_limit_window() -> None:
    assert sum(_hub.RATE_LIMIT_WAITS_S) > 300


def test_a_download_still_rate_limited_after_every_wait_raises_the_hubs_error(monkeypatch, tmp_path: Path) -> None:
    refusals = [_rate_limited_listing() for _ in range(len(_hub.RATE_LIMIT_WAITS_S) + 1)]
    _hub_answers(monkeypatch, *refusals)
    waits: list[float] = []

    with pytest.raises(_LocalEntryNotFound) as raised:
        _hub.snapshot_download(REPO, revision=REVISION, cache_dir=str(tmp_path), sleep=waits.append)

    assert raised.value is refusals[-1]
    assert waits == list(_hub.RATE_LIMIT_WAITS_S)


@pytest.mark.parametrize(
    "error",
    [_HTTPError(401), _HTTPError(404), _HTTPError(500), FileNotFoundError("no such snapshot"), ConnectionError()],
    ids=["unauthorized", "not-found", "server-error", "cache-miss", "offline"],
)
def test_other_download_errors_fail_at_once(monkeypatch, tmp_path: Path, error: Exception) -> None:
    calls = _hub_answers(monkeypatch, error)
    waits: list[float] = []

    with pytest.raises(type(error)):
        _hub.snapshot_download(REPO, revision=REVISION, cache_dir=str(tmp_path), sleep=waits.append)

    assert waits == [] and len(calls) == 1
