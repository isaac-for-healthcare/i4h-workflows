# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint downloads that wait out the Hugging Face Hub's rate limit.

Anonymous Hub requests share one quota per IP address, so a busy network (a CI farm behind
one gateway) is sometimes refused with HTTP 429 before the checkpoint's file list arrives.
``huggingface_hub`` retries server errors but not that one, and with nothing cached it
gives up at once. Setting ``HF_TOKEN`` raises the quota.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger("i4h_tasks.gr00t_n15.serve")

#: Seconds to wait before each retry of a rate-limited download. The Hub counts requests in
#: five-minute windows, so together the waits outlast one.
RATE_LIMIT_WAITS_S = (30.0, 60.0, 120.0, 120.0)


def rate_limited(error: BaseException | None) -> bool:
    """Whether the Hub answered HTTP 429 to the request behind ``error`` or an error it chains."""
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if getattr(getattr(error, "response", None), "status_code", None) == 429:
            return True
        error = error.__cause__ or error.__context__
    return False


def snapshot_download(
    repo_id: str,
    *,
    revision: str | None,
    cache_dir: str,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """``huggingface_hub.snapshot_download``, retried after each of ``RATE_LIMIT_WAITS_S`` while rate-limited."""
    from huggingface_hub import snapshot_download as download

    waits = iter(RATE_LIMIT_WAITS_S)
    while True:
        try:
            return Path(download(repo_id=repo_id, revision=revision, cache_dir=cache_dir))
        except Exception as error:
            wait = next(waits, None)
            if wait is None or not rate_limited(error):
                raise
            logger.warning("the Hugging Face Hub rate-limited %s (HTTP 429); retrying in %.0f s", repo_id, wait)
            sleep(wait)
