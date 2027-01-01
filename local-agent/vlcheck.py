#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Send bridge capture image(s) to the local vision-language model for a scene-validation verdict.

Used by the i4h-* skills to do real *visual* validation: the coding agent (a non-vision
model) captures the bridge viewport, then calls this to have the VL model judge the scene.

Usage:
  python3 local-agent/vlcheck.py --image <viewport.jpg> [--image <pov.jpg> ...] --prompt "<rubric>"

Endpoint/model come from env (defaults match the local-agent VL config):
  I4H_AGENT_VL_BASE_URL (default https://inference-api.nvidia.com)
  I4H_AGENT_VL_MODEL (default nvidia/nvidia/nemotron-nano-12b-v2-vl)
  I4H_AGENT_VL_API_KEY (optional bearer token; required for the hosted default)
  I4H_AGENT_VL_API_KEY_FILE (path to a file holding the key; used when I4H_AGENT_VL_API_KEY is unset;
    set by run.sh agent)

Prints the model's verdict to stdout; exits non-zero on transport error.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def default_vl_url() -> str:
    base = os.environ.get("I4H_AGENT_VL_BASE_URL", "https://inference-api.nvidia.com").rstrip("/")
    return base + "/v1"


def _api_key() -> tuple[str | None, str]:
    """The bearer token and where it came from, for error hints. Never prints the value."""
    key = os.environ.get("I4H_AGENT_VL_API_KEY")
    if key:
        return key, "I4H_AGENT_VL_API_KEY"
    path = os.environ.get("I4H_AGENT_VL_API_KEY_FILE")
    if path:
        try:
            key = Path(path).read_text().strip()
        except OSError as exc:
            raise SystemExit(f"VLCHECK ERROR: cannot read I4H_AGENT_VL_API_KEY_FILE ({path}): {exc.strerror}") from None
        if key:
            return key, "I4H_AGENT_VL_API_KEY_FILE"
    return None, ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", action="append", required=True, help="capture image path (repeatable)")
    ap.add_argument("--prompt", required=True, help="validation rubric / question for the VL model")
    ap.add_argument("--url", default=default_vl_url())
    ap.add_argument("--model", default=os.environ.get("I4H_AGENT_VL_MODEL", "nvidia/nvidia/nemotron-nano-12b-v2-vl"))
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="reply limit, reasoning included; doubled when the model reaches it before finishing its answer",
    )
    ap.add_argument("--timeout", type=int, default=120, help="per-attempt request timeout (s)")
    ap.add_argument(
        "--retries",
        type=int,
        default=int(os.environ.get("I4H_AGENT_VL_RETRIES", "3")),
        help="max attempts (the hosted VL endpoint occasionally wedges a single request)",
    )
    a = ap.parse_args()
    # Read the key before any request, so an unreadable key file fails without one (NVBug 7074720).
    api_key, key_source = _api_key()

    content = [{"type": "text", "text": a.prompt}]
    for img in a.image:
        b64 = base64.b64encode(Path(img).read_bytes()).decode()
        # The capture's own media type: the bridge writes PNG captures (NVBug 7184853).
        mime = "image/png" if Path(img).suffix.lower() == ".png" else "image/jpeg"
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64," + b64}})

    payload = {
        "model": a.model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": a.max_tokens,
        "temperature": 0,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    url = a.url.rstrip("/") + "/chat/completions"

    # The hosted VL endpoint occasionally wedges a single request (no response, or a
    # transient 429/5xx). That stall is rare, so retrying almost always succeeds and
    # turns a "VL-DEFERRED" (visual check skipped) into a real verdict. We do NOT retry
    # deterministic client errors (400/401/403/404) — those won't fix themselves.
    attempts = max(1, a.retries)
    last_err = None
    made = 0
    hint = ""
    for attempt in range(attempts):
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
        made = attempt + 1
        try:
            resp = json.load(urllib.request.urlopen(req, timeout=a.timeout))
            choice = resp["choices"][0]
            verdict = (choice["message"].get("content") or "").strip()
            # A reasoning model can spend the whole limit before its answer; what it wrote by then is no verdict.
            if verdict and choice.get("finish_reason") != "length":
                print(verdict)
                return 0
            limit = payload["max_tokens"]
            if choice.get("finish_reason") == "length":
                last_err = f"the reply was cut off at --max-tokens {limit}"
                payload["max_tokens"] = 2 * limit
            else:
                last_err = "the model returned an empty reply"
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (400, 401, 403, 404):  # deterministic — don't retry
                hint = "; not retried"
                if exc.code in (401, 403):
                    # local-agent/config.env defaults the vision key to I4H_AGENT_API_KEY, and run.sh agent
                    # hands it over as a file; run on its own, this script never reads I4H_AGENT_API_KEY.
                    if key_source == "I4H_AGENT_VL_API_KEY":
                        hint += "; check I4H_AGENT_VL_API_KEY"
                    elif key_source:
                        hint += (
                            "; check the key in I4H_AGENT_VL_API_KEY_FILE (run.sh agent writes it from "
                            "I4H_AGENT_VL_API_KEY, else I4H_AGENT_API_KEY)"
                        )
                    else:
                        hint += (
                            "; I4H_AGENT_VL_API_KEY is not set (outside the local agent, export it; "
                            "vlcheck.py does not read I4H_AGENT_API_KEY); I4H_AGENT_VL_API_KEY_FILE is unset or empty"
                        )
                break
        except Exception as exc:  # noqa: BLE001 — timeout / transport: retryable
            last_err = exc
        if attempt + 1 < attempts:
            print(f"VLCHECK retry {attempt + 1}/{attempts - 1} after: {last_err}", file=sys.stderr)
            time.sleep(2)
    print(f"VLCHECK ERROR ({a.url}) after {made} attempt(s): {last_err}{hint}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
