# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tie numerical recording provenance to the implementation Python actually imports."""

import importlib.metadata
import importlib.util
import json
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlparse

PACKAGES = {
    "i4h_physics": "physics",
    "i4h_endoluminal": "endoluminal",
    "i4h_host": "host",
    "i4h_isaaclab": "isaaclab",
}


def _git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True, stderr=subprocess.PIPE).strip()


def imported_numerical_revision():
    """Reject mixed editable installs and PYTHONPATH overrides before recording.

    Resolve import origins independently of distribution discovery: a stale
    dist-info entry must never label code from another checkout with its revision.
    """
    roots = set()
    for module, component in PACKAGES.items():
        spec = importlib.util.find_spec(module)
        if spec is None or spec.origin is None:
            raise ValueError(f"cannot locate imported {module}; run ./setup.sh")
        origin = Path(spec.origin).resolve()
        try:
            root = Path(_git(origin.parent, "rev-parse", "--show-toplevel")).resolve()
        except subprocess.CalledProcessError as error:
            raise ValueError(f"cannot identify numerical source for {origin}; run ./setup.sh") from error
        package = root / "numerical_sim" / component
        if origin != package / "src" / module / "__init__.py":
            raise ValueError(f"unexpected numerical source override: {origin}; run ./setup.sh")
        roots.add(root)
        changed = _git(root, "status", "--porcelain", "--untracked-files=all", "--", str(package / "src"))
        if changed:
            raise ValueError(f"uncommitted numerical source for {module}: {changed}; commit it before recording")
        # Inspect every visible distribution, including duplicate editable installs.
        for dist in importlib.metadata.distributions(name=module.replace("_", "-")):
            direct = dist.read_text("direct_url.json")
            if direct is None:
                continue
            data = json.loads(direct)
            parsed = urlparse(data["url"])
            if parsed.scheme == "file":
                installed = Path(unquote(parsed.path)).resolve()
                if installed != package.resolve():
                    raise ValueError(
                        f"conflicting numerical installation: {module} imports {origin}, "
                        f"but installation metadata names {installed}; run ./setup.sh"
                    )
            elif data.get("vcs_info", {}).get("commit_id") != _git(root, "rev-parse", "HEAD"):
                raise ValueError(f"conflicting numerical revision for {module}; run ./setup.sh")
    if len(roots) != 1:
        raise ValueError(f"conflicting numerical source checkouts: {sorted(map(str, roots))}; run ./setup.sh")
    return _git(roots.pop(), "rev-parse", "HEAD")
