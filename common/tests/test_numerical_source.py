# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recording revision must describe imported code, including editable overrides."""

import json
from types import SimpleNamespace

import pytest

from i4h_common import numerical_source as source


def installation(monkeypatch, tmp_path, *, metadata_root=None, split=False):
    root = tmp_path / "physics"

    def origin(module):
        own = tmp_path / "other" if split and module == "i4h_host" else root
        component = source.PACKAGES[module]
        return SimpleNamespace(origin=str(own / "numerical_sim" / component / "src" / module / "__init__.py"))

    monkeypatch.setattr(source.importlib.util, "find_spec", origin)

    def git(path, *args):
        if args[0] == "status":
            return ""
        if args[-1] == "HEAD":
            return "actual-commit"
        return str(tmp_path / "other" if "other" in path.parts else root)

    monkeypatch.setattr(source, "_git", git)

    def distributions(name):
        component = source.PACKAGES[name.replace("-", "_")]
        return [
            SimpleNamespace(
                read_text=lambda _: json.dumps(
                    {"url": (metadata_root or root).as_uri() + "/numerical_sim/" + component}
                )
            )
        ]

    monkeypatch.setattr(source.importlib.metadata, "distributions", distributions)


def test_revision_matches_imported_checkout(monkeypatch, tmp_path):
    installation(monkeypatch, tmp_path)
    assert source.imported_numerical_revision() == "actual-commit"


def test_conflicting_editable_metadata_is_rejected(monkeypatch, tmp_path):
    installation(monkeypatch, tmp_path, metadata_root=tmp_path / "stale")
    with pytest.raises(ValueError, match="conflicting numerical installation"):
        source.imported_numerical_revision()


def test_mixed_import_sources_are_rejected(monkeypatch, tmp_path):
    installation(monkeypatch, tmp_path, split=True)
    with pytest.raises(ValueError, match="conflicting numerical installation|source checkouts"):
        source.imported_numerical_revision()


def test_dirty_implementation_cannot_claim_clean_commit(monkeypatch, tmp_path):
    installation(monkeypatch, tmp_path)
    clean = source._git
    monkeypatch.setattr(source, "_git", lambda path, *args: "changed.py" if args[0] == "status" else clean(path, *args))
    with pytest.raises(ValueError, match="uncommitted numerical source"):
        source.imported_numerical_revision()
