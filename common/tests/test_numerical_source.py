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


def workflows_installation(monkeypatch, tmp_path):
    import subprocess

    root = tmp_path / "workflows"
    for module, directory in (("i4h_common", "common"), ("i4h_arena", "arena")):
        file = root / directory / module / "__init__.py"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("# fixture\n")

    (root / "arena/uv.lock").write_text("version = 1\n")

    def git(*args):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "fixture")
    monkeypatch.setattr(source, "__file__", str(root / "common/i4h_common/numerical_source.py"))
    monkeypatch.setattr(
        source.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(
            origin=str(root / ("common" if name == "i4h_common" else "arena") / name / "__init__.py")
        ),
    )
    return root, git


def test_workflows_fingerprint_ignores_docs_and_tracks_runtime_changes(monkeypatch, tmp_path):
    root, git = workflows_installation(monkeypatch, tmp_path)
    initial = source.workflows_source_sha256(root)
    (root / "README.md").write_text("new documentation\n")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "docs")
    assert source.workflows_source_sha256(root) == initial
    (root / "arena/i4h_arena/__init__.py").write_text("# changed runtime\n")
    with pytest.raises(ValueError, match="uncommitted Workflows"):
        source.workflows_source_sha256(root)
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "runtime")
    assert source.workflows_source_sha256(root) != initial


def test_exported_workflows_match_checkout_and_track_runtime_changes(monkeypatch, tmp_path):
    root, _ = workflows_installation(monkeypatch, tmp_path)
    initial = source.workflows_source_sha256(root)
    (root / ".git").rename(tmp_path / "git-metadata")
    cache = root / "arena/i4h_arena/__pycache__"
    cache.mkdir()
    (cache / "__init__.cpython-312.pyc").write_bytes(b"generated")
    (root / "README.md").write_text("new documentation\n")
    assert source.workflows_source_sha256(root) == initial

    (root / "arena/uv.lock").write_text("version = 2\n")
    assert source.workflows_source_sha256(root) != initial


def test_invalid_git_metadata_is_not_treated_as_an_export(monkeypatch, tmp_path):
    import subprocess

    root, _ = workflows_installation(monkeypatch, tmp_path)
    (root / ".git").rename(tmp_path / "git-metadata")
    (root / ".git").write_text("gitdir: missing\n")
    with pytest.raises(subprocess.CalledProcessError):
        source.workflows_source_sha256(root)


def test_workflows_fingerprint_rejects_source_overrides(monkeypatch, tmp_path):
    root, _ = workflows_installation(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="conflicting imported Workflows checkout"):
        source.workflows_source_sha256(tmp_path / "other")
    monkeypatch.setattr(source.importlib.util, "find_spec", lambda name: SimpleNamespace(origin=str(tmp_path / name)))
    with pytest.raises(ValueError, match="conflicting imported Workflows source"):
        source.workflows_source_sha256(root)
