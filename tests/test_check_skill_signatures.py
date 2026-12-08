# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""scripts/check_skill_signatures.py against synthetic skill.oms.sig bundles (NVBug 7079852)."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load() -> ModuleType:
    path = ROOT / "scripts" / "check_skill_signatures.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module by name
    spec.loader.exec_module(module)
    return module


checker = _load()

FILES = {
    "SKILL.md": "# Skill\n",
    "BENCHMARK.md": "PASS\n",
    "skill-card.md": "card\n",
    "evals/evals.json": '{"evals": []}\n',
}


def _sign(skill: Path, names: list[str], ignore_paths: tuple[str, ...] = (".git", ".gitignore")) -> None:
    """Write a skill.oms.sig shaped like the NVSkills service's, without a real signature."""
    statement = {
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [{"name": skill.name, "digest": {"sha256": "0" * 64}}],
        "predicateType": "https://model_signing/signature/v1.0",
        "predicate": {
            "serialization": {"hash_type": "sha256", "ignore_paths": list(ignore_paths), "method": "files"},
            "resources": [
                {"name": name, "algorithm": "sha256", "digest": hashlib.sha256((skill / name).read_bytes()).hexdigest()}
                for name in names
            ],
        },
    }
    bundle = {
        "mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
        "verificationMaterial": {},
        "dsseEnvelope": {
            "payload": base64.b64encode(json.dumps(statement).encode()).decode(),
            "payloadType": "application/vnd.in-toto+json",
            "signatures": [{"sig": "AAAA"}],
        },
    }
    (skill / "skill.oms.sig").write_text(json.dumps(bundle), encoding="utf-8")


@pytest.fixture
def skills(tmp_path: Path) -> Path:
    skill = tmp_path / "skills" / "demo-skill"
    for name, text in FILES.items():
        (skill / name).parent.mkdir(parents=True, exist_ok=True)
        (skill / name).write_text(text, encoding="utf-8")
    _sign(skill, sorted(FILES))
    return tmp_path / "skills"


def _run(skills: Path, *args: str) -> int:
    return checker.main(["--skills-dir", str(skills), *args])


def test_a_skill_as_signed_passes(skills: Path, capsys) -> None:
    assert _run(skills, "--all") == 0
    assert "demo-skill: OK" in capsys.readouterr().out


def test_an_edited_file_is_drift_and_fails_only_with_all(skills: Path, capsys) -> None:
    (skills / "demo-skill" / "SKILL.md").write_text("# Skill, edited\n", encoding="utf-8")
    assert _run(skills) == 0
    assert _run(skills, "--all") == 1
    out = capsys.readouterr().out
    assert "digest differs: SKILL.md" in out
    assert "re-sign: demo-skill" in out


def test_an_added_file_is_reported_as_not_signed(skills: Path) -> None:
    (skills / "demo-skill" / "references").mkdir()
    (skills / "demo-skill" / "references" / "new.md").write_text("new\n", encoding="utf-8")
    report = checker.check_skill(skills / "demo-skill")
    assert report.unsigned == ["references/new.md"] and not report.changed
    assert _run(skills, "--all") == 1


def test_in_a_checkout_an_untracked_file_is_unsigned_and_an_ignored_one_is_not(skills: Path) -> None:
    # model_signing verify hashes every file on disk, so a new file not yet added to git fails it too.
    import subprocess

    skill = skills / "demo-skill"
    subprocess.run(["git", "init", "-q", str(skills)], check=True)
    (skills / ".gitignore").write_text("*.pyc\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(skills), "add", "."], check=True)
    (skill / "references").mkdir()
    (skill / "references" / "new.md").write_text("new\n", encoding="utf-8")
    (skill / "cache.pyc").write_bytes(b"")
    assert checker.check_skill(skill).unsigned == ["references/new.md"]


def test_ignore_paths_and_the_signature_itself_are_not_unsigned(skills: Path) -> None:
    (skills / "demo-skill" / ".gitignore").write_text("*.pyc\n", encoding="utf-8")
    assert checker.check_skill(skills / "demo-skill").ok


def test_a_removed_signed_file_is_reported(skills: Path) -> None:
    (skills / "demo-skill" / "skill-card.md").unlink()
    assert checker.check_skill(skills / "demo-skill").removed == ["skill-card.md"]


def test_a_skill_without_signature_or_benchmark_is_reported(skills: Path, capsys) -> None:
    unsigned = skills / "new-skill"
    unsigned.mkdir()
    (unsigned / "SKILL.md").write_text("# New\n", encoding="utf-8")
    assert checker.check_skill(unsigned).missing == ["skill.oms.sig", "BENCHMARK.md"]
    assert _run(skills, "--all") == 1
    assert _run(skills, "--all", "demo-skill") == 0
    assert "new-skill: DRIFT" in capsys.readouterr().out


def test_an_unknown_skill_name_is_a_usage_error(skills: Path) -> None:
    with pytest.raises(SystemExit) as raised:
        _run(skills, "no-such-skill")
    assert raised.value.code == 2


def test_every_repository_signature_decodes() -> None:
    # The checker reads the bundles the NVSkills service wrote, not only the synthetic ones above.
    signatures = sorted((ROOT / "skills").glob("*/skill.oms.sig"))
    assert signatures
    for signature in signatures:
        digests, _ = checker.signed_resources(signature)
        assert "SKILL.md" in digests, signature
