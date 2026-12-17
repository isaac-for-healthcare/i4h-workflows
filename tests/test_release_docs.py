# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Release documentation (README badges and Requirements, CHANGELOG, TROUBLESHOOTING, Local Agent) against the code."""

from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
CHANGELOG = ROOT / "CHANGELOG.md"
#: Released versions with a CHANGELOG entry, newest first. The final-release PR renames
#: [Unreleased] to [X.Y.Z] and puts X.Y.Z first here; release candidates keep [Unreleased]
#: (CONTRIBUTING.md, Releasing; NVBug 7035531).
RELEASED = ("0.10.0", "0.9.0", "0.8.0", "0.7.1")


def _section(path: Path, heading: str) -> str:
    """The text under ``heading`` (a full Markdown heading line) up to the next heading of any level."""
    text = path.read_text()
    assert f"\n{heading}\n" in text, f"{path.name}: no {heading!r}"
    return re.split(r"\n#{1,6} ", text.split(f"\n{heading}\n", 1)[1], maxsplit=1)[0]


def _changelog_headings() -> list[str]:
    return [line[3:] for line in CHANGELOG.read_text().splitlines() if line.startswith("## ")]


def _github_slug(heading: str) -> str:
    slug = re.sub(r"[^a-z0-9 -]", "", heading.strip().lower())
    return slug.replace(" ", "-")


def _synced_projects() -> list[str]:
    setup = (ROOT / "setup.sh").read_text()
    projects: list[str] = []
    for match in re.finditer(r"^(LIGHT|TASKS|TOOLS)=\((.*)\)$", setup, flags=re.MULTILINE):
        projects.extend(match.group(2).split())
    all_projects = re.search(r"^all_projects=\((.*)\)$", setup, flags=re.MULTILINE)
    assert all_projects, "setup.sh has no all_projects= line"
    projects.extend(word for word in all_projects.group(1).split() if not word.startswith('"$'))
    assert projects, "no projects parsed from setup.sh"
    assert "arena" in projects
    return projects


def _requires_python(pyproject: Path) -> str:
    with pyproject.open("rb") as handle:
        return tomllib.load(handle)["project"]["requires-python"]


def _supported_minors(project: str) -> set[str]:
    """Python 3.x versions a synced project installs on: its own range and that of each in-repo path source."""
    pyproject = ROOT / project / "pyproject.toml"
    specs = [_requires_python(pyproject)]
    with pyproject.open("rb") as handle:
        sources = tomllib.load(handle).get("tool", {}).get("uv", {}).get("sources", {})
    for source in sources.values():
        if not isinstance(source, dict) or "path" not in source:
            continue
        target = (pyproject.parent / source["path"]).resolve()
        # Third-party checkouts are not part of the repository (and absent in CPU CI).
        if not target.is_relative_to(ROOT) or target.is_relative_to(ROOT / "third_party"):
            continue
        specs.append(_requires_python(target / "pyproject.toml"))
    spec = SpecifierSet(",".join(specs))
    return {f"3.{minor}" for minor in range(9, 16) if spec.contains(f"3.{minor}")}


def test_python_badge_matches_synced_requires_python() -> None:
    # NVBug 7035531: item 2a, the badge said 3.11+ while arena needs 3.12 and the policy stacks 3.11.
    union: set[str] = set()
    for project in _synced_projects():
        minors = _supported_minors(project)
        assert minors, project
        union |= minors
    assert union == {"3.11", "3.12"}, union

    badge = README.read_text().splitlines()[3]
    match = re.search(r"img\.shields\.io/badge/(Python-[^-]+)-blue", badge)
    assert match, badge
    assert match.group(1) == "Python-" + "%20%7C%20".join(sorted(union, key=Version))
    assert "3.13" not in badge and "3.11%2B" not in badge

    requirements = _section(README, "## Requirements")
    for version in union:
        assert version in requirements, version


def test_isaac_sim_badge_matches_arena_pin() -> None:
    # NVBug 7035531: item 2b (fixed on main by #292); guards the badge and docs link against drift from the pin.
    arena = (ROOT / "arena" / "pyproject.toml").read_text()
    pin = re.search(r'"isaacsim\[[^\]]*\]==(\d+\.\d+\.\d+)\.\d+"', arena)
    assert pin, "arena/pyproject.toml has no isaacsim==X.Y.Z.W pin"
    version = pin.group(1)
    badge = README.read_text().splitlines()[2]
    assert f"Isaac%20Sim-{version}" in badge, badge
    assert f"/{version}/" in badge, badge


def test_changelog_versions_descend_and_cover_releases() -> None:
    # NVBug 7035531: item 2c, CHANGELOG.md stopped at 0.7.0 although 0.7.1, 0.8.0 and 0.9.0 were released.
    headings = _changelog_headings()
    assert headings and headings[0].startswith("[Unreleased]"), headings[:1]
    versions = [Version(m.group(1)) for h in headings if (m := re.match(r"\[(\d+\.\d+\.\d+)\]", h))]
    assert versions == sorted(versions, reverse=True) and len(set(versions)) == len(versions), versions
    assert {Version(v) for v in RELEASED} <= set(versions)
    # A release PR that renames [Unreleased] without listing the version here, or the reverse,
    # fails. A release with no such PR passes: test_a_final_release_tag_has_its_changelog_entry
    # catches that, once the tag exists.
    assert versions[0] == Version(RELEASED[0]), (versions[0], RELEASED[0])


def _final_release_tags_at_head() -> list[str]:
    try:
        tags = subprocess.run(
            ["git", "tag", "--points-at", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=30, check=True
        ).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return []
    return [m.group(1) for tag in tags if (m := re.fullmatch(r"v(\d+\.\d+\.\d+)", tag))]


def test_a_final_release_tag_has_its_changelog_entry() -> None:
    # NVBug 7035531: the v0.8.0 and v0.9.0 tags kept [Unreleased]. Nothing knows a release is being
    # cut before its tag, so this checks a checkout of the final tag (QA's WF-SETUP-015); release
    # candidates (vX.Y.Z-rcN) keep [Unreleased] and are not checked.
    versions = _final_release_tags_at_head()
    if not versions:
        pytest.skip("HEAD carries no final vX.Y.Z tag")
    headings = _changelog_headings()
    for version in versions:
        assert any(h.startswith(f"[{version}]") for h in headings), f"CHANGELOG.md has no ## [{version}] at v{version}"
        assert version == RELEASED[0], (version, RELEASED[0])


def test_the_newest_release_entry_names_its_pins_and_release_notes() -> None:
    # NVBug 7035531: the release PR closes the entry the way [0.9.0] does.
    entry = next(h for h in _changelog_headings() if h.startswith(f"[{RELEASED[0]}]"))
    section = CHANGELOG.read_text().split(f"\n## {entry}\n", 1)[1].split("\n## ", 1)[0]
    assert re.search(r"Pins: physics `[0-9a-f]{7,}`", section), "no Pins: line"
    assert f"/releases/tag/v{RELEASED[0]})" in section


def test_contributing_says_how_to_release_the_changelog() -> None:
    # NVBug 7035531: no release step said to rename [Unreleased], and two releases missed it.
    releasing = " ".join(_section(ROOT / "CONTRIBUTING.md", "## Releasing").split())
    for needed in ("`## [Unreleased]", "`## [X.Y.Z]", "`Pins:`", "`RELEASED`", "`tests/test_release_docs.py`"):
        assert needed in releasing, needed


def test_removed_products_link_to_a_real_changelog_entry() -> None:
    # NVBug 7035531: item 10, nothing in the checkout said what replaced SO-ARM Starter, Telesurgery or ./i4h.
    intro = _section(README, "## Supported Workflows")
    links = re.findall(r"\]\(CHANGELOG\.md#([^)]+)\)", intro)
    assert len(links) == 1, links
    entry = next(h for h in _changelog_headings() if h.startswith("[0.8.0]"))
    assert links[0] == _github_slug(entry), (links[0], _github_slug(entry))

    text = CHANGELOG.read_text()
    section = text.split(f"\n## {entry}\n", 1)[1].split("\n## ", 1)[0]
    for product in ("SO-ARM Starter", "Telesurgery", "Robotic Surgery", "Robotic Ultrasound", "`i4h`"):
        assert product in section, product


def test_troubleshooting_driver_floor_matches_readme() -> None:
    # NVBug 7035531: item 11, TROUBLESHOOTING's CUDA Toolkit note gave no driver floor beside README's.
    floor = re.search(r"Linux driver `([0-9.]+)`", _section(README, "## Requirements"))
    assert floor, "README Requirements names no Linux driver"
    toolkit = next(
        item.split("\n\n", 1)[0]
        for item in (ROOT / "TROUBLESHOOTING.md").read_text().split("\n- ")
        if item.startswith("**Install a CUDA Toolkit.**")
    )
    assert floor.group(1) in toolkit
    assert "README.md#requirements" in toolkit


def test_local_agent_requirements_name_real_profiles_and_hosts() -> None:
    # NVBug 7035531: item 7, the Local Agent requirements had no word on DGX Station or GPU selection.
    requirements = _section(ROOT / "local-agent" / "README.md", "## Requirements")
    for text in ("DGX Spark", "DGX Station", "I4H_AGENT_GPU", "nvidia-hosted"):
        assert text in requirements, text

    config = (ROOT / "local-agent" / "config.env").read_text()
    profiles = {
        name
        for labels in re.findall(r"^    ([a-z0-9.|-]+)\)$", config, flags=re.MULTILINE)
        for name in labels.split("|")
    }
    named = set(re.findall(r"`(nemotron-[^`]+)`", requirements))
    assert named, "no profile named in the Local Agent requirements"
    assert named <= profiles, named - profiles


ENDOLUMINAL = ROOT / "docs" / "workflows" / "endoluminal-robotics.md"


def test_endoluminal_replay_states_a_tip_path_tolerance() -> None:
    """QA judges a replay against a stated bound, not against bit-exactness (NVBug 7048574)."""
    section = _section(ENDOLUMINAL, "### Recording and replay")
    assert "diagnostics/tip_world_m" in section
    assert "not bit-exact" in section
    # run.sh's check prints the deviation (arena/tests/test_replay_tip_check.py matches the quoted line).
    assert "[replay] demo_0: tip deviates at most" in section and "replay_tip_world_m.npz" in section
    assert "endoluminal_navigation_arm" in section, "the bound names the scenes it was measured on"
    assert re.search(r"within \*\*[0-9.]+ mm\*\*", section), "no tip-path tolerance in mm"


def test_endoluminal_fluoroscopy_devices_state_frame_time_and_agreement() -> None:
    """The doc quotes the printed line, a measured ratio and an attenuation bound tied to the path (NVBug 7048557).

    arena/tests/test_slang_fluoroscopy.py checks the quoted line against what the renderer prints.
    """
    section = _section(ENDOLUMINAL, "### Fluoroscopy device")
    assert "[fluoroscopy] frame time on cuda at close:" in section
    assert "Along the same catheter path, expect" in section
    assert "These bounds do not apply when the tip paths differ" in section
    assert "RTX PRO 6000" in section
    assert re.search(r"mean absolute difference of at most \*\*[0-9.e-]+\*\*", section), "no attenuation bound"
