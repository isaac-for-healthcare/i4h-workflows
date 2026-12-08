# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The endoluminal guide's GR00T N1.7 training statements QA checks runs against."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "workflows" / "endoluminal-robotics.md"
FINETUNE = "### 2. Fine-tune and evaluate GR00T N1.7"


def _section(heading: str) -> str:
    text = GUIDE.read_text(encoding="utf-8")
    assert f"\n{heading}\n" in text, f"no {heading!r}"
    return re.split(r"\n#{1,6} ", text.split(f"\n{heading}\n", 1)[1], maxsplit=1)[0]


def _github_slug(heading: str) -> str:
    return re.sub(r"[^a-z0-9 -]", "", heading.lstrip("#").strip().lower()).replace(" ", "-")


def test_finetune_states_the_measured_step_time_and_memory_on_a_named_gpu() -> None:
    # NVBug 7048504: nothing gave the step time after the patch-embed fix of NVBug 6932348.
    section = _section(FINETUNE)
    assert "RTX PRO 6000 Blackwell" in section
    assert re.search(r"0\.3\d+ s per step", section), "no measured seconds per step"
    assert re.search(r"\d+ GB of GPU memory", section), "no peak GPU memory"
    assert "not a guarantee" in section
    # The QA run trained one dataset (NVBug 7035861), so the multi-dataset claim stays hedged.
    assert "measured with one dataset" in " ".join(section.split())


def test_rollout_says_catheter_post_training_uses_the_n17_base_and_no_checkpoint_is_published() -> None:
    # NVBug 7203814: nothing said that GR00T N1.7 stands in for GR00T-H or that no checkpoint ships.
    section = " ".join(_section("### Policy rollout").split())
    assert "`nvidia/GR00T-N1.7-3B`), not from GR00T-H" in section
    assert "No catheter-navigation SFT checkpoint is published" in section
    # GR00T-H itself is published; the guide said it was not.
    assert "`nvidia/GR00T-H-N1.7`" in section
    assert "No GR00T-H weights" not in section


def test_links_to_the_finetune_section_resolve() -> None:
    slug = _github_slug(FINETUNE)
    links = re.findall(r"\]\(#([^)]+)\)", GUIDE.read_text(encoding="utf-8"))
    assert slug in links
    headings = {_github_slug(line) for line in GUIDE.read_text(encoding="utf-8").splitlines() if line.startswith("#")}
    assert slug in headings
