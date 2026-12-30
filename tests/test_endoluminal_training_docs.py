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
    # NVBug 7203814: the numbers are the base model's. They come before the GR00T-H paragraph and
    # name the base, so they cannot be read as a GR00T-H measurement.
    flat = " ".join(section.split())
    measured = flat.index("QA measured the base configuration (`nvidia/GR00T-N1.7-3B`)")
    assert measured < flat.index("**Experimental: GR00T-H as the base model.**")
    # The GR00T-H fine-tune was then timed against the base on one host; the guide gives both, after the base numbers.
    assert "no step time or memory has been measured for a GR00T-H fine-tune" not in flat
    gr00t_h_timing = flat.index("A same-host comparison found no GR00T-H penalty")
    assert measured < flat.index("**Experimental: GR00T-H as the base model.**") < gr00t_h_timing
    assert re.search(r"peaked at about \d+ GB of GPU memory, against about \d+ GB for the base", flat[gr00t_h_timing:])


def test_finetune_and_rollout_name_the_gated_backbone_access() -> None:
    # NVBug 7342263: only the hospital guide named it, so the documented fine-tune ended in a 401.
    finetune = " ".join(_section(FINETUNE).split())
    before_training = finetune[: finetune.index("Remove `--dry-run` to train.")]
    for needed in ("huggingface.co/nvidia/Cosmos-Reason2-2B", "gated", "request access", "hf auth login", "`HF_TOKEN`"):
        assert needed in before_training, f"{needed} is not named before the training step"
    assert "dry run does not load the backbone or check this access" in before_training
    # The policy server loads the same backbone, also for a local checkpoint.
    assert f"[Hugging Face access](#{_github_slug(FINETUNE)})" in _section("### Policy rollout")


def test_rollout_says_catheter_post_training_uses_the_n17_base_and_no_checkpoint_is_published() -> None:
    # NVBug 7203814: nothing said that GR00T N1.7 stands in for GR00T-H or that no checkpoint ships.
    section = " ".join(_section("### Policy rollout").split())
    assert "`nvidia/GR00T-N1.7-3B`), not from GR00T-H" in section
    assert "No catheter-navigation SFT checkpoint is published" in section
    # GR00T-H weights are published; an earlier version of this note said they were not.
    assert "[`nvidia/GR00T-H-N1.7`](https://huggingface.co/nvidia/GR00T-H-N1.7)" in section
    assert "No GR00T-H weights" not in section


def test_finetune_offers_gr00t_h_as_an_experimental_base_without_changing_the_default() -> None:
    section = " ".join(_section(FINETUNE).split())
    assert "**Experimental: GR00T-H as the base model.** Add `--base-model nvidia/GR00T-H-N1.7`" in section
    assert "the Task default stays `nvidia/GR00T-N1.7-3B`" in section
    assert "third_party/gr00t_n17_gr00t_h_base.patch" in section
    manifest = ROOT / "tasks/gr00t_n17/i4h_tasks/gr00t_n17/manifest/catheter_navigation.yaml"
    assert "  base_model: nvidia/GR00T-N1.7-3B\n" in manifest.read_text(encoding="utf-8")
    assert (ROOT / "third_party/gr00t_n17_gr00t_h_base.patch").is_file()


def test_links_to_the_finetune_section_resolve() -> None:
    slug = _github_slug(FINETUNE)
    links = re.findall(r"\]\(#([^)]+)\)", GUIDE.read_text(encoding="utf-8"))
    assert slug in links
    headings = {_github_slug(line) for line in GUIDE.read_text(encoding="utf-8").splitlines() if line.startswith("#")}
    assert slug in headings
