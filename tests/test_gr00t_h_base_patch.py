# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Isaac-GR00T N1.7 patch that lets nvidia/GR00T-H-N1.7 load as a fine-tune base (NVBug 7203814).

Its behaviour is tested in tasks/gr00t_n17/tests/test_gr00t_h_base.py, in the venv that
imports the patched checkout. These tests check how setup.sh installs it.
"""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "third_party/gr00t_n17_gr00t_h_base.patch"
SETUP = ROOT / "third_party/setup.sh"
CHECKOUT = ROOT / "third_party/Isaac-GR00T-1.7"
PINNED = re.search(r'^GR00T_17_REV="([0-9a-f]{40})"$', SETUP.read_text(), re.MULTILINE)[1]


def _patched_files() -> list[str]:
    return re.findall(r"(?m)^\+\+\+ b/(\S+)$", PATCH.read_text())


def _added() -> str:
    return "".join(
        line[1:]
        for line in PATCH.read_text().splitlines(keepends=True)
        if line.startswith("+") and not line.startswith("+++")
    )


def test_setup_applies_the_patch_to_the_n17_checkout_after_checking_it_out():
    setup = SETUP.read_text()
    block = re.search(
        r'if \[\[ -d "\$\{THIRD_PARTY_DIR\}/\$\{GR00T_17_DIR\}/\.git" \]\]; then\n(.*?)\nfi\n', setup, re.DOTALL
    )
    assert block, "no Isaac-GR00T N1.7 patch block"
    assert '"${THIRD_PARTY_DIR}/${GR00T_17_DIR}"' in block[1]
    assert '"${THIRD_PARTY_DIR}/gr00t_n17_gr00t_h_base.patch"' in block[1]
    assert "apply_patch_once" in block[1]
    assert setup.index('for spec in "${checkouts[@]}"') < block.start()


def test_patch_touches_only_the_model_config_image_transforms_and_processor():
    # Not GR00T-H's Open-H data pipeline, and not setup.py: upstream also passes the run's
    # action_horizon into from_pretrained, which here would load GR00T-H at 40 steps while
    # its processor, whose from_pretrained ignores max_action_horizon, stays at 50.
    assert sorted(_patched_files()) == [
        "gr00t/configs/model/gr00t_n1d7.py",
        "gr00t/model/gr00t_n1d7/gr00t_n1d7.py",
        "gr00t/model/gr00t_n1d7/image_augmentations.py",
        "gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py",
    ]
    added = _added()
    assert "action_horizon" not in added
    assert 'self.register_buffer("dropout_prob_by_embodiment", dropout_buf)' in added
    assert "state_dropout_prob_per_embodiment: dict[str, float] | None = None" in added
    # GR00T-H's processor (use_albumentations false) resizes keeping the aspect ratio.
    assert "ResizeWithPadding(target_size=image_target_size)" in added


def test_patch_applies_to_the_pinned_checkout():
    if not (CHECKOUT / ".git").is_dir():
        pytest.skip("third_party/Isaac-GR00T-1.7 is not checked out; run ./setup.sh")
    head = subprocess.run(["git", "-C", str(CHECKOUT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    if head.stdout.strip() != PINNED:
        pytest.skip(f"Isaac-GR00T-1.7 is at {head.stdout.strip()}, not the pinned {PINNED}")

    def check(*options: str) -> bool:
        return (
            subprocess.run(
                ["git", "-C", str(CHECKOUT), "apply", "--check", *options, str(PATCH)], capture_output=True
            ).returncode
            == 0
        )

    # Either not yet applied, or applied, which is what apply_patch_once tests for.
    assert check() or check("-R")
