# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every shipped GR00T client layout applies exactly its scene's action width (NVBug 7048344).

The clients refuse a served chunk whose width differs from ``dof - action_offset``. A
layout or scene change that broke that equality would refuse the shipped checkpoint, so
the widths the layout's action groups take (their matching state slices) are pinned
against each scene manifest's ``dof`` here.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from i4h_arena.policies import gr00t_n15, gr00t_n17

SCENES = Path(__file__).resolve().parents[1] / "i4h_arena" / "scenes" / "manifest"

CASES = [
    (gr00t_n15.LAYOUTS, "g1_trocar", "g1_trocar"),
    (gr00t_n15.LAYOUTS, "so101_scissors", "soarm_scissors"),
    (gr00t_n17.LAYOUTS, "so101_scissors", "soarm_scissors"),
    (gr00t_n17.LAYOUTS, "catheter", "endoluminal_navigation"),
    (gr00t_n17.LAYOUTS, "catheter", "endoluminal_navigation_arm"),
]


def _width(part: slice) -> int:
    return part.stop - part.start


@pytest.mark.parametrize(
    "layouts,layout,scene", CASES, ids=[f"{'n15' if c[0] is gr00t_n15.LAYOUTS else 'n17'}-{c[1]}-{c[2]}" for c in CASES]
)
def test_the_layouts_action_groups_fill_the_scenes_action_width(layouts, layout, scene) -> None:
    spec = layouts[layout]
    dof = yaml.safe_load((SCENES / f"{scene}.yaml").read_text())["dof"]
    state = {key.removeprefix("state."): part for key, part in spec["state"].items()}

    applied = sum(_width(state[key.removeprefix("action.")]) for key in spec["action"])

    assert applied == dof - spec.get("action_offset", 0)
