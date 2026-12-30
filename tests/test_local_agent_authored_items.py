# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The guard of a scaffold's saved items against what Python really does with them (NVBug 7184853)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "local-agent" / "opencode-plugin" / "keeps_authored_items.py"
spec = importlib.util.spec_from_file_location("keeps_authored_items", SCRIPT)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)

SCENE = """AUTHORED_ITEMS: tuple = (
    {"name": "t", "p": [1, 2, 3], "d": {"k": [1]}},
    {"name": "u", "p": [4, 5, 6], "d": {"k": [2]}},
)
"""
# Ways to get at an item, or at a copy of one.
REACHES = [
    "ITEMS[0]",
    "next(iter(ITEMS))",
    "next(i for i in ITEMS if i['name'] == 't')",
    "list(ITEMS)[0]",
    "[*ITEMS][0]",
    "sorted(ITEMS, key=lambda i: i['name'])[0]",
    "{i['name']: i for i in ITEMS}['t']",
    "dict((i['name'], i) for i in ITEMS)['t']",
    "dict(enumerate(ITEMS))[0]",
    "list(zip(ITEMS, ITEMS))[0][1]",
    "(ITEMS[0] if ITEMS else None)",
    "[(i['name'], i) for i in ITEMS][0][1]",
    "{'a': ITEMS[0]}['a']",
    "[[i] for i in ITEMS][0][0]",
    "list(enumerate(ITEMS))[1][1]",
    "{n: i for n, i in enumerate(ITEMS)}.get(0)",
    "{**{i['name']: i for i in ITEMS}, 'goal': {'p': [0]}}['t']",
    "({i['name']: i for i in ITEMS} | {'z': ITEMS[1]})['t']",
    "dict({i['name']: i.copy() for i in ITEMS})['t']",
    "{**ITEMS[0], 'p': list(ITEMS[0]['p'])}",
    "dict(ITEMS[0], p=list(ITEMS[0]['p']))",
    "ITEMS[0].copy()",
    "dict(ITEMS[0])",
    "{**ITEMS[0]}",
    "[i.copy() for i in ITEMS][0]",
    "{i['name']: i.copy() for i in ITEMS}['t']",
    "dict((i['name'], i.copy()) for i in ITEMS)['t']",
]
USES = [
    "x['name'] = 'z'",
    "x.update(name='z')",
    "x['p'][0] = 9",
    "x['p'].append(9)",
    "x['d']['k'] = 1",
    "del x['name']",
    "x['p'] = [0, 0, 0]",
    "q = x['p']; q[1] = 9",
    "q = list(x['p']); q[0] = 9",
    "q = dict(x['d']); q['k'] = 9",
    "q = [v + 1 for v in x['p']]; q[0] = 3",
    "a, b, c = x['p']",
    "name = x['name']",
    "for key, value in x.items():\n    if key == 'p': value[0] = 9",
]

# Harmless, and refused all the same: which field a loop changes is not known from the code.
CAUTIOUS = {
    (reach, USES[-1]) for reach in ("{**ITEMS[0], 'p': list(ITEMS[0]['p'])}", "dict(ITEMS[0], p=list(ITEMS[0]['p']))")
}


@pytest.mark.parametrize("reach", REACHES)
def test_the_guard_refuses_exactly_the_edits_that_change_a_saved_item(reach: str) -> None:
    for use in USES:
        code = f"x = {reach.replace('ITEMS', 'AUTHORED_ITEMS')}\n{use}\n"
        names: dict = {}
        exec(SCENE, names)
        before = copy.deepcopy(names["AUTHORED_ITEMS"])
        exec(code, names)
        harmless = names["AUTHORED_ITEMS"] == before and (reach, use) not in CAUTIOUS
        assert guard.keeps_items(SCENE, SCENE + code) is harmless, code
