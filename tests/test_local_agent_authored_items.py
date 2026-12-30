# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The guard of a scaffold's saved items: reading is free, a change needs a copy.deepcopy (NVBug 7184853)."""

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


@pytest.mark.parametrize("reach", REACHES)
def test_no_edit_that_changes_a_saved_item_is_allowed(reach: str) -> None:
    for use in USES:
        code = f"x = {reach.replace('ITEMS', 'AUTHORED_ITEMS')}\n{use}\n"
        names: dict = {}
        exec(SCENE, names)
        before = copy.deepcopy(names["AUTHORED_ITEMS"])
        exec(code, names)
        assert names["AUTHORED_ITEMS"] == before or not guard.keeps_items(SCENE, SCENE + code), code


@pytest.mark.parametrize(
    "code",
    [
        "boxes = {}\nfor item in ITEMS:\n    boxes[item['name']] = item['p']\n",
        "names = [i['name'] for i in ITEMS]\nnames.sort()\n",
        "xyz = list(ITEMS[0]['p'])\nxyz[2] += 0.05\n",
        "x, y, z = ITEMS[0]['p']\nz += 0.05\n",
        "x, y, z = ITEMS[0]['p']\nz *= 1000.0\n",
        "goal = dict(ITEMS[0])\ngoal['p'] = [0, 0, 1]\n",
        "goal = {}\ngoal.update(ITEMS[0])\nitems = []\nitems.extend(ITEMS)\n",
        "CLEARANCE = 0.05\nxyz = list(ITEMS[0]['p'])\nxyz[2] += CLEARANCE\n",
        "import copy\ngoals = [copy.deepcopy(i) for i in ITEMS]\ngoals[0]['p'][2] += 0.05\n",
        "import copy\ngoal = copy.deepcopy(ITEMS[0])\ngoal['p'][2] += 0.05\ngoal['d']['k'].append(1)\n",
        "class Task:\n    def __init__(self):\n        self.items = ITEMS\n        self.sizes = {}\n"
        "    def reset(self):\n        for item in self.items:\n            self.sizes[item['name']] = item['p']\n",
        "def table(items):\n    return next(i for i in items if i['name'] == 't')\nx = table(ITEMS)['p'][0]\n",
        "def other(item):\n    item['x'] = 1\nfor item in ITEMS:\n    print(item)\n",
    ],
)
def test_ordinary_task_code_may_use_the_saved_items(code: str) -> None:
    assert guard.keeps_items(SCENE, SCENE + code.replace("ITEMS", "AUTHORED_ITEMS")), code


@pytest.mark.parametrize(
    "code",
    [
        "by = {}\nby.update((i['name'], i) for i in ITEMS)\nby['t']['p'] = 1\n",
        "items = []\nitems[:] = [i for i in ITEMS]\nitems[0]['name'] = 'goal'\n",
        "goal = {'p': ITEMS[0]['p']}\ngoal = {**goal, 'q': 1}\ngoal['p'][0] = 1\n",
        "class Task:\n    def reset(self):\n        self.items[0]['p'] = 1\n"
        "    def __init__(self):\n        self.items = list(ITEMS)\n",
        "def f():\n    for item in ITEMS:\n        item['p'][0] = 1\n",
        "pos = ITEMS[0]['p']\npos += [1]\n",
        "pos = ITEMS[0]['p']\npos *= 2\n",
        "class T:\n    def f(self):\n        self.cfg.target = ITEMS[0]\n        self.cfg.target['name'] = 'goal'\n",
        "cfg = {}\ncfg.setdefault('t', []).append(ITEMS[0])\ncfg['t'][0]['name'] = 'goal'\n",
        "[i.update(name='x') for i in ITEMS]\n",
    ],
)
def test_a_change_through_another_name_is_refused(code: str) -> None:
    assert not guard.keeps_items(SCENE, SCENE + code.replace("ITEMS", "AUTHORED_ITEMS")), code
