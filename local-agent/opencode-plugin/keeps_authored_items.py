#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether an edit of a scaffold's scene class leaves its saved items alone (NVBug 7184853).

Reads ``{"before": source, "after": source}`` on standard input; exit 0 when the one top-level ``AUTHORED_ITEMS``
assignment is unchanged, nothing else assigns, deletes or mutates it, and the scene still builds from it. The tree is
compared, not the text: ``AUTHORED_ITEMS = () + ({...},)`` starts like the scaffold's empty tuple.
"""

from __future__ import annotations

import ast
import json
import sys

NAME = "AUTHORED_ITEMS"
MUTATORS = {
    "append",
    "clear",
    "extend",
    "insert",
    "pop",
    "popitem",
    "remove",
    "reverse",
    "setdefault",
    "sort",
    "update",
}
MUTATORS |= {"__setitem__", "__delitem__"}


def _root(node: ast.AST) -> str | None:
    while isinstance(node, ast.Attribute | ast.Subscript | ast.Starred):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _assignments(tree: ast.Module) -> list[str]:
    found = []
    for node in tree.body:
        targets = (
            node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        )
        if any(isinstance(target, ast.Name) and target.id == NAME for target in targets):
            found.append(ast.dump(node))
    return found


# A saved item (or a part of one) under any name must not be changed in place; a copy may be. So a value is known by how
# many new containers lie around the saved part: 0 is saved itself, 1 a copy such as ``list(item["position_m"])`` whose
# elements are saved, 2 a list of copies. ``None`` has nothing to do with the saved items.
COLLECTS = {"dict", "enumerate", "filter", "iter", "list", "reversed", "set", "sorted", "tuple", "zip"}
COMPREHENSIONS = ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
SCOPES = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef | COMPREHENSIONS


def _least(depths) -> int | None:
    return min((depth for depth in depths if depth is not None), default=None)


def _inside(depth: int | None) -> int | None:
    """The depth of an element of a value."""
    return None if depth is None else max(depth - 1, 0)


def _depth(node: ast.AST | None, names: dict[str, int]) -> int | None:
    if isinstance(node, ast.Attribute | ast.Subscript | ast.Starred):
        return _inside(_depth(node.value, names))
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.IfExp):
        return _least([_depth(node.body, names), _depth(node.orelse, names)])
    if isinstance(node, ast.BoolOp):
        return _least(_depth(value, names) for value in node.values)
    if isinstance(node, ast.NamedExpr):
        return _depth(node.value, names)
    if isinstance(node, ast.Tuple | ast.List):
        held = _least(_depth(item, names) for item in node.elts)
        return None if held is None else held + 1
    if isinstance(node, ast.GeneratorExp | ast.ListComp):
        inner = dict(names)
        for loop in node.generators:
            _bind(loop.target, _inside(_depth(loop.iter, inner)), inner)
        held = _depth(node.elt, inner)
        return None if held is None else held + 1
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            given = _least(_depth(value, names) for value in node.args)
            if given is None or node.func.id not in COLLECTS | {"next"}:
                return None
            return _inside(given) if node.func.id == "next" else max(given, 1)
        if isinstance(node.func, ast.Attribute):
            given = _depth(node.func.value, names)
            if given is None or node.func.attr not in {"get", "copy", "items", "values"}:
                return None
            return _inside(given) if node.func.attr == "get" else max(given, 1)
    return None


def _bind(target: ast.AST, depth: int | None, names: dict[str, int]) -> None:
    if depth is None:
        return
    if isinstance(target, ast.Name):
        names[target.id] = min(names.get(target.id, depth), depth)
    elif isinstance(target, ast.Tuple | ast.List):
        # the tuples of enumerate, zip and items() are not counted as a layer, so their parts are as deep as they are
        for name in _names(target):
            names[name] = min(names.get(name, depth), depth)


def _names(target: ast.AST) -> set[str]:
    return {node.id for node in ast.walk(target) if isinstance(node, ast.Name)}


def _own_nodes(scope: ast.AST) -> list[ast.AST]:
    """The nodes of a function or module, without those of the functions and classes inside it."""
    found, waiting = [], list(ast.iter_child_nodes(scope))
    while waiting:
        node = waiting.pop(0)
        found.append(node)
        if not isinstance(node, SCOPES):
            waiting.extend(ast.iter_child_nodes(node))
    return found


def _alias_changes(scope: ast.AST, outer: dict[str, int]) -> int:
    """How often an item is changed in place through a loop variable or another name for it."""
    nodes, names = _own_nodes(scope), dict(outer)
    before = None
    while before != names:  # a name can be bound from a name bound further down
        before = dict(names)
        for node in nodes:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    depth = _depth(node.value, names)
                    _bind(target, depth if isinstance(target, ast.Name) else _inside(depth), names)
            elif isinstance(node, ast.AnnAssign | ast.NamedExpr):
                _bind(node.target, _depth(node.value, names), names)
            elif isinstance(node, ast.For | ast.AsyncFor | ast.comprehension):
                _bind(node.target, _inside(_depth(node.iter, names)), names)
    count = 0
    for node in nodes:
        if isinstance(node, ast.Attribute | ast.Subscript) and isinstance(node.ctx, ast.Store | ast.Del):
            count += _root(node) != NAME and _depth(node.value, names) == 0
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in MUTATORS:
            count += _root(node.func) != NAME and _depth(node.func.value, names) == 0
        elif isinstance(node, SCOPES):
            count += _alias_changes(node, names)
    return count


def _changes(tree: ast.Module) -> int:
    """How often the name, or a part of its value, is assigned, deleted or changed in place anywhere."""
    count = _alias_changes(tree, {NAME: 0})
    for node in ast.walk(tree):
        if isinstance(node, ast.Name | ast.Attribute | ast.Subscript) and isinstance(node.ctx, ast.Store | ast.Del):
            count += _root(node) == NAME
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            count += node.func.attr in MUTATORS and _root(node.func) == NAME
        elif isinstance(node, ast.Constant) and node.value == NAME:
            count += 1  # setattr(module, "AUTHORED_ITEMS", ...), globals()["AUTHORED_ITEMS"]
    return count


def _builds(tree: ast.Module) -> list[str]:
    """The first argument of each build_authored_content call."""
    return [
        ast.dump(node.args[0]) if node.args else ""
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (getattr(node.func, "id", None) or getattr(node.func, "attr", None)) == "build_authored_content"
    ]


def keeps_items(before: str, after: str) -> bool:
    try:
        old, new = ast.parse(before), ast.parse(after)
    except SyntaxError:
        return False
    assigned = _assignments(old)
    return (
        len(assigned) == 1
        and _assignments(new) == assigned
        and _changes(new) <= _changes(old)
        and _builds(new) == _builds(old)
    )


if __name__ == "__main__":
    request = json.load(sys.stdin)
    raise SystemExit(0 if keeps_items(request["before"], request["after"]) else 1)
