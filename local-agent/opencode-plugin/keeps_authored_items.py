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


PASSES_ITEMS = {"enumerate", "filter", "iter", "list", "next", "reversed", "sorted", "tuple", "zip"}
SCOPES = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef


def _refers(node: ast.AST | None, names: set[str]) -> bool:
    """Whether the value can be a saved item, or a part of one, under another name."""
    if isinstance(node, ast.Attribute | ast.Subscript | ast.Starred):
        return _refers(node.value, names)
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.IfExp):
        return _refers(node.body, names) or _refers(node.orelse, names)
    if isinstance(node, ast.Tuple | ast.List):
        return any(_refers(item, names) for item in node.elts)
    if isinstance(node, ast.BoolOp):
        return any(_refers(value, names) for value in node.values)
    if isinstance(node, ast.NamedExpr):
        return _refers(node.value, names)
    if isinstance(node, ast.GeneratorExp | ast.ListComp):
        inner = set(names)
        for loop in node.generators:
            if _refers(loop.iter, inner):
                inner |= _names(loop.target)
        return _refers(node.elt, inner)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            return node.func.id in PASSES_ITEMS and any(_refers(value, names) for value in node.args)
        return (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in {"get", "items", "values"}
            and _refers(node.func.value, names)
        )
    return False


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


def _alias_changes(scope: ast.AST, outer: set[str]) -> int:
    """How often an item is changed in place through a loop variable or another name for it."""
    nodes, names = _own_nodes(scope), set(outer)
    size = -1
    while size != len(names):  # a name can be bound from a name bound further down
        size = len(names)
        for node in nodes:
            if isinstance(node, ast.Assign) and _refers(node.value, names):
                for target in node.targets:
                    names |= _names(target) if isinstance(target, ast.Name | ast.Tuple | ast.List) else set()
            elif isinstance(node, ast.AnnAssign | ast.NamedExpr) and _refers(node.value, names):
                names |= _names(node.target) if isinstance(node.target, ast.Name) else set()
            elif isinstance(node, ast.For | ast.AsyncFor | ast.comprehension) and _refers(node.iter, names):
                names |= _names(node.target)
    count = 0
    for node in nodes:
        if isinstance(node, ast.Attribute | ast.Subscript) and isinstance(node.ctx, ast.Store | ast.Del):
            count += _root(node) != NAME and _refers(node.value, names)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in MUTATORS:
            count += _root(node.func) != NAME and _refers(node.func.value, names)
        elif isinstance(node, SCOPES):
            count += _alias_changes(node, names)
    return count


def _changes(tree: ast.Module) -> int:
    """How often the name, or a part of its value, is assigned, deleted or changed in place anywhere."""
    count = _alias_changes(tree, {NAME})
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
