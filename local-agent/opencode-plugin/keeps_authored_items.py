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


# Whatever is made from the saved items may hold them, so it may be read and not changed in place. Two things are free:
# a ``copy.deepcopy``, and putting something into, or taking it out of, a container the code made itself.
COMPREHENSIONS = ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
SCOPES = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef | COMPREHENSIONS
MAKES = {"dict", "list", "set", "sorted"}


def _is_new(node: ast.AST | None) -> bool:
    """Whether the expression makes a container of its own, whatever it holds."""
    if isinstance(node, ast.Call):
        name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
        return name in (MAKES if isinstance(node.func, ast.Name) else {"copy"}) or name == "deepcopy"
    return isinstance(node, ast.Dict | ast.List | ast.Set | ast.ListComp | ast.SetComp | ast.DictComp)


def _key(node: ast.AST) -> str | None:
    """A variable, or a field such as ``self.items``, which every method of the class shares."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    return node.id if isinstance(node, ast.Name) else None


def _mentions(node: ast.AST | None, names: set[str]) -> bool:
    if node is None or (isinstance(node, ast.Call) and "deepcopy" in ast.dump(node.func)):
        return False
    return _key(node) in names or any(_mentions(child, names) for child in ast.iter_child_nodes(node))


def _targets(node: ast.AST) -> list[ast.AST]:
    return [part for each in node.elts for part in _targets(each)] if isinstance(node, ast.Tuple | ast.List) else [node]


def _own_nodes(scope: ast.AST) -> list[ast.AST]:
    """The nodes of a function, comprehension or module, without those of the scopes inside it."""
    found, waiting = [], list(ast.iter_child_nodes(scope))
    while waiting:
        node = waiting.pop(0)
        found.append(node)
        if not isinstance(node, SCOPES):
            waiting.extend(ast.iter_child_nodes(node))
    return found


def _takes(node: ast.AST) -> list[tuple[ast.AST, ast.AST | None]]:
    """What a node puts where: a binding, a loop, or a container that takes something in."""
    if isinstance(node, ast.Assign):
        return [(target, node.value) for each in node.targets for target in _targets(each)]
    if isinstance(node, ast.AnnAssign | ast.NamedExpr | ast.AugAssign):
        return [(node.target, node.value)]
    if isinstance(node, ast.For | ast.AsyncFor | ast.comprehension):
        return [(target, node.iter) for target in _targets(node.target)]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in MUTATORS:
        return [(node.func.value, value) for value in [*node.args, *(word.value for word in node.keywords)]]
    return []


def _alias_changes(scope: ast.AST, outer: set[str], fields: dict[str, bool]) -> int:
    """How often something made from the saved items is changed in place. ``fields`` collects the ``self.x`` that hold
    them, or, with True, that only ever were new containers."""
    nodes, held, own = _own_nodes(scope), set(outer), {}
    held -= {node.arg for node in nodes if isinstance(node, ast.arg)}  # a parameter is another variable
    for node in nodes:
        whole = isinstance(node, ast.Assign) and not any(
            isinstance(each, ast.Tuple | ast.List) for each in node.targets
        )
        for target, value in _takes(node):
            key = _key(target.value if isinstance(target, ast.Starred) else target)
            if key and not isinstance(node, ast.Call | ast.AugAssign):
                new = (whole or isinstance(node, ast.AnnAssign | ast.NamedExpr)) and _is_new(value)
                known = fields if "." in key else own
                known[key] = known.get(key, True) and new
    size = -1
    while size != len(held):  # a name can be bound from a name bound further down
        size = len(held)
        for node in nodes:
            for target, value in _takes(node):
                if _mentions(value, held | {key[1:] for key in fields if key[0] == "*"}):
                    while isinstance(target, ast.Subscript | ast.Starred):
                        target = target.value
                    key = _key(target)
                    if key and "." in key:
                        fields["*" + key] = True
                    elif key:
                        held.add(key)
    held |= {key[1:] for key in fields if key[0] == "*"}
    count = 0
    for node in nodes:
        # The saved items are dictionaries, lists and plain values: setting an attribute changes none of them.
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store | ast.Del):
            changed = node.value
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in MUTATORS:
            changed = node.func.value
        elif isinstance(node, ast.AugAssign) and not isinstance(node.value, ast.Constant):
            changed = node.target  # "position += [1]" changes the list itself; "z += 0.05" makes a new number
        else:
            count += _alias_changes(node, held, fields) if isinstance(node, SCOPES) else 0
            continue
        new = own.get(_key(changed), fields.get(_key(changed), False))
        count += not new and _root(changed) != NAME and _mentions(changed, held)
    return count


def _changes(tree: ast.Module) -> int:
    """How often the name, or a part of its value, is assigned, deleted or changed in place anywhere."""
    fields: dict[str, bool] = {}
    for _ in range(3):  # a method may read a field that a later one sets
        count = _alias_changes(tree, {NAME}, fields)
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
