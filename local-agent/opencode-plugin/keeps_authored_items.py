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
COLLECTS = {"filter", "iter", "list", "reversed", "set", "sorted", "tuple"}
PAIRS = {"enumerate", "zip"}
COMPREHENSIONS = ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
SCOPES = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef | COMPREHENSIONS


def _least(depths) -> int | None:
    return min((depth for depth in depths if depth is not None), default=None)


def _inside(depth: int | None) -> int | None:
    """The depth of an element of a value."""
    return None if depth is None else max(depth - 1, 0)


def _around(depth: int | None, layers: int = 1) -> int | None:
    return None if depth is None else depth + layers


def _plain(node: ast.AST) -> bool:
    """Whether the value is a number or a text, so whatever takes it in holds no saved item for it."""
    if isinstance(node, ast.BinOp):
        return not isinstance(node.op, ast.Mult) and (_plain(node.left) or _plain(node.right))
    return isinstance(node, ast.Constant) or (isinstance(node, ast.UnaryOp) and _plain(node.operand))


class _Scope:
    """The names of a function, a comprehension or the module, and how deep the saved items lie in each."""

    def __init__(self, node: ast.AST, outer: _Scope | None = None) -> None:
        self.nodes = self._own(node)
        self.depths: dict[str, int] = dict(outer.depths) if outer else {NAME: 0}
        # what each name is bound to; None for a loop variable, a part of a tuple or a value changed later on
        self.bound: dict[str, list[ast.AST | None]] = {k: list(v) for k, v in outer.bound.items()} if outer else {}
        # "goal["position_m"][2] += 0.05" changes the field, not which value the field holds
        self.harmless: set[int] = set()
        for item in self.nodes:
            if isinstance(item, ast.Assign | ast.AugAssign) and _plain(item.value):
                targets = item.targets if isinstance(item, ast.Assign) else [item.target]
                self.harmless |= {
                    id(each) for each in targets if not isinstance(getattr(each, "value", None), ast.Name)
                }
            elif isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute) and all(map(_plain, item.args)):
                if not isinstance(item.func.value, ast.Name):
                    self.harmless.add(id(item))
        for item in self.nodes:
            self._note(item)
        before = None
        while before != self.depths:  # a name can be bound from a name bound further down
            before = dict(self.depths)
            for item in self.nodes:
                self._read(item)

    @staticmethod
    def _own(scope: ast.AST) -> list[ast.AST]:
        """The nodes of a scope without those of the scopes inside it."""
        found, waiting = [], list(ast.iter_child_nodes(scope))
        while waiting:
            node = waiting.pop(0)
            found.append(node)
            if not isinstance(node, SCOPES):
                waiting.extend(ast.iter_child_nodes(node))
        return found

    def _note(self, node: ast.AST) -> None:
        if isinstance(node, ast.Assign | ast.AnnAssign | ast.NamedExpr):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name):
                    self.bound.setdefault(target.id, []).append(node.value)
        # "goal["p"] = ...", "goal.update(...)", "for goal in ...", "goal |= ...": no longer what it was bound to
        if id(node) in self.harmless:
            return
        if isinstance(node, ast.Attribute | ast.Subscript) and isinstance(node.ctx, ast.Store | ast.Del):
            self.bound.setdefault(_root(node) or "", []).append(None)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in MUTATORS:
            self.bound.setdefault(_root(node.func) or "", []).append(None)
        elif isinstance(
            node, ast.For | ast.AsyncFor | ast.comprehension | ast.AugAssign | ast.withitem | ast.arguments
        ):
            for name in ast.walk(getattr(node, "target", None) or getattr(node, "optional_vars", None) or ast.Pass()):
                if isinstance(name, ast.Name):
                    self.bound.setdefault(name.id, []).append(None)
        elif isinstance(node, ast.Tuple | ast.List) and isinstance(node.ctx, ast.Store):
            for name in ast.walk(node):
                if isinstance(name, ast.Name):
                    self.bound.setdefault(name.id, []).append(None)

    def _read(self, node: ast.AST) -> None:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                self._bind(target, self.depth(node.value))
        elif isinstance(node, ast.AnnAssign | ast.NamedExpr | ast.AugAssign):
            self._bind(node.target, self.depth(node.value))
        elif isinstance(node, ast.For | ast.AsyncFor | ast.comprehension):
            self._bind(node.target, _inside(self.depth(node.iter)))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in MUTATORS:
            # "copies.append(item)" puts the item into the container
            given = [self.depth(value) for value in [*node.args, *(keyword.value for keyword in node.keywords)]]
            if node.func.attr in {"extend", "update"}:  # they take over what the arguments hold
                keywords = [_around(self.depth(keyword.value)) for keyword in node.keywords]
                given = [*map(self.depth, node.args), *keywords]
            else:
                given = [_around(depth) for depth in given]
            self._bind_root(node.func.value, _least(given))

    def _bind(self, target: ast.AST, depth: int | None) -> None:
        if depth is None:
            return
        if isinstance(target, ast.Name):
            self.depths[target.id] = min(self.depths.get(target.id, depth), depth)
        elif isinstance(target, ast.Tuple | ast.List):
            for part in target.elts:
                self._bind(part, _inside(depth))
        elif isinstance(target, ast.Starred):
            self._bind(target.value, depth)
        elif isinstance(target, ast.Subscript | ast.Attribute):
            self._bind_root(target.value, depth + 1)

    def _bind_root(self, holder: ast.AST, depth: int | None) -> None:
        """A container took something in: so did each one around it."""
        while isinstance(holder, ast.Attribute | ast.Subscript):
            holder, depth = holder.value, _around(depth)
        if isinstance(holder, ast.Name) and holder.id != NAME:
            self._bind(holder, depth)

    def _maps(self, node: ast.AST, seen: frozenset[str] = frozenset()) -> bool:
        """Whether the value is surely a dictionary."""
        if isinstance(node, ast.Dict | ast.DictComp):
            return True
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                return node.func.attr == "copy" and self._maps(node.func.value, seen)
            return isinstance(node.func, ast.Name) and node.func.id == "dict"
        if isinstance(node, ast.Name) and node.id not in seen and self.bound.get(node.id):
            return all(value is not None and self._maps(value, seen | {node.id}) for value in self.bound[node.id])
        return False

    def _field(self, node: ast.Subscript) -> tuple[bool, int | None]:
        """Whether a dictionary written out in full sets this key itself, and the depth of what it sets it to."""
        if not isinstance(node.slice, ast.Constant):
            return False, None
        written: list[ast.AST | None] = [node.value]
        if isinstance(node.value, ast.Name):
            written = self.bound.get(node.value.id, [])
        found = []
        for value in written:
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "dict":
                named = [keyword.value for keyword in value.keywords if keyword.arg == node.slice.value]
                if not named:
                    return False, None
                found.append(self.depth(named[0]))
                continue
            if not isinstance(value, ast.Dict):
                return False, None
            for key, held in reversed(list(zip(value.keys, value.values, strict=True))):
                if isinstance(key, ast.Constant) and key.value == node.slice.value:
                    found.append(self.depth(held))
                    break
                if not isinstance(key, ast.Constant):  # "**other", or a key that is computed
                    return False, None
            else:
                return False, None
        return bool(found), _least(found)

    def depth(self, node: ast.AST | None) -> int | None:
        if isinstance(node, ast.Subscript):
            written, held = self._field(node)
            if written:
                return held
            if isinstance(node.slice, ast.Slice):  # a slice of a list is a new list
                given = self.depth(node.value)
                return None if given is None else max(given, 1)
            return _inside(self.depth(node.value))
        if isinstance(node, ast.Attribute | ast.Starred):
            return _inside(self.depth(node.value))
        if isinstance(node, ast.Name):
            return self.depths.get(node.id)
        if isinstance(node, ast.IfExp):
            return _least([self.depth(node.body), self.depth(node.orelse)])
        if isinstance(node, ast.BoolOp):
            return _least(self.depth(value) for value in node.values)
        if isinstance(node, ast.BinOp):  # "[a] + [b]" and "one | other" are new and hold what both held
            sides = [self.depth(node.left), self.depth(node.right)]
            return _least(None if side is None else max(side, 1) for side in sides)
        if isinstance(node, ast.NamedExpr):
            return self.depth(node.value)
        if isinstance(node, ast.Tuple | ast.List | ast.Set):
            return _around(_least(self.depth(item) for item in node.elts))
        if isinstance(node, ast.Dict):
            pairs = zip(node.keys, node.values, strict=True)
            return _around(
                _least(_inside(self.depth(held)) if key is None else self.depth(held) for key, held in pairs)
            )
        if isinstance(node, COMPREHENSIONS):
            inner = _Scope(node, self)
            return _around(inner.depth(node.value if isinstance(node, ast.DictComp) else node.elt))
        if isinstance(node, ast.Call):
            return self._call(node)
        return None

    def _call(self, node: ast.Call) -> int | None:
        if isinstance(node.func, ast.Attribute):
            given = self.depth(node.func.value)
            if node.func.attr in {"get", "pop", "popitem", "setdefault"}:
                fallback = _least(self.depth(value) for value in node.args[1:])
                return _least([_inside(given), fallback])
            if node.func.attr == "items":
                return _around(_inside(given), 2)
            return None if given is None or node.func.attr not in {"copy", "values"} else max(given, 1)
        if not isinstance(node.func, ast.Name):
            return None
        given = _least(self.depth(value) for value in node.args)
        if node.func.id == "dict":
            named = [_around(self.depth(keyword.value)) for keyword in node.keywords if keyword.arg]
            named += [self.depth(keyword.value) for keyword in node.keywords if not keyword.arg]
            if node.args and given is not None:
                pairs = node.args[0]
                if isinstance(pairs, ast.GeneratorExp | ast.ListComp) and isinstance(pairs.elt, ast.Tuple):
                    key, *value = pairs.elt.elts  # as {key: value for ...}: a key is no part of what the dict holds
                    if len(value) == 1:
                        given = self.depth(ast.DictComp(key=key, value=value[0], generators=pairs.generators))
                elif given and not self._maps(pairs):  # (key, value) pairs lie one layer deeper than the values
                    given = _inside(given)
                named.append(None if given is None else max(given, 1))
            return _least(None if depth is None else max(depth, 1) for depth in named)
        if given is None:
            return None
        if node.func.id in PAIRS:
            return _inside(given) + 2
        if node.func.id in {"next", "max", "min"}:
            return _inside(given)
        return max(given, 1) if node.func.id in COLLECTS else None

    def changes(self) -> int:
        """How often a saved item is changed in place through a loop variable or another name for it."""
        count = 0
        for node in self.nodes:
            if isinstance(node, ast.Attribute | ast.Subscript) and isinstance(node.ctx, ast.Store | ast.Del):
                count += _root(node) != NAME and self.depth(node.value) == 0
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in MUTATORS:
                count += _root(node.func) != NAME and self.depth(node.func.value) == 0
            elif isinstance(node, ast.AugAssign):  # "position += [1]" and "item |= {...}" change the value itself
                count += isinstance(node.target, ast.Name) and self.depths.get(node.target.id) == 0
            elif isinstance(node, SCOPES):
                count += _Scope(node, self).changes()
        return count


def _changes(tree: ast.Module) -> int:
    """How often the name, or a part of its value, is assigned, deleted or changed in place anywhere."""
    count = _Scope(tree).changes()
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
