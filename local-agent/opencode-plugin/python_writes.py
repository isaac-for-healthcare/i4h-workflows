# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parse inline Python filesystem writes without executing the submitted code.

This recognizes ordinary pathlib/open operations. Dynamic destinations fail closed;
it is an omission guard, not a sandbox for arbitrary Python programs.
"""

from __future__ import annotations

import ast
import json
import posixpath
import sys

UNKNOWN = ("unknown", None)
# A control-flow assignment may have hidden a callable or namespace that can
# write files. Unlike an ordinary unmodeled value, invoking this must fail closed.
UNRESOLVED_BINDING = ("unresolved_binding", None)


class Writes(ast.NodeVisitor):
    def __init__(self, argv):
        self.argv = argv
        self.variables = {"Path": ("constructor", None), "open": ("open", None)}
        self.targets = []
        self.unknown = False
        self.uncertain = False

    def destination(self, value):
        if value[0] in ("literal", "path") and isinstance(value[1], str):
            self.targets.append(value[1])
        else:
            self.unknown = True

    def value(self, node):
        if isinstance(node, ast.Constant):
            return "literal", node.value
        if isinstance(node, ast.Name):
            return self.variables.get(node.id, UNKNOWN)
        if isinstance(node, ast.NamedExpr):
            value = self.value(node.value)
            self.assign(node.target, value)
            return value
        if isinstance(node, ast.Attribute):
            owner = self.value(node.value)
            if owner == UNRESOLVED_BINDING:
                return UNRESOLVED_BINDING
            if owner == ("module", "pathlib") and node.attr == "Path":
                return "constructor", None
            if owner in (("module", "builtins"), ("module", "io")) and node.attr == "open":
                return "open", None
            if owner == ("module", "sys") and node.attr == "argv":
                return "argv", None
            if owner[0] == "path" and node.attr == "parent":
                return "path", posixpath.dirname(owner[1])
            if owner[0] == "path" and node.attr in (
                "open",
                "write_text",
                "write_bytes",
                "touch",
                "unlink",
                "rename",
                "replace",
            ):
                return "path_method", (node.attr, owner)
            if node.attr in ("write_text", "write_bytes", "touch", "unlink"):
                return "path_method", (node.attr, UNKNOWN)
            return UNKNOWN
        if isinstance(node, ast.Subscript):
            owner, index = self.value(node.value), self.value(node.slice)
            if UNRESOLVED_BINDING in (owner, index):
                return UNRESOLVED_BINDING
            if (
                owner[0] == "argv"
                and index[0] == "literal"
                and isinstance(index[1], int)
                and -len(self.argv) <= index[1] < len(self.argv)
            ):
                return "literal", self.argv[index[1]]
            return UNKNOWN
        if isinstance(node, ast.BinOp):
            left, right = self.value(node.left), self.value(node.right)
            if UNRESOLVED_BINDING in (left, right):
                return UNRESOLVED_BINDING
            if (
                isinstance(node.op, ast.Div)
                and left[0] == "path"
                and right[0] in ("path", "literal")
                and isinstance(right[1], str)
            ):
                return "path", posixpath.join(left[1], right[1])
            return UNKNOWN
        if isinstance(node, ast.Call):
            # Evaluate arguments in source order before analyzing the call itself.
            function = self.value(node.func)
            args = [self.value(arg) for arg in node.args]
            keywords = {arg.arg: self.value(arg.value) for arg in node.keywords}
            if function == UNRESOLVED_BINDING:
                self.unknown = True
                return UNRESOLVED_BINDING
            if function[0] == "constructor":
                if args and all(value[0] in ("path", "literal") and isinstance(value[1], str) for value in args):
                    return "path", posixpath.join(*(value[1] for value in args))
                return UNKNOWN
            method, receiver = function[1] if function[0] == "path_method" else (None, UNKNOWN)
            if function[0] == "open" or method == "open":
                if None in keywords or any(isinstance(arg, ast.Starred) for arg in node.args):
                    self.unknown = True
                is_method = function[0] != "open"
                target = receiver if is_method else keywords.get("file", args[0] if args else UNKNOWN)
                mode_index = 0 if is_method else 1
                mode = keywords.get("mode", args[mode_index] if len(args) > mode_index else ("literal", "r"))
                if mode[0] != "literal" or not isinstance(mode[1], str):
                    self.unknown = True
                elif any(flag in mode[1] for flag in "wax+"):
                    self.destination(target)
                return UNKNOWN
            if method in ("write_text", "write_bytes", "touch", "unlink"):
                self.destination(receiver)
            elif method in ("rename", "replace") and receiver[0] == "path":
                self.destination(receiver)
                self.destination(keywords.get("target", args[0] if args else UNKNOWN))
            return UNKNOWN
        # Unsupported expressions can short-circuit or defer their children
        # (BoolOp, IfExp, comparisons, lambdas and comprehensions). Their stores
        # must not replace a source path with a speculative artifact path. Inspect
        # possible writes conservatively, keeping every such assignment unknown.
        for item in ast.walk(node):
            if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store):
                self.variables[item.id] = UNRESOLVED_BINDING
        previous, self.uncertain = self.uncertain, True
        try:
            values = [self.value(child) for child in ast.iter_child_nodes(node)]
        finally:
            self.uncertain = previous
        if any(
            value[0] in ("unresolved_binding", "open", "constructor", "path_method", "module", "path")
            for value in values
        ):
            return UNRESOLVED_BINDING
        return UNKNOWN

    def visit_Import(self, node):
        for alias in node.names:
            self.assign(ast.Name(id=alias.asname or alias.name), ("module", alias.name))

    def visit_ImportFrom(self, node):
        for alias in node.names:
            if node.module == "pathlib" and alias.name == "Path":
                self.assign(ast.Name(id=alias.asname or alias.name), ("constructor", None))
            elif node.module in ("builtins", "io") and alias.name == "open":
                self.assign(ast.Name(id=alias.asname or alias.name), ("open", None))

    def assign(self, target, value):
        if isinstance(target, ast.Name):
            self.variables[target.id] = UNRESOLVED_BINDING if self.uncertain else value
        else:
            for child in ast.walk(target):
                if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                    self.variables[child.id] = UNKNOWN

    def visit_Assign(self, node):
        value = self.value(node.value)
        for target in node.targets:
            self.assign(target, value)

    def visit_AnnAssign(self, node):
        self.assign(node.target, self.value(node.value) if node.value else UNKNOWN)

    def visit_AugAssign(self, node):
        self.value(node.value)
        self.assign(node.target, UNKNOWN)

    def visit_Expr(self, node):
        self.value(node.value)

    def generic_visit(self, node):
        if isinstance(node, ast.stmt):
            # Conditional/control-flow assignments cannot replace known path values
            # speculatively. Keep them unknown until a subsequent direct assignment.
            assigned = {
                item.id for item in ast.walk(node) if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)
            }
            for name in assigned:
                self.variables[name] = UNRESOLVED_BINDING
            previous, self.uncertain = self.uncertain, True
            super().generic_visit(node)
            self.uncertain = previous
        else:
            super().generic_visit(node)

    def visit_Call(self, node):
        self.value(node)


def main():
    request = json.load(sys.stdin)
    writes = Writes(request["argv"])
    try:
        writes.visit(ast.parse(request["code"]))
    except (SyntaxError, RecursionError, ValueError):
        writes.unknown = True
    print(json.dumps({"targets": writes.targets, "unknown": writes.unknown}))


if __name__ == "__main__":
    main()
