#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bake a live snapshot into a blank-workflow scaffold, as local-agent/agent-guidance.md asks.

For a scene made by ``create_blank_environment.py`` the bake is mechanical: the snapshot's ``authored_items_python``
replaces the scaffold's ``AUTHORED_ITEMS`` tuple and its ``manifest_capabilities`` replace the same keys of the scene
manifest. This script does exactly that, after the checks ``authoring_info.py snapshot`` makes, so no one writes
robot, camera or pose code by hand (NVBug 7184853: a hand-written G1 bake lost the robot and wrote a ``Pose`` the
runtime does not accept). Everything else in both files is kept. A scene without the scaffold tuple is refused: bake
it as ``authoring_info.py snapshot`` lists under ``bake_plan.robots``.

    arena/.venv/bin/python scripts/apply_authored_snapshot.py <workflow> <live_scene.json> [--dry-run]
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import authoring_info  # noqa: E402  (scripts/ sibling; it puts arena/ on sys.path)

TUPLE_NAME = "AUTHORED_ITEMS"


def _scene_id(root: Path, workflow: str) -> str:
    declarations = sorted(root.glob(f"workflows/*/{workflow}.yaml"))
    if len(declarations) != 1:
        raise SystemExit(
            f"apply_authored_snapshot: expected one workflows/*/{workflow}.yaml, found {len(declarations)}"
        )
    match = re.search(r"^scene:\s*([A-Za-z_][\w]*)\s*$", declarations[0].read_text(encoding="utf-8"), re.M)
    if match is None:
        raise SystemExit(f"apply_authored_snapshot: no scene: line in {declarations[0]}")
    return match.group(1)


def _tuple_assignments(source: str) -> list[ast.Assign | ast.AnnAssign]:
    """The top-level assignments of ``AUTHORED_ITEMS`` that have a value."""
    found = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if [getattr(target, "id", None) for target in targets] == [TUPLE_NAME]:
                found.append(node)
    return found


def apply_items(source: str, items_python: str) -> str:
    """Replace the value of the one top-level ``AUTHORED_ITEMS`` assignment, keeping every other line."""
    targets = _tuple_assignments(source)
    if len(targets) != 1:
        raise SystemExit(
            f"apply_authored_snapshot: the scene source has {len(targets)} top-level {TUPLE_NAME} assignments, not the "
            "one create_blank_environment.py writes; bake each robot as `authoring_info.py snapshot` lists it under "
            "bake_plan.robots instead"
        )
    value = targets[0].value
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line.encode("utf-8")))
    data = source.encode("utf-8")
    start = offsets[value.lineno - 1] + value.col_offset
    end = offsets[value.end_lineno - 1] + value.end_col_offset
    result = (data[:start] + items_python.encode("utf-8") + data[end:]).decode("utf-8")
    if ast.literal_eval(_tuple_assignments(result)[0].value) != ast.literal_eval(items_python):
        raise SystemExit("apply_authored_snapshot: the applied tuple does not read back as the snapshot's items")
    return result


def _yaml_value(value: Any) -> str:
    # JSON is YAML: lists and scalars keep the flow style the scaffold manifest uses.
    return json.dumps(value)


def apply_capabilities(manifest: str, capabilities: dict[str, Any]) -> str:
    """Set each capability key of the scene manifest, keeping its other keys, comments and order."""
    lines = manifest.splitlines(keepends=True)
    for key, value in capabilities.items():
        rendered = f"{key}: {_yaml_value(value)}\n"
        index = next((i for i, line in enumerate(lines) if re.match(rf"^{re.escape(key)}\s*:", line)), None)
        if index is None:
            if lines and not lines[-1].endswith("\n"):
                lines[-1] += "\n"
            lines.append(rendered)
            continue
        end = index + 1
        # A block value continues on indented or list lines.
        while end < len(lines) and (lines[end].startswith((" ", "\t", "-")) and lines[end].strip()):
            end += 1
        lines[index:end] = [rendered]
    return "".join(lines)


def _check_manifest(text: str, capabilities: dict[str, Any]) -> None:
    try:
        import yaml
    except ImportError:  # the arena environment has PyYAML; without it the line edit stands unchecked
        return
    loaded = yaml.safe_load(text)
    wrong = {key for key, value in capabilities.items() if loaded.get(key) != value}
    if wrong:
        raise SystemExit(f"apply_authored_snapshot: manifest keys did not read back: {sorted(wrong)}")


def _write(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".apply.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("workflow")
    parser.add_argument("snapshot", type=Path, help="the live_scene.json export-scene wrote")
    parser.add_argument("--dry-run", action="store_true", help="print the changes without writing them")
    args = parser.parse_args(argv)

    root = authoring_info.WORKFLOWS_ROOT
    # The checks of `authoring_info.py snapshot`: a valid export of this workflow, not older than the last live edit.
    resolved = authoring_info._resolved_snapshot(args.snapshot, args.workflow)
    scene_id = _scene_id(root, args.workflow)
    source_path = root / "arena" / "i4h_arena" / "scenes" / f"{scene_id}.py"
    manifest_path = root / "arena" / "i4h_arena" / "scenes" / "manifest" / f"{scene_id}.yaml"
    for path in (source_path, manifest_path):
        if not path.is_file():
            raise SystemExit(f"apply_authored_snapshot: {path.relative_to(root)} not found")

    old_source = source_path.read_text(encoding="utf-8")
    old_manifest = manifest_path.read_text(encoding="utf-8")
    new_source = apply_items(old_source, resolved["authored_items_python"])
    new_manifest = apply_capabilities(old_manifest, resolved["manifest_capabilities"])
    _check_manifest(new_manifest, resolved["manifest_capabilities"])

    for path, old, new in ((source_path, old_source, new_source), (manifest_path, old_manifest, new_manifest)):
        name = str(path.relative_to(root))
        sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), new.splitlines(True), name, name))
        if not args.dry_run and new != old:
            _write(path, new)
    items = len(ast.literal_eval(resolved["authored_items_python"]))
    verb = "would apply" if args.dry_run else "applied"
    print(
        f"apply_authored_snapshot {verb}: {items} authored items to {source_path.relative_to(root)}, "
        f"{', '.join(resolved['manifest_capabilities'])} to {manifest_path.relative_to(root)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
