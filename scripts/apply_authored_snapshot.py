#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bake a live snapshot into a blank-workflow scaffold, as local-agent/agent-guidance.md asks.

For a scene made by ``create_blank_environment.py`` the bake is mechanical: the snapshot's ``authored_items_python``
replaces the scaffold's ``AUTHORED_ITEMS`` tuple and its ``manifest_capabilities`` replace the same keys of the scene
manifest. This script does exactly that, after the checks ``authoring_info.py snapshot`` makes, so no one writes
robot, camera or pose code by hand (NVBug 7184853: a hand-written G1 bake lost the robot and wrote a ``Pose`` the
runtime does not accept). Everything else in both files is kept, byte for byte. Anything it cannot change that safely
(a computed tuple, a scene that does not build from it, a commented or multi-line manifest value, CRLF files) is
refused before either file is written. Both files change together or neither does.

Under the Local Agent it applies only the snapshot a bake request let ``authoring_info.py snapshot`` take, once.

    arena/.venv/bin/python scripts/apply_authored_snapshot.py <workflow> <run dir>/live_scene.json [--dry-run]
"""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import authoring_info  # noqa: E402  (scripts/ sibling; it puts arena/ on sys.path)

TUPLE_NAME = "AUTHORED_ITEMS"
SCAFFOLD_CONTROL_HZ = 60.0  # create_blank_environment.py's manifest default, the rate of a scene without a robot


def _refuse(message: str) -> None:
    raise SystemExit(f"apply_authored_snapshot: {message}; nothing was changed")


def _scene_id(root: Path, workflow: str) -> str:
    if not re.fullmatch(r"[a-z_][a-z0-9_]*", workflow):
        _refuse(f"{workflow!r} is not a workflow id")
    declarations = sorted(root.glob(f"workflows/*/{workflow}.yaml"))
    if len(declarations) != 1:
        _refuse(f"expected one workflows/*/{workflow}.yaml, found {len(declarations)}")
    scene = (yaml.safe_load(declarations[0].read_text(encoding="utf-8")) or {}).get("scene")
    if not isinstance(scene, str) or not re.fullmatch(r"[a-z_][a-z0-9_]*", scene):
        _refuse(f"no scene id in {declarations[0].relative_to(root)}")
    return scene


def _tuple_assignments(tree: ast.Module) -> list[ast.Assign | ast.AnnAssign]:
    """The top-level assignments of ``AUTHORED_ITEMS``."""
    found = []
    for node in tree.body:
        if isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [n for target in targets for n in ast.walk(target) if isinstance(n, ast.Name)]
            if any(name.id == TUPLE_NAME for name in names):
                found.append(node)
    return found


def _builds_from_tuple(tree: ast.Module) -> bool:
    """Whether the scene passes ``AUTHORED_ITEMS`` to ``build_authored_content``, as the scaffold does."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", getattr(node.func, "attr", None)) == "build_authored_content"
            and node.args
            and getattr(node.args[0], "id", None) == TUPLE_NAME
        ):
            return True
    return False


def apply_items(source: str, items_python: str) -> str:
    """Replace the value of the one top-level ``AUTHORED_ITEMS`` literal, keeping every other byte."""
    tree = ast.parse(source)
    targets = _tuple_assignments(tree)
    if (
        len(targets) != 1
        or targets[0].value is None
        or (isinstance(targets[0], ast.Assign) and len(targets[0].targets) != 1)
        or getattr(targets[0].targets[0] if isinstance(targets[0], ast.Assign) else targets[0].target, "id", None)
        != TUPLE_NAME
    ):
        _refuse(
            f"the scene source has {len(targets)} top-level {TUPLE_NAME} assignments, not the one "
            "create_blank_environment.py writes; bake each robot as `authoring_info.py snapshot` lists it under "
            "bake_plan.robots instead"
        )
    if not _builds_from_tuple(tree):
        _refuse(f"the scene does not build from {TUPLE_NAME} (build_authored_content({TUPLE_NAME}, ...))")
    value = targets[0].value
    try:
        current = ast.literal_eval(value)
    except ValueError:
        current = None
    if not isinstance(current, tuple) or not all(isinstance(item, dict) for item in current):
        _refuse(f"{TUPLE_NAME} is not a literal tuple of authored items (it was edited by hand?); change it yourself")
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line.encode("utf-8")))
    data = source.encode("utf-8")
    start = offsets[value.lineno - 1] + value.col_offset
    end = offsets[value.end_lineno - 1] + value.end_col_offset
    result = (data[:start] + items_python.encode("utf-8") + data[end:]).decode("utf-8")
    if ast.literal_eval(_tuple_assignments(ast.parse(result))[0].value) != ast.literal_eval(items_python):
        _refuse("the applied tuple does not read back as the snapshot's items")
    return result


def _manifest_keys(manifest: str) -> dict[str, tuple[int, int, int]]:
    """Top-level key -> (line, value start line, value end line), from the YAML parser; repeated keys refused."""
    node = yaml.compose(manifest)
    if node is None:
        return {}
    if not isinstance(node, yaml.MappingNode):
        _refuse("the scene manifest is not a mapping")
    keys: dict[str, tuple[int, int, int]] = {}
    for key, value in node.value:
        if key.value in keys:
            _refuse(f"the scene manifest repeats {key.value!r}")
        end = value.end_mark.line - (1 if value.end_mark.column == 0 else 0)
        keys[key.value] = (key.start_mark.line, value.start_mark.line, end)
    return keys


def apply_capabilities(manifest: str, capabilities: dict[str, Any]) -> str:
    """Set each capability key of the scene manifest on its own line, keeping every other line as it is."""
    lines = manifest.splitlines(keepends=True)
    keys = _manifest_keys(manifest)
    for key, value in capabilities.items():
        rendered = f"{key}: {json.dumps(value)}\n"  # JSON is YAML: the flow style the scaffold manifest uses
        if key not in keys:
            if lines and not lines[-1].endswith("\n"):
                lines[-1] += "\n"
            lines.append(rendered)
            continue
        line, start, end = keys[key]
        if start != line or end != line or "#" in lines[line] or not re.match(rf"^{re.escape(key)}\s*:", lines[line]):
            _refuse(
                f"the manifest's {key}: value has a comment, quotes or spans lines; "
                f"set it to {json.dumps(value)} yourself"
            )
        lines[line] = rendered
    return "".join(lines)


def _check_manifest(old: str, new: str, capabilities: dict[str, Any]) -> None:
    before, after = yaml.safe_load(old) or {}, yaml.safe_load(new) or {}
    wrong = sorted(key for key, value in capabilities.items() if after.get(key) != value)
    changed = sorted(key for key in {*before, *after} - set(capabilities) if before.get(key) != after.get(key))
    if wrong or changed:
        _refuse(f"the manifest did not read back (wrong {wrong}, changed {changed})")


def _consume_grant(workflow: str, snapshot: Path, *, dry_run: bool) -> Path | None:
    """Under the Local Agent, the grant the authorized snapshot left for exactly this file (NVBug 7184853)."""
    if os.environ.get("I4H_LOCAL_AGENT") != "1" or dry_run:
        return None
    grant = authoring_info.apply_grant(workflow)
    try:
        data = json.loads(grant.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    if data.get("snapshot") != str(snapshot.resolve()) or data.get("sha256") != digest:
        _refuse(
            "no bake grant for this snapshot: under the Local Agent a bake is applied only after the user asked for it "
            "(bridge.sh bake) and `authoring_info.py snapshot` ran on this same live_scene.json; one grant, one apply"
        )
    return grant


def _write_both(changes: list[tuple[Path, str, str]]) -> None:
    """Replace each file with its new text, or none: on a failure the files already replaced get their old text."""
    staged = []
    try:
        for path, _, new in changes:
            temporary = path.with_name(f".{path.name}.apply.{os.getpid()}")
            with temporary.open("x", encoding="utf-8", newline="") as stream:
                stream.write(new)
            os.chmod(temporary, path.stat().st_mode & 0o7777)
            staged.append((path, temporary))
        done = []
        try:
            for path, temporary in staged:
                os.replace(temporary, path)
                done.append(path)
        except OSError:
            for path, old, _ in changes:
                if path in done:
                    with path.open("w", encoding="utf-8", newline="") as stream:
                        stream.write(old)
            raise
    finally:
        for _, temporary in staged:
            temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("workflow")
    parser.add_argument("snapshot", type=authoring_info.snapshot_file, help="the live_scene.json export-scene wrote")
    parser.add_argument("--dry-run", action="store_true", help="print the changes without writing them")
    args = parser.parse_args(argv)

    root = authoring_info.WORKFLOWS_ROOT
    # The checks of `authoring_info.py snapshot`: a valid export of this workflow, not older than the last live edit.
    resolved = authoring_info._resolved_snapshot(args.snapshot, args.workflow)
    grant = _consume_grant(args.workflow, args.snapshot, dry_run=args.dry_run)
    scene_id = _scene_id(root, args.workflow)
    source_path = root / "arena" / "i4h_arena" / "scenes" / f"{scene_id}.py"
    manifest_path = root / "arena" / "i4h_arena" / "scenes" / "manifest" / f"{scene_id}.yaml"
    for path in (source_path, manifest_path):
        if path.is_symlink() or not path.is_file():
            _refuse(f"{path.relative_to(root)} is not a regular file")
        if b"\r\n" in path.read_bytes():
            _refuse(f"{path.relative_to(root)} has CRLF line ends")

    capabilities = dict(resolved["manifest_capabilities"])
    old_source = source_path.read_text(encoding="utf-8")
    old_manifest = manifest_path.read_text(encoding="utf-8")
    current = yaml.safe_load(old_manifest) or {}
    current_rate = current.get("control_hz")
    removing_robot = current.get("embodiment", "none") != "none" and capabilities.get("embodiment") == "none"
    if "control_hz" not in capabilities and removing_robot and current_rate != SCAFFOLD_CONTROL_HZ:
        # The robot this bake removes set the rate; a scene without one runs at the scaffold's rate. A rate set on a
        # scene that had no robot is kept.
        capabilities["control_hz"] = SCAFFOLD_CONTROL_HZ
        print(f"apply_authored_snapshot: control_hz {current_rate} -> the scaffold's {SCAFFOLD_CONTROL_HZ} (no robot)")
    new_source = apply_items(old_source, resolved["authored_items_python"])
    new_manifest = apply_capabilities(old_manifest, capabilities)
    _check_manifest(old_manifest, new_manifest, capabilities)

    changes = [(source_path, old_source, new_source), (manifest_path, old_manifest, new_manifest)]
    for path, old, new in changes:
        name = str(path.relative_to(root))
        sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), new.splitlines(True), name, name))
    if not args.dry_run:
        _write_both([change for change in changes if change[1] != change[2]])
        if grant is not None:
            # The request this grant came from is used up: a second snapshot under it grants nothing.
            bake = json.loads(grant.read_text(encoding="utf-8")).get("bake", "")
            grant.with_suffix(".applied").write_text(bake + "\n", encoding="utf-8")
            grant.unlink(missing_ok=True)
    items = len(ast.literal_eval(resolved["authored_items_python"]))
    verb = "would apply" if args.dry_run else "applied"
    print(
        f"apply_authored_snapshot {verb}: {items} authored items to {source_path.relative_to(root)}, "
        f"{', '.join(capabilities)} to {manifest_path.relative_to(root)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
