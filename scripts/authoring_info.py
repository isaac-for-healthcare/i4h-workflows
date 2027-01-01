#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Return code-ready facts for an i4h coding agent without launching Isaac Sim."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from pprint import pformat
from typing import Any

WORKFLOWS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKFLOWS_ROOT / "arena"))

from i4h_arena.assets.authoring_catalog import AUTHORING_ASSETS, authoring_asset
from i4h_arena.authoring import load_snapshot, manifest_capabilities


def _asset_payload(name: str) -> dict[str, Any]:
    return {"name": name, **asdict(authoring_asset(name))}


def _require_export_after_last_live_edit(path: Path) -> None:
    """Under the Local Agent, refuse an export older than the last live edit (NVBug 7083316).

    An earlier bake leaves its live_scene.json in the run directory. When the next export is refused (for a
    missing visual check, say) and writes nothing, a snapshot of the old file would report the scene before the
    edits since and, by succeeding, use up the user's bake request. live_scene_edit.py touches the stamp on
    every live edit.
    """
    if os.environ.get("I4H_LOCAL_AGENT") != "1":
        return
    stamp = WORKFLOWS_ROOT / ".run" / "local-agent-bridge" / "live_edit.stamp"
    try:
        last_edit = stamp.stat().st_mtime_ns
        exported = path.stat().st_mtime_ns
    except OSError:
        return
    if exported < last_edit:
        raise SystemExit(
            f"snapshot: {path} was exported before the last live edit. Run `live_scene_edit.py export-scene` "
            "again and snapshot its output; if the export is refused, fix what it reports first."
        )


def _scenes_with_embodiment(manifest_name: str) -> list[str]:
    """Maintained scene sources whose manifest declares this embodiment: the pattern a bake copies."""
    sources: list[str] = []
    for manifest in sorted((WORKFLOWS_ROOT / "arena" / "i4h_arena" / "scenes" / "manifest").glob("*.yaml")):
        lines = manifest.read_text(encoding="utf-8").splitlines()
        if f"embodiment: {manifest_name}" not in lines:
            continue
        impl = next((line.split(":", 1)[1].strip() for line in lines if line.startswith("impl:")), "")
        module = impl.split(":", 1)[0]
        if module:
            sources.append("arena/" + module.replace(".", "/") + ".py")
    return sources


def _robot_bake_plan(item: dict[str, Any], environment_root: str) -> dict[str, Any]:
    """How a robot of the live snapshot is baked: as its registered embodiment, never as a USD asset (NVBug 7184853)."""
    embodiment = item["catalog"]["embodiment"]
    return {
        "prim": item.get("prim_path") or f"{environment_root}/{item['relative_prim_path']}",
        "embodiment_module": embodiment["module"],
        "embodiment_registry_name": embodiment["registry_name"],
        "initial_pose": {"position_xyz": item["position_m"], "rotation_xyzw": item["rotation_xyzw"]},
        **({"joint_positions": item["joint_positions"]} if "joint_positions" in item else {}),
        "manifest": {
            "embodiment": embodiment["manifest_name"],
            "cameras": [alias for alias, _ in embodiment["camera_aliases"]],
            "robots": [embodiment["robot_name"]],
        },
        "pattern": _scenes_with_embodiment(embodiment["manifest_name"]),
        "how": (
            f"In the scene class, import {embodiment['module']} in register_assets, build the embodiment with "
            f"registry.get_asset_by_name({embodiment['registry_name']!r})(...), call set_initial_pose(ArenaPose("
            "position_xyz=initial_pose.position_xyz, rotation_xyzw=initial_pose.rotation_xyzw)) and pass it as "
            "the Arena environment's embodiment, as the pattern scenes do. Declare the manifest values in the "
            "scene manifest. When joint_positions is present, replace scene_config.robot.init_state.joint_pos "
            "with those saved joint values (literal names, radians/metres), overriding the embodiment defaults. "
            "Do not add the robot's USD to the asset source: the embodiment spawns it."
        ),
    }


def _resolved_snapshot(path: Path, workflow: str) -> dict[str, Any]:
    _require_export_after_last_live_edit(path)
    snapshot = load_snapshot(path, workflow)
    items: list[dict[str, Any]] = []
    for source in snapshot["items"]:
        item = dict(source)
        if item["kind"] == "known_asset":
            item["catalog"] = asdict(authoring_asset(item["preset"]))
        items.append(item)
    robots = [item for item in items if item.get("catalog", {}).get("embodiment")]
    return {
        "snapshot": {**snapshot, "items": items},
        "manifest_capabilities": manifest_capabilities(snapshot),
        "authored_items_python": pformat(
            tuple(
                {key: value for key, value in item.items() if key not in {"prim_path", "attached_cameras"}}
                for item in snapshot["items"]
            ),
            width=100,
        ),
        "bake_plan": {"robots": [_robot_bake_plan(item, snapshot["environment_root"]) for item in robots]},
    }


def snapshot_file(value: str) -> Path:
    """The live_scene.json export-scene wrote; its run directory is not a snapshot (WF-AI-078 passed the folder)."""
    path = Path(value)
    if path.is_dir():
        raise argparse.ArgumentTypeError(
            f"{path} is a directory; pass the live_scene.json that export-scene wrote in it "
            f"({path / 'live_scene.json'})"
        )
    return path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true", help="emit compact JSON")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("assets", help="list every reusable asset preset")

    asset = commands.add_parser("asset", help="show one reusable asset preset")
    asset.add_argument("name", choices=sorted(AUTHORING_ASSETS))

    snapshot = commands.add_parser(
        "snapshot",
        help="validate a live snapshot and resolve its catalog and manifest facts",
    )
    snapshot.add_argument("workflow")
    snapshot.add_argument("path", type=snapshot_file)
    return parser


def _require_export_receipt(path: Path, workflow: str) -> None:
    """Under the Local Agent, resolve a bake only from the file export-scene wrote, unchanged (NVBug 7184853).

    export-scene checks the cameras and the paused state before it leaves this receipt; a snapshot written by hand would
    pass the schema and get a grant to rewrite the scene.
    """
    state = WORKFLOWS_ROOT / ".run" / "local-agent-bridge"
    if os.environ.get("I4H_LOCAL_AGENT") != "1" or not (state / f"{workflow}.bake").is_file():
        return
    try:
        receipt = json.loads((state / f"{workflow}.export").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        receipt = {}
    if (
        receipt.get("snapshot") != str(path.resolve())
        or receipt.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest()
    ):
        raise SystemExit(
            f"snapshot: {path} is not the file the last `live_scene_edit.py export-scene --workflow {workflow}` wrote. "
            "Run export-scene and pass its output unchanged; never write or edit a snapshot"
        )


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "assets":
        payload: object = [_asset_payload(name) for name in sorted(AUTHORING_ASSETS)]
    elif args.command == "asset":
        payload = _asset_payload(args.name)
    else:
        _require_export_receipt(args.path, args.workflow)
        payload = _resolved_snapshot(args.path, args.workflow)
    print(
        json.dumps(
            payload,
            indent=None if args.compact else 2,
            separators=(",", ":") if args.compact else None,
            sort_keys=True,
        )
    )
    # tmux-shell.sh holds the session lock and consumes authorization only for
    # snapshots that reached this point, even inside compound shell commands.
    receipt = os.environ.get("I4H_BAKE_SNAPSHOT_RECEIPT")
    if args.command == "snapshot" and receipt:
        sys.stdout.flush()
        with Path(receipt).open("a", encoding="utf-8") as stream:
            stream.write(args.workflow + "\n")
    request = (
        WORKFLOWS_ROOT / ".run" / "local-agent-bridge" / f"{args.workflow}.bake" if args.command == "snapshot" else None
    )
    if (
        request is not None
        and os.environ.get("I4H_LOCAL_AGENT") == "1"
        and request.is_file()
        and request.stat().st_size
    ):
        # NVBug 7184853: only a snapshot taken under the user's recorded bake request (bridge.sh bake, which
        # tmux-shell.sh checks before it lets the snapshot run) may be applied, once, to this exact file; a request
        # already applied grants nothing more, even before the shell retires it. Each `bridge.sh bake` rewrites the
        # record, so its write time is part of the request's identity: the user asking again in the same words
        # after an applied bake is a new request.
        bake = f"{hashlib.sha256(request.read_bytes()).hexdigest()}:{request.stat().st_mtime_ns}"
        applied = apply_grant(args.workflow).with_suffix(".applied")
        if not applied.is_file() or applied.read_text(encoding="utf-8").strip() != bake:
            grant = apply_grant(args.workflow)
            grant.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(args.path.read_bytes()).hexdigest()
            grant.write_text(
                json.dumps({"snapshot": str(args.path.resolve()), "sha256": digest, "bake": bake}) + "\n",
                encoding="utf-8",
            )
    return 0


def apply_grant(workflow: str) -> Path:
    """Written by a successful snapshot under the Local Agent; scripts/apply_authored_snapshot.py uses it up."""
    return WORKFLOWS_ROOT / ".run" / "local-agent-bridge" / f"{workflow}.apply"


if __name__ == "__main__":
    raise SystemExit(main())
