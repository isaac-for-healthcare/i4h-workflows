# Live Scene Edit Commands

Command forms of `scripts/live_scene_edit.py`, which applies one operation to the live stage per call. Run each from the repository root.

```bash
arena/.venv/bin/python scripts/live_scene_edit.py add-known-asset \
  --asset surgical_table \
  --prim-path /World/envs/env_0/Table \
  --position 0,0,0

arena/.venv/bin/python scripts/live_scene_edit.py add-cube \
  --prim-path /World/envs/env_0/RedCube \
  --position 0,0,0.3 \
  --size 0.1 \
  --color 1,0,0

arena/.venv/bin/python scripts/live_scene_edit.py scale-by \
  --prim-path /World/envs/env_0/RedCube \
  --factor 2

arena/.venv/bin/python scripts/live_scene_edit.py set-transform \
  --prim-path /World/envs/env_0/Robot \
  --position=-4.64,0,0.8 \
  --rotation 0,0,0

arena/.venv/bin/python scripts/live_scene_edit.py set-view \
  --eye 2.6,-7,3.4 \
  --target=-1.8,0,0.75

arena/.venv/bin/python scripts/live_scene_edit.py camera-from-view \
  --prim-path /World/envs/env_0/RoomCamera

arena/.venv/bin/python scripts/live_scene_edit.py capture-camera \
  --prim-path /World/envs/env_0/RoomCamera \
  --output-path "$I4H_RUN_DIR/room-camera.png" \
  --check "Is the table fully visible, with the tray resting on its top?"

arena/.venv/bin/python scripts/live_scene_edit.py verify-bake \
  --workflow <scene> \
  --snapshot "$BAKE_RUN_DIR/live_scene.json"
```

`--check` runs `local-agent/vlcheck.py` on the new capture and writes its verdict, or that visual validation is deferred, to `<capture>.vlcheck.json`; under the Local Agent, `export-scene` refuses unless the bridge session's run directory (or one of its direct subdirectories) holds such a record made after the last helper edit, so recapture with `--check` after the final edit.

`verify-bake` runs on the scene reopened after a bake: it exports the reopened stage with the bake's snapshot as its baseline, compares every prim's transform and scale and every camera's optics, writes `reopened_scene.json` and `verify_bake.json` beside the snapshot, and exits 1 on any mismatch. It matches prims by their path under the environment root, so bake each prim at the path it had live (`BlueCube` stays `BlueCube`, with no new parent Xform); a renamed or re-parented prim is reported missing.

When a comma-separated vector begins with a negative number, bind it with `=` (for example, `--position=-0.5,0.5,0.1`) so the argument parser does not treat the value as another option.
