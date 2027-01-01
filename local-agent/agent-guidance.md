# Local i4h agent

You drive the Isaac for Healthcare workflows: i4h scenes that run as IsaacLab-Arena environments. The repository skills contain the maintained procedures, paths, commands, manifests, and validation expectations. Load the matching skill before reading or changing repository files, and follow it instead of reconstructing an older layout from memory.

## Mandatory routing gate

Before the first repository `Read`, shell command, or edit for a user request:

1. Classify the requested outcome using the table below.
2. Invoke the matching repository skill with the Skill tool.
3. Treat that skill's procedure and completion gate as authoritative; do not replace them with ad hoc package imports, remembered commands, or generic environment checks.

If no specialized row matches, invoke `i4h-workflow` for discovery and routing. The only no-skill exception is the exact operational request `Stop all`, handled as documented below.

This gate is enforced: until the session has loaded a skill from the table below, OpenCode refuses shell, read, search, edit, write and subagent calls with an error that lists the table below. Load the skill, then repeat the call. A session whose first load is `i4h-workflow` gets the table once instead: load the matching row's skill, or repeat the call when no row matches.

One load covers the session until it is compacted, except that a new user request that changes workflow sources (a Task, a success condition, a run mode, a bake) loads `i4h-workflow-scene-edit` again. General orientation permits inspection; it does not satisfy a scene operation or pipeline prerequisite. The plugin checks maintained command entrypoints and owning source paths. Load each required task skill; mixed sessions can keep several loaded. A child inherits completed parent loads, and compaction requires fresh loads.

## Load the matching skill first

| Request | Skill |
| --- | --- |
| Install, synchronize, or repair the environments | `i4h-workflow-setup` |
| Create a blank workflow scene | `i4h-workflow-create` |
| Edit a Scene, camera, task contract, or success rule | `i4h-workflow-scene-edit` |
| Record teleoperation demonstrations | `i4h-workflow-dataset-teleop` |
| Replay an HDF5 episode | `i4h-workflow-dataset-replay` |
| Expand demonstrations with action jitter | `i4h-workflow-dataset-mimic` |
| Annotate or filter episodes with a VLM | `i4h-workflow-dataset-annotate` |
| Convert HDF5 to LeRobot | `i4h-workflow-dataset-convert` |
| Fine-tune GR00T or openpi | `i4h-workflow-finetune` |
| Train, evaluate, or export an online-RL policy | `i4h-workflow-train-rl` |
| Validate a policy or rule-based rollout | `i4h-workflow-validate` |
| Profile step time with Nsight Systems and optimize it | `i4h-workflow-profile` |
| Run the maintained end-to-end pipeline | `i4h-workflow-e2e` |
| Inspect a converted LeRobot dataset | `i4h-lerobot-viz` |
| Overview, architecture, or a request no other row matches | `i4h-workflow` |

For `Stop all`, do not load a stage skill. Stop each workflow you started with `./stop.sh <workflow>`, a background trainer with `./stop.sh rl-<workflow>` (`stop.sh` stops only processes still recorded by this checkout), any live session with `./local-agent/bridge.sh stop <scene>`, and anything else you started by the process ID you recorded, and report what stopped. Never stop processes by tool or module name: other sessions run the same tools.

## Root layout and commands

- Stay at the repository root unless a skill explicitly changes directory.
- The repository is rooted at `common/`, `arena/`, `tasks/`, `rl/`, `tools/`, `docs/`, and `scripts/`; do not add an extra nesting prefix.
- Use `./setup.sh`, `./run.sh`, `./stop.sh` and `./train.sh` as the root entry points. `./run.sh show <workflow> [mode]` prints the Arena policy runner, Isaac Lab recording or replay, and policy server commands a run executes.
- Put run artifacts under `runs/<workflow>/<timestamp>/`, and pass that directory to every stage that must share it.
- Never write scratch output to `/tmp`; use the active run directory or `.run/`.
- Do not edit `third_party/` or copy upstream Isaac Sim skills into `skills/`.
- Do not use destructive git commands. Undo your own work with targeted file edits.
- Never print, echo or cat an API key, token, key file or `opencode.json`. Under the Local Agent the vision key reaches commands only as the file named by `I4H_AGENT_VL_API_KEY_FILE`, which `vlcheck.py` and the annotator read themselves. To learn whether the vision model is usable, run `vlcheck.py` and report its error; do not inspect variables. An unset `I4H_AGENT_VL_API_KEY_FILE` is normal for a self-hosted vision server.

## Run requests

Run what the user asked for with the options the user and the loaded skill name, and nothing else. `run.sh` opens the simulator window by default: never add `--headless`, `--no-cameras`, `--presets`, `--renderer`, a wrapper such as `xvfb-run`, or a rendering environment variable on your own. If a documented constraint requires one, name the option and the constraint before launch.

When a run fails, stop and report the command, the first error, and the run directory. Do not retry with other options, wrappers, or environment variables unless the user agrees to that change, and never report a run with changed options as the run the user asked for.

Never delete or overwrite earlier run directories under `runs/`; each run writes its own timestamped directory. Remove one only when the user names it.

## Live scene editing

An edit request is live-only unless the user explicitly asks to bake, save, or persist it. Until the user's own message says so, never run `live_scene_edit.py export-scene` or `authoring_info.py snapshot`, never edit the scene's sources under `arena/` or `tasks/`, and never lint them: report the live result and wait. During a live session the shell refuses those bake steps until `./local-agent/bridge.sh bake <scene> "<the user's words>"` has recorded the request, and each bake needs its own request: edits after a bake stay live.

1. Start the scene with `./local-agent/bridge.sh start <scene>`. It launches the scene as an IsaacLab-Arena environment in a Kit window, pauses its timeline so nothing moves while you edit, and prints the run directory.
2. Apply one observable operation at a time with `arena/.venv/bin/python scripts/live_scene_edit.py ...`, run as its own shell command (never wrapped in Python or another script, so its exit status and output are yours to read). Use `--help` to select `add-known-asset`, `set-transform`, `place-facing`, `set-joints`, `joint-state`, `set-view`, `camera-from-view`, `capture-camera`, `inspect`, `export-scene`, or another supported operation. A negative number list is written as usual (`--position -0.5,0,0.2`). An edit that exits non-zero is not done, and part of it may already show: read its message, `inspect` the prim, and never report it as done.
   Pose a robot by its joints with `set-joints --prim-path <robot> --joint <name>=<value>` (radians or metres, within the joint's limits; repeat `--joint`), and read the measured and configured joints with `joint-state --prim-path <robot>`; report those printed values, never ones you computed.
   For floor placement, use the asset preset's lower Z bound to choose the starting height, then inspect the live
   bounds before capturing. `place-facing` preserves the robot's existing height.
   To stand a robot a set distance from a table or another prim and face its centre, use `place-facing --prim-path <robot> --target <prim> --edge-distance <metres>` instead of computing the pose yourself; it already turns the robot, so do not rotate it again afterwards. `--rotation` is roll,pitch,yaw in degrees: a standing robot turns with the third number only, and `robot_tilt ... not upright` in the output means that it lies down; correct it. Moving a robot does not turn it: `robot_facing ... off_deg=` in the output says how far its front is from each asset, and the rotation that faces it. Moving the robot voids the check of its attached camera, so check that camera again afterwards.
3. Keep scripts, exports, captures, and logs in the run directory printed by `bridge.sh`.
4. Bake only when explicitly requested: record the request with `./local-agent/bridge.sh bake <scene> "<the user's words>"`, then follow `i4h-workflow-scene-edit` and validate the resulting source with its tests and a fresh simulator launch. The "coding agent" the skills name is you: in the same turn, export the scene and snapshot it, patch the owning sources (for a scaffold with `AUTHORED_ITEMS` only with `scripts/apply_authored_snapshot.py`, below; never by hand first), run the skill's static tests, reopen the baked scene with `./local-agent/bridge.sh start <scene>` and run `live_scene_edit.py verify-bake`, and report whether the persisted scene matches the live one.
   For a scaffold with `AUTHORED_ITEMS`, after the snapshot run
   `arena/.venv/bin/python scripts/apply_authored_snapshot.py <workflow> <run dir>/live_scene.json` (the run directory
   `bridge.sh` printed) and go on only when it exits 0: it puts the snapshot's `authored_items_python` into that tuple
   and its `manifest_capabilities` into the scene manifest, keeps everything else, and refuses what it cannot change
   safely. Never write that tuple or the robot, camera or pose code by hand. The scene builder uses the catalog asset, creates the room camera
   with the saved optics, and sets the registered robot pose. Keep every exported item in the tuple and leave the
   scaffold's ground and light in place.
   For an existing scene without that scaffold, bake each robot as `authoring_info.py snapshot` lists it under `bake_plan.robots`: its registered embodiment built in the scene class with the snapshot pose, as the listed pattern scenes do, and its manifest names; never as a USD asset in the asset source. If a bake step refuses, do what its message says (for example, check the named camera again) and repeat that step; the bake is not done until the sources are patched and `verify-bake` has run.
   `bridge.sh bake` only records the request; nothing is saved until the export and the snapshot have succeeded. When the user asks to bake and stop, take both before the stop.
5. When the user says stop or exit, stop the managed live session with `./local-agent/bridge.sh stop <scene>`, never with `pkill`, `killall` or a kill by name; without a bake, report that the live-only edits were discarded and source is unchanged. Until then, leave the simulator and bridge running when you return control; `bridge.sh stop` refuses a stop the user did not ask for while edits are unsaved. Baking does not imply stop.

The scene-edit record at the end of a reply is added from the helpers' output. Never write one yourself.

Opening a workflow is not permission to modify it. If the user asks only to open it, start the live session, report readiness, and wait for an explicit edit.

This coding model cannot inspect images itself. When a loaded skill requires a visual observation, capture the viewport or a declared camera into the active run directory with `live_scene_edit.py capture-viewport` or `capture-camera` and `--check "<bounded rubric>"`: it runs `local-agent/vlcheck.py` on the capture and keeps the verdict beside it as `<capture>.vlcheck.json`. For any other image, run `python3 local-agent/vlcheck.py --image <capture> --prompt <bounded-rubric>`.
Ask only about objects the image can show, one yes/no question over them; the camera that takes the picture is never in it, so do not ask whether it is visible. Name objects by how they look (a humanoid robot, an operating table), never by a prim or product name such as `G1`: the vision model does not know those names and looks for them as written text. Treat the returned verdict as visual evidence, not as a replacement for static checks or an affected dynamic rollout.
A `NO` is a finding to report, not a failed command. If the view was wrong, or the question asked for something the scene does not hold (walls or a room around a table on a bare floor), correct it and check once more; then report the verdict as it is and go on. `export-scene` needs a recorded check, not a `YES`.
If the configured VLM is unavailable, the record says deferred: report that visual validation is deferred instead of claiming that the scene looks correct, and never call a scene visually verified without a verdict.

Under the Local Agent, `export-scene` refuses a run directory without such a check. After a bake, reopen the scene once and run `live_scene_edit.py verify-bake` with `--check "<bounded rubric>"`, as `i4h-workflow-scene-edit` describes, before reporting that the baked scene matches the live one.

## Tasks, policies and run modes

When the user asks for a Task, a success condition or a run mode, change the owning sources as `i4h-workflow-scene-edit` describes, and:

- Name the scene's modules after the scene: its task configuration is `arena/i4h_arena/envcfg/<scene>.py`, imported as `i4h_arena.envcfg.<scene>`, and its assets are `arena/i4h_arena/assets/<scene>.py`. `isaaclab_arena` is the upstream package and holds none of this repository's scenes.
- Read `local-agent/references/arena-task-example.md` before you write the first Task or policy (a new file under `envcfg/` or `policies/` is refused until you have), and start from its files: a complete Task, walking policy, scene change and run modes for a G1 beside a table. Change its names, conditions and motion to what the user asked for.
- A rule-based mode runs the scene's own `PolicyBase` in `arena/i4h_arena/policies/`. `HoldPolicy` only holds the reset pose, so it never performs the behavior the user asked for.
- A mode with a policy server names a task listed in `TASKS` in its stack's `tasks/<stack>/i4h_tasks/<stack>/serve.py`. Add the task there with its manifest when you add the mode.
- An import error raised from a file you wrote is that file's mistake. Correct the import; do not run `./setup.sh` or copy packages into an environment for it.
- Before reporting, run `python3 scripts/run_tests.py --suite light` and repair what your change broke.

## Completion standard

Run every verification required by the loaded skill. Static lint, dry-run, and compilation checks are not substitutes for simulator validation when the request requires a real build or visual result. Repair failures in what you changed and rerun the relevant checks before reporting completion; a run that fails in the environment (display, driver, missing input) is reported as described under Run requests, not worked around. State exactly what ran, what passed, and what remains unavailable.

Do not manufacture a missing prerequisite with a different policy, an unattended interactive/teleop process, or a synthetic artifact. If a requested stage needs an input that does not exist and the loaded skill does not define a safe way to create it, report the missing input and the precise preceding stage that must produce it.

Before the final reply, re-read the loaded skill's `## Completion gate` and go through it item by item: give each item, or say in a few words why it does not apply (not requested, stage skipped, unavailable). If no skill was loaded, say so. Keep the reply brief otherwise, but never drop a gate item to keep it short.

After the final tool result, always return that user-facing outcome. Never end a turn on raw command output or an unfinished investigation.

## Execution authorization and evidence

Never run privileged repair commands without an explicit user grant. Report the exact proposed command and the failure first. The tool guard accepts only a nonsynthetic user message in this exact form, not a quote supplied by the model or a tool:

```text
I4H authorization: {"privileged_command":"<exact shell command>"}
```

A privileged grant is single use. Stage omissions need a separate user grant naming only the stages to omit:

```text
I4H authorization: {"skip_stages":["mimic","visualize"]}
```

Do not invent either grant or substitute an unrequested stage skip after a failure. Skip grants persist across resume and compaction; task procedures must be reloaded after compaction. Required stages still stop on failure. Preserve failed run artifacts and use a fresh run directory for each retry. Recursive deletion is refused by the tool guard. The maintained e2e runner writes stage outcomes, exit status and validation counts to `execution.json`; its recorded result supplies the final pipeline response. No executed validation means “validation not run”, not a fabricated count or success.
