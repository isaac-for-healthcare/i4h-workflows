# Changelog

All notable changes to Isaac for Healthcare Workflows are documented in this file.

Entries describe the repository layout at the time of each release. Links to removed layouts are pinned to the corresponding historical tag.

## [Unreleased]

- **`./run.sh robot-pd` starts on aarch64.** It applies the same ARM OpenMP setup as the other launchers (system `libgomp.so.1` preloaded, `glibc.rtld.optional_static_tls` tunable); before, Isaac Sim printed the "shared libraries must be loaded before others" warning and the tool exited 1 on DGX Spark and DGX Station.

## [0.10.0] - Workflows as IsaacLab-Arena Environments, Three-PSM Laparoscopy, Numerical Sim Catheters

- **New laparoscopic workflows.** `surgical_three_psm_chole` drives two Cadiere graspers and a diathermy hook on three dVRK PSM arms in life-size chole anatomy, from the keyboard or one or two MiniMou devices (#366, #429). `liver_reach_retract` reaches, grasps, retracts, holds and releases a pinned liver patch, with a rule-based reference and a minimal RL example (#292). Both run on i4h Numerical Sim with Newton; see the [laparoscopic guide](docs/workflows/laparoscopic-robotics.md).
- **Legacy laparoscopic workflows retired.** `surgical_lift_block`, `surgical_lift_needle`, `surgical_lift_needle_organs`, `surgical_reach_dual_psm`, `surgical_reach_psm` and `surgical_reach_star` are removed (#417).
- **Catheter navigation runs only on Numerical Sim.** Navigation, RL and replay use the Numerical Sim catheter, and the legacy catheter backend is retired (#322, #411). Each environment can hold its own patient (#291, #413), every patient's fluoroscopy renders in one batch (#415), and `endoluminal_aorta_fluoroscopy` exercises the static numerical aorta (#292). Entries below that mention legacy defaults describe intermediate states.
- **Catheter navigation throughput.** On one RTX PRO 6000 Blackwell, headless navigation with 256 × 256 fluoroscopy ran at 2,690 environment steps per second with 256 environments ([profiling report](docs/profiling/endoluminal_navigation/2026-12-16-rtx-pro-6000/README.md), #435).
- **Signed skills.** All 15 skills match their signatures. `i4h-workflow`, `i4h-workflow-dataset-replay`, `i4h-workflow-profile`, `i4h-workflow-setup` and `i4h-workflow-validate`, edited by #411 and #429, are re-signed for this release.
- **Stack.** Isaac Sim 6.2.0, Isaac Lab release/3.0.0, IsaacLab-Arena `67f5b19`, Newton 1.9.0 and Warp 1.19.0. Pins: physics `fbbf6cf`, sensor simulation `25ed548`, digital twin `d9b6e17`, asset build `7cf86a1` (the v0.9.0 catalog).

- **Profiling proposals say when a change alters what a workflow means.** `scripts/profile_proposal.py` builds the `I4H profiling proposal:` record and sets `alters_meaning` for a step cap, success rule, physics time step, decimation, solver iteration, policy camera input or HDF5 contract change (`scripts/profile_meaning_settings.json`). The Local Agent refuses a record that understates it and accepts such a change only with `"alters_meaning": true` in the authorization (NVBug 7185605).
- **Navigation profiling budget.** `scripts/nsys_step_table.py --budget scripts/navigation_step_budget.json` checks captured phase times against GPU-specific limits and reports missing or over-budget phases (NVBug 7203811).
- **Less host time per catheter navigation step.** The route rail's per-substep feed, about a hundred few-element torch kernels that were two thirds of the step's torch launches, is captured once as a CUDA graph and replayed, bit-for-bit equal to the eager path; with the feed log (`I4H_CATHETER_FEED`) on, or off CUDA, it stays eager.
  The scripted catheter sweep looks its command up on the device instead of selecting rows with masks, which removes 18 host synchronizations per control step.
  On a GB300 with one environment and patient twin s0011, on top of the other open optimization PRs, kernel launches per step drop from 1,730 to 415 and the demo's median step from 45.5 to 35.7 ms (0.73 to 0.93 of real time), and the benchmark's control loop from 48.8 to 35.2 ms at one environment, 183.9 to 172.2 ms at 16 and 583.4 to 569.9 ms at 64.
  A still C-arm no longer rewrites its pose every substep; each write ends in a Fabric update that synchronizes the device, so only an orbit, a reset or a set projection writes it. Recorded joint positions stay on the device until export, and the navigation target is copied to the device once rather than every step. The demo's host synchronizations drop from 31 to 23 per step and its median step from 35.7 to 33.1 ms (0.93 to 1.01 of real time); the benchmark's control loop, at 35.8, 171.9 and 569.4 ms for 1, 16 and 64 environments, is unchanged within noise.
- **Less host time in the fluoroscopy cine.** The cine look's two Gaussian blurs, twelve convolutions and their pads, replay as one CUDA graph per frame shape, bit-for-bit equal to the eager filters; off CUDA they stay eager. On a GB300 with one environment and patient twin s0011 the cine drops from 3.7 to 1.1 ms of host time per render; the step itself barely moves (median 33.1 to 32.0 ms) because the render's DRR and DSA kernels set its length.
- **Faster Numerical Sim navigation step.** Armless navigation solves the catheter rod with block cyclic reduction (`solve: cr`, one thread per row) instead of a one-thread-per-env Thomas sweep, and the physics pin brings a vessel-containment search split over 32 lanes per sample. Catheter diagnostics are computed only into a requested dataset, as the other observation recorder terms are; `--record` runs keep every field. On a GB300 with one environment and patient twin s0011, physics per control step drops from 174 to 44 ms and the demo `env.step` from 248 to 96 ms; over 120 control steps the catheter path stays within 12 µm of the Thomas solve.
  Free numerical navigation couples the catheter to the vessel wall over 16 iterations per substep instead of 32 (`contact_coupling_iterations`, overridable as `I4H_CATHETER_CONTACT_ITERATIONS`). Legacy navigation, including its mounted arm and current RL profiles, retains 32; the numerical arm retains eight. With one environment on s0011 and the previous 4/4/2 sweep/pass budget, the step drops from 69.5 to 50.0 ms with no particle outside the wall. Combined with the free numerical 1/1/1 budget, the measured step is 40.8 ms. Physics-owner sign-off and further anatomy qualification remain required.
  The C-arm orbit writes its Fabric pose once per control step instead of on every substep, and the route drive builds its axial twist axis on the device, so a navigation step makes 21.5 host syncs instead of 35.5; with one environment on s0011 the step drops from 69.7 to 57.1 ms.
  Fluoroscopy integrates every environment's catheter in one launch (`CatheterAttenuation.line_integral_batch`, sensor simulation pinned to 25ed548, the merge of i4h-sensor-simulation#106) instead of one launch and three uploads per environment.
  Fluoroscopy reuses a volume's last DRR march when every pose matches the previous frame, which is bit-identical because the patient and DSA volumes are fixed at build: with the C-arm held still (no orbit and no tip-follow pan) 16 environments drop from 151 to 22 ms of fluoroscopy per step.
  Each environment's projection is solved again only when its patient or C-arm pose changes, so a held C-arm solves it once instead of on every frame; the projections are the same objects the solve returned, so every frame is unchanged.
- **256x256 fluoroscopy for navigation RL.** RL profiles take `simulation.fluoro_resolution`, and both navigation profiles set it to 256. Native 256 frames change the image distribution compared with resized 1024 frames: ray sampling and overlay rasterization differ. Catheter annotations and guidance markers now scale with detector size, preserving the original 1024-pixel overlay. Native-256 training requires an SFT checkpoint retrained on native-256 demonstrations; collect and evaluate with `run.sh ... --fluoro-resolution 256`, or set the profile to 1024 for an existing 1024-trained checkpoint. Prior GB300 timing measurements dropped fluoroscopy from 129 to 17 ms at 16 environments and from 511 to 61 ms at 64; these establish performance, not policy equivalence or training quality.
  The RL simulator skips the DSA contrast march, which only the DSA and guidance views read; the policy's fluoroscopy image is bit-identical without it (`--no_fluoro_dsa` gives other runs the same). Both navigation profiles also set `simulation.fluoro_hardware_sampling: true`; collect and evaluate with `--fluoro-hardware-sampling` as well. On a GB300 at 256 px with patient twin s0011, the two together take fluoroscopy from 51.2 to 36.1 ms per step at 64 environments (step 108.8 to 93.9 ms) and from 14.1 to 11.1 ms at 16.
  The RL simulator also skips the catheter guidance strokes, which only the guidance views carry and which were rasterized on the host per environment (`--no_fluoro_guidance` gives other runs the same); the policy's image stays bit-identical. On the same GB300 setup, with physics fused cyclic reduction, the step drops from 75.4 to 51.4 ms at 64 environments and from 41.8 to 34.5 ms at 16.
- **Navigation solver selection and continuation.** Armless navigation defaults to Numerical Sim; mounted-arm navigation and current RL profiles retain legacy. Numerical arm runs require a shared patient twin and use eight constraint iterations with a vessel-aligned rod and the legacy 11 cm, 45° introducer pose. Reset uses the full native mount transform while preserving cart clearance. Numerical recordings require matching source, revision, configuration and anatomy for replay; legacy remains available for recordings that need to survive source updates. Shared `--nsys-range` profiling includes catheter, fluoroscopy and recording phases on both solvers.
  Free numerical navigation uses one vessel-wall sweep, one pre-sweep and one containment pass (`vessel_sweeps`, `vessel_pre_sweeps`, `containment_passes`, overridable as `I4H_CATHETER_VESSEL_SWEEPS`, `I4H_CATHETER_VESSEL_PRE_SWEEPS`, `I4H_CATHETER_CONTAINMENT_PASSES`). Mounted numerical navigation retains 4/4/2 with eight contact coupling iterations. On the measured free-catheter s0011 case, one environment drops from 69.5 to 58.4 ms with no particle outside the wall; the tip stays within about 1 mm of the previous path, and its snaps under rotation land one or two steps later. Other anatomies and reduced mounted-arm budgets still require qualification and physics-owner sign-off.

- **Arena compatibility update.** The simulator pins Arena `67f5b19`, with its separated embodiment and policy packages and episode results in place of the retired metrics API. Existing success terminations and unscored recording semantics are preserved. The G1 embodiments declare their registry keys and the simulator’s GR00T client selects the upstream WBC adapter while preserving its joint mapping. The isolated GR00T N1.6 service retains its Arena pin. GPU recording verification runs in the `common` environment, including when the driver Python lacks HDF5 dependencies.

- **Every workflow runs as an IsaacLab-Arena environment.** Each i4h scene is an Arena external environment (`i4h_arena.environments:<Scene>`). Rule-based controllers and policy clients are Arena policies run by Arena's policy runner; teleoperation uses Isaac Lab's `record_demos.py` with i4h devices, and replay uses Isaac Lab's `replay_demos.py`. Each policy stack serves its checkpoints with its own server (`python -m i4h_tasks.<stack>.serve`).
- **The i4h workflow runtime is removed.** The workflow engine and task graphs, the workflow modules, the in-process task packages, the runner and recorder, and the Zenoh bus are gone. Recordings use Isaac Lab's recorder and HDF5 format.
- **`run.sh` and `stop.sh` are thin launchers.** `run.sh <workflow> --rule-based | --policy | --teleop | --replay` runs the mode's Arena or Isaac Lab command, as declared in `workflows/<specialty>/<workflow>.yaml`, starting and stopping a policy server where the mode needs one; `run.sh show` prints the commands. Options with no Arena or Isaac Lab equivalent, such as `--attempts`, `--record-failures` and `--prompt`, and the `lint` subcommand are rejected with what replaces them. Closing a run's window ends it.
- **QA fixes for the launchers.** A relative `--run-dir` (and `--checkpoint`, `--output-dir`) means the directory the user typed it in for `run.sh`, `train.sh` and `scripts/e2e/run.sh` alike (NVBug 7035808). `train.sh rl` no longer records credential variables such as `I4H_AGENT_API_KEY` in `run.json` (NVBug 7028691). `scripts/e2e/run.sh` names the option that lacks its value and refuses a second workflow instead of replacing the first (NVBug 7035741). `i4h-tasks-gr00t-n15-train --dry-run` validates the configuration and downloads nothing (NVBug 7035864). `scripts/run_tests.py` preloads the system OpenMP library on aarch64 so the arena suite collects (NVBug 7067736).
  Recordings (run.json and HDF5 env_args) and the run's metrics/ files record the requested `--presets` and the physics backend the environment was built with (`physics_preset`, `physics_backend`), and every run logs `[i4h] physics backend: ...` (NVBug 7035867).
  `local-agent/run.sh start` probes the model at least once however short `I4H_AGENT_STARTUP_TIMEOUT` is, and its last wait ends at the deadline instead of a full 10 s poll, so the light suite's start-timeout test no longer depends on a second boundary; the port-lease test waits for its child to exec before taking the lease again (NVBug 7209804).
  A headless `--replay` no longer prints a Traceback from Isaac Lab's keyboard device: `replay_demos.py` checks for a Kit window before it builds the pause/resume keyboard, instead of catching the constructor's error and leaving a half-built device whose `__del__` raised `AttributeError: 'Se3Keyboard' object has no attribute '_input'` (NVBug 7220934).
  `scripts/run_tests.py` stops a timed-out suite command and every process it started, so a piped run such as `run_tests.py --suite light | tee log` returns, and the log names the test that hung (NVBug 7173559; the coarse-clock test that hung is fixed by #328).
  Under the Local Agent, commands see the vision key only as `I4H_AGENT_VL_API_KEY_FILE`, a private file that lasts for the run, and neither key is left in the environment of OpenCode or its tmux server, so echo, env and `tmux show-environment` no longer print it; a key file you export yourself is used as is, and `run.sh agent` stops if it cannot read it (NVBug 7074720).
  `tools/annotator/scripts/vllm.sh` and `local-agent/run.sh start` create the Hugging Face cache and run the model container as the calling user, so the cache stays user-owned; a cache an earlier root container left unwritable falls back to the old behaviour with a repair command (NVBug 7035666).
  A supplied `--checkpoint` whose cameras or state/action groups do not match the task is refused before its weights load, and a served chunk of the wrong action width is refused before it reaches the robot (NVBug 7048344).
- **The Local Agent's BF16 model server leaves a large GPU to the skills.** The default `nemotron-3.5-lightning` profile still reserves 85% of its GPU, but at most 82 GiB (`I4H_AGENT_GPU_MEM_CAP_GIB`), as nvidia-smi reports the GPU's size. On a 96 GB GPU nothing changes; on a DGX Station's GB300 the server takes about 80 GiB instead of 216 GiB of the GPU it shares with the skills. An `I4H_AGENT_GPU_UTIL` you set is used as is, and `run.sh start` logs a lowered fraction (NVBug 7079723).
- **Local Agent sessions compact before they overflow.** The OpenCode config sets `limit.input` and a `compaction.reserved` margin (`I4H_AGENT_COMPACTION_RESERVED`, default 32768 tokens), so long `--continue` chains summarise at about 80% of the model window instead of sending a request SGLang rejects (NVBug 7176732).
- **A live scene edit stays live until the user asks to bake.** Under the Local Agent, while a `bridge.sh` live session is open, the shell refuses `live_scene_edit.py export-scene` and `authoring_info.py snapshot` until `./local-agent/bridge.sh bake <scene> "<request>"` records a quote of the user asking to bake, save or persist (kept as `bake_request.txt` in the run directory).
  The model writes that quote and the shell cannot see the user's messages, so this checks the model's own claim with keywords (refusing a negated one such as "don't save yet"), not the user's consent, and source edits made with OpenCode's edit tool are not intercepted. A record covers one bake: a successful snapshot step uses it up (a failed export or snapshot leaves it for the retry, and the snapshot refuses an export older than the last live edit, so an earlier bake's file cannot stand in for a refused export), so an edit asked for after a bake needs a new request; `bridge.sh start` and `stop` clear it.
  The shell also refuses `pkill` and `killall` (also behind `timeout`, `sudo` and similar wrappers) and `kill` fed by `pgrep`/`pidof` through a pipe, pointing to `bridge.sh stop`, `stop.sh` and `kill <pid>`. `AGENTS.md`, the Local Agent guidance and the create and scene-edit skills now make baking conditional on that request (NVBug 7083316).
- **Scene-edit verification is done by the tools the agent calls.** `live_scene_edit.py capture-camera` and `capture-viewport` take `--check "<rubric>"`, which runs `local-agent/vlcheck.py` on the capture and records the verdict, or that visual validation is deferred, as `<capture>.vlcheck.json`; under the Local Agent `export-scene` refuses unless the bridge run directory holds one made after the last live edit.
  New `live_scene_edit.py verify-bake --workflow <scene> --snapshot <run-dir>/live_scene.json` compares the scene reopened after a bake with the live snapshot (transforms, scale, camera optics) and writes `verify_bake.json` (it matches prims by their path under the environment root, so a bake keeps live prim paths); `bridge.sh stop` after a bake and every later `bridge.sh start` name that command until it has finished for the scene's newest bake: while its report is missing, unreadable, or has visual checks still `pending` because a `--check` run stopped while capturing. The scene-edit skill and Local Agent guidance use these instead of a manual inspect-and-capture sequence (NVBug 7184853).
  `export-scene` records the cameras a known asset's preset attaches, such as the G1's `head` camera, with their prim and optics, and writes nothing when one is missing, has optics other than its preset's (Kit recreates a removed camera that a viewport or sensor still uses with USD's defaults), or, under the Local Agent, has no `capture-camera --check` since the last edit.
  `verify-bake` looks for each one only under the registered embodiment in the reopened scene and reports a missing or changed one. `verify-bake --check "<rubric>"` also captures each declared camera in the reopened scene and runs `vlcheck.py` on it beside the newest live capture of that camera, recording each verdict (or deferred, no live capture, capture failed, or a stale live capture) in `verify_bake.json`, which it writes before capturing; `capture-camera --check` records which camera it captured for that pairing (NVBug 7184853).
- **The Local Agent loads a skill before it works.** `run.sh agent` registers an OpenCode plugin, `local-agent/opencode-plugin/skill-gate.js`, that refuses shell, read, search, edit, write and subagent calls until the session has loaded a skill from the routing table in `agent-guidance.md` (a wrong skill name, or a skill of the user's own OpenCode setup, does not count); the refusal reaches the model as the tool's error and lists the routing table. One load covers the session until OpenCode compacts it, so a `--continue` chain does not reload a skill on every prompt. Subagent sessions and the exact request `Stop all` pass, and `I4H_AGENT_SKILL_GATE=0` leaves the plugin out (NVBug 7184853).
- **A Local Agent bake keeps every prim and survives a new room camera.** Under the Local Agent, `live_scene_edit.py` refuses to add an asset, USD, cube or camera outside `/World/envs/env_0/` (`export-scene` reads only the environment root, so such a prim was dropped at bake without a word) and names the path to use.
  Adding a camera from the viewport no longer voids an earlier check of an attached camera, such as the G1 head camera: it still needs a visual check of its own, but only edits that change what a camera shows (assets, primitives, transforms, scale, removals) make an attached camera's check stale, in `export-scene` and in `verify-bake` (the snapshot records `last_content_edit_ns`). The agent guidance says the agent itself patches the sources and runs `verify-bake` in the bake turn (NVBug 7184853).
  For a scene without declared cameras, `verify-bake --check` restores the checked live viewport's pose, lens and resolution before capturing the reopened scene; stale images, failed captures and deferred or mismatched verdicts remain unverified.
- **Profiles report time per step, not per range instance.** New `scripts/nsys_step_table.py <run-dir> [--compare <run-dir>]` reads a capture's `nsys stats` CSVs (running the export first when only `profile.nsys-rep` is there) and prints each phase's milliseconds per captured `:env.step`, its share of the step, `env.step` without `record`, and GPU-projected time, with the workflow, mode, warmup and captured step count; it writes `nsys/step_table.json`, exits 3 when fewer than 20 steps were captured, and `--compare` gives the before-and-after change against each phase's spread, nested ranges such as `fluoroscopy.drr` included. The profile skill quotes it instead of dividing by hand (NVBug 7184853).
- **Agents check their final reply against the skill's completion gate.** The Local Agent guidance and `AGENTS.md` say to go through the loaded skill's `## Completion gate` item by item before the final reply, giving each item or why it does not apply, and each skill's gate starts with that check; the guidance no longer asks for a "concise" outcome (NVBug 7074730).
- **NOTICE.txt lists only components the release uses.** Removed entries for components that no lockfile, Docker apt list or third_party/setup.sh installs or fetches, and listed each component once; a CPU test keeps it that way (NVBug 7035559).
- **GR00T N1.5 and N1.6 load onto DGX Station's GPU directly.** On an aarch64 host with a discrete GPU, such as DGX Station's GB300, the N1.5 and N1.6 policy servers read the checkpoint's shards straight into GPU memory in bfloat16 (N1.6 also builds the model there), instead of loading it on the CPU and moving it tensor by tensor with `model.to()`, which took 25-126 s per start there. The new `third_party/gr00t_n15_load_on_device.patch` and `gr00t_n16_load_on_device.patch` do this.
  `I4H_GR00T_LOAD_ON_DEVICE=1` or `0` chooses the load on any host, and any other value stops the server (see TROUBLESHOOTING). On x86 the two loads return bitwise-identical actions for the Trocar, scissors and tray checkpoints. x86 and the integrated GPUs (DGX Spark, Thor) keep the stock load by default; the N1.6 GPU load keeps about 2 GiB more GPU memory reserved (NVBug 7083331).
- **QA fixes for the trainers.** `--num-gpus 1` trains on one GPU on a multi-GPU host (NVBug 7049367). The GR00T N1.7 trainer pins GPU 0. The openpi PI0 trainer pins the first `--num-gpus` GPUs unless CUDA_VISIBLE_DEVICES is set, and rejects a batch size that the GPUs do not divide before it starts. PI0 no longer data-parallels over every GPU by default, and it no longer reserves memory on the others. To train on more GPUs, pass `--num-gpus N`, or set `CUDA_VISIBLE_DEVICES=0,1` with `--num-gpus 1` to keep the earlier data-parallel layout.
  On a GPU that shares the host's memory, such as DGX Spark's GB10, the PI0 trainer allocates on demand and runs in a low-memory mode: no EMA weights, and checkpoints that hold only the inference params and norm stats, which no later run can resume. A run whose output directory holds such a checkpoint, and a low-memory run whose output directory holds any checkpoint, stops at the start and asks for `--overwrite`. The full save had copied the whole train state into the same memory and was OOM-killed. `--low-memory`/`--no-low-memory` or `I4H_PI0_LOW_MEMORY=1`/`0` overrides it (NVBug 7010646).
- **QA fixes for the laparoscopic workflows.** `surgical_reach_star` reaches its target under `--presets newton` again: the STAR arm gets MuJoCo gravity compensation and 0.03 kg m^2 of joint armature under Newton only (NVBug 7192060).
  The lift policy logs which phase stalls: a phase still short of its goal 1 s after its schedule (with its error and tolerance), an object that did not settle, and a lift that leaves the object behind. `surgical_lift_needle --rule-based` lifts the needle under `--presets newton` again (10 of 10 seeds, from 0 of 10): MuJoCo's soft contacts let the jaws press up to 1.2 mm into the 0.13 g needle's 1.65 mm wire, so it slipped out as the tool rose. Under Newton the needle's contacts now take MuJoCo's stiffest stable time constant, two solver steps, and the needle closes to the scene's own 0.09 rad instead of fully, as under PhysX (NVBug 7192053).
  The rule-based lift waits at most 1 s, not 2 s, for its object to settle, so its longest schedule is 4.5 s (was 5.5 s) and fits the lift scenes' 5 s time-out: an object that never counted as settled was snapshotted too late to be lifted, and the episode ended at step 250 with no success and no drop.
  It also counts an object that has stayed within 1 mm for 0.2 s as settled, so contact jitter or a wrong velocity reading that keeps the measured speed above 1 cm/s no longer holds up the grasp. An object at rest when the arm's 0.5 s hold ends is located on the same step as before, as the needle was in every one of seeds 0 to 19 on x86 with PhysX and with Newton. An object that settles 1.0 to 1.8 s into the wait, and still moves more than 1 mm per 0.2 s at 1.0 s, is now approached while it still moves.
  On DGX Spark with PhysX the default needle lift (seed 42) still failed at v0.10.0-rc3, while seeds 0 to 19 lifted it 20 of 20 times. Its ending (250 steps, no success, no drop) fits a needle that never settled within the 2 s wait, a phase that never arrived within its tolerance, or a grasp that did not hold; the `lift:` warnings tell them apart. This change has not been run on a GB10 (NVBug 7192053).
  `surgical_lift_needle --rule-based` lifts the needle on DGX Spark with PhysX at the default seed 42 (NVBug 7233927, split from NVBug 7192053). At v0.10.0-rc4 it still failed there: the jaws closed on the needle on schedule and lifted it 28 mm, then it fell out of them. The jaws hold the needle by an overlap of about 0.1 mm at their tips, and PhysX resolved that overlap by moving the 0.13 g needle at up to 1 m/s, 5 mm per solver step, so the needle rattled between the jaw pads instead of resting in them, on every host. The needle and the organ-bed needle now allow that correction 0.1 m/s (`NEEDLE_MAX_DEPENETRATION_VELOCITY` in `arena/i4h_arena/assets/_surgical.py`); the block keeps 1 m/s.
  With it, at v0.10.0-rc4 with PhysX, the needle lifts on DGX Spark for seeds 0 to 9 and 42 (11 of 11; 10 of 11 before) and in the default windowed run, on DGX Station GB300 for seeds 0 to 19 and 42 (21 of 21, as before) and on x86 (L40S and A40) for seeds 0 to 9 and 42 (11 of 11 each, as before), at rest between the pads within 0.1 s of the lift's start in every run. The organ-bed needle lifts for seeds 0 to 19 20 of 20 times on DGX Station (19 of 20 before) and on an x86 L40S (20 of 20 before too, with the needle still moving 0.2 s into the lift in 13 runs before and 4 after). The block lift and the needle lift under `--presets newton` are unchanged.
- **QA fixes for DGX Station, DGX Spark and multi-GPU hosts.** `run.sh --device cuda:N` with N other than 0 keeps Isaac Sim's renderer on that GPU (`--/renderer/multiGpu/enabled=false` and `activeCudaGpus=N`, as Isaac Lab does for a distributed rank), which is intended to stop a windowed camera policy run on a second GPU from stalling after its first action chunk (best estimate; not yet verified on a multi-GPU host); the default device and `cuda:0` launch Kit as before (NVBug 7044031).
  On aarch64, a rule-based, policy or idle run whose simulator crashes with exit code 139 in Kit's graphics startup, before Arena has loaded the workflow's environment, is started once more with a message; this is an intermittent NVIDIA driver crash on DGX Station and DGX Spark that TROUBLESHOOTING now describes. `I4H_KIT_STARTUP_GUARD=0` or `1` turns the restart off or on (NVBug 7049218).
  On aarch64, a simulator that stays at two threads or fewer for 180 s (`I4H_KIT_STARTUP_TIMEOUT_S`) while Kit starts, the Kit plugin startup deadlock seen on DGX Spark, is stopped and started once more; a second stuck start exits 124 instead of waiting forever. Once Kit has started (the workflow's environment has loaded, or the simulator has run more than eight threads), the run is no longer watched (NVBug 7042290).
  On aarch64, the G1 whole-body controller's two ONNX Runtime sessions use 4 threads each (`I4H_ORT_INTRA_OP_THREADS`, read by the new `isaaclab_arena_wbc_onnx_threads.patch`) instead of one per core, 72 on a DGX Station, where `locomanip_push_cart --policy` stepped about 3x slower than on x86 (NVBug 7198525; best estimate, not yet measured on a DGX Station).
  The laparoscopic guide says that a rule-based lift's outcome for a seed differs across GPU architectures, and gives the needle and block rates QA measured over seeds 0 to 19 before the move to Arena's policy runner as a guide, since the rates on the current runner are not yet measured; TROUBLESHOOTING says so too (NVBug 7089506).
  TROUBLESHOOTING gives CUDA and Vulkan fluoroscopy frame times per platform instead of one "roughly twice": about 2x on x86 with a discrete GPU, about 1.2x on DGX Station and 1.05x on DGX Spark. It also says to compare devices per rendered frame rather than per NVTX range (NVBug 7202940).
  `i4h-dataset convert` names LeRobot's PyAV decoder where torchcodec is not installed (aarch64), so it no longer logs LeRobot's torchcodec fallback warning, which made the dataset tests fail on DGX Station and Spark (checked on x86 with torchcodec hidden, not yet on aarch64); x86 keeps LeRobot's choice (NVBug 7211436).
  `i4h-dataset convert --video-codec hevc` runs x265 without thread pools (`pools=none:frame-threads=4`) on aarch64 hosts with more than 64 CPUs or a NUMA node without CPUs, such as DGX Station, where the x265 in PyAV's wheel could create a pool of a garbage size and hang; `I4H_X265_PARAMS` overrides the settings, and other hosts and codecs encode as before (NVBug 7067129).
- **`i4h-dataset convert --repo-id` is recorded.** The id is stored as `repo_id` in `meta/info.json` and shown by `viz.sh`. A bare name becomes `local/<name>`, ids that are not `<namespace>/<name>` are rejected as a usage error, and conversions without `--repo-id` record the id viz.sh already showed. `viz.sh` serves a dataset directory with `--root` (new `--dry-run`, `root:` line) and no longer creates a `<parent>/local/<name>` symlink or exports `HF_LEROBOT_HOME`. Trainers still locate datasets by path; the converter warns when the id differs from it (NVBug 7067136).
- **`stop.sh` stops exactly what this checkout started.** Pid files under `.run/pids.d/` now record each process with its start time (`launcher <pid> <start>`, `group <pgid> <start>`), and `stop.sh` skips, with a message, any entry whose PID now belongs to another process; a pid file from before this format is reported with a kill hint, not stopped. `./train.sh rl` runs are recorded as `rl-<workflow>` and stopped by `./stop.sh rl-<workflow>` or `./stop.sh all`; Ctrl+C on a trainer now escalates SIGINT, SIGTERM and SIGKILL as `run.sh` does. The e2e driver's visualizer is recorded under the workflow's name (`viz.sh --track`), and the driver prints its stop command (NVBug 7035709).
- **`assemble_trocar` succeeds at placement.** The `g1_trocar` scene scores Rheo's stage 4, the test `nvidia/GR00T-N1.5-RL-Rheo-AssembleTrocar` was RL-trained and evaluated on: both trocars in the placement zone after the insertion stage. Placement no longer requires the pair to still be assembled, and the release stage (hands back near their reset pose) is removed. Policy and RL episodes now end at placement, and the checkpoint completes about three quarters of its episodes instead of half.
- **Fluoroscopy frame time is printed.** Each patient-CT fluoroscopy renderer prints `[fluoroscopy] frame time on <device>: X ms per frame (max Y ms) over N frames ...` when the simulation stops, and every 500 frames during long runs, leaving out its first 10 frames. The endoluminal guide states the measured CUDA and Vulkan frame times (Vulkan about 4 times CUDA on an RTX PRO 6000 Blackwell Workstation Edition) and how closely the two devices' attenuation frames agree along the same catheter path (per-frame mean absolute difference at most 1e-4, largest pixel at most 1e-3), with a command that checks a pair of recordings (NVBug 7048557).
- **Less host work per fluoroscopy frame.** The guidance overlays are rasterized on the host into small palette-index layers, uploaded once and composited on the GPU, instead of reading three full frames back (four when the catheter is an annotation) and uploading two or four; the frames are bit-identical. The fluoroscopy sensor reads its environment mask to the host once per update and indexes its outputs from it, so the renderer, cine and output writes no longer synchronize on it.
  The torch work in the frame no longer synchronizes after the mask read, so on a CUDA simulation device most of the queued work is no longer charged to `fluoroscopy.display` but to a new `fluoroscopy.wait` range around the end-of-frame synchronize (a CUDA timeline shows no CUDA synchronize or blocking-copy call in Slang's dispatches, though `fluoroscopy.dsa` still takes about 3 ms of host time that is not yet explained); the overlays are rasterized right after the patient projection is queued (`fluoroscopy.overlays`) and composited at the end (`fluoroscopy.composite`).
  The DSA gamma is uploaded only when it changes, the cine's blur kernels are built once per device instead of twice per blur, which had made eight blocking host copies per frame, and the vessel-tint percentile takes one `topk` instead of two `kthvalue` passes (same values; 0.14 ms instead of 5.9 ms per 1024 px frame on CUDA).
  On an RTX PRO 6000 Blackwell Workstation Edition, a 1-environment navigation demo now takes 10.5 ms per frame on CUDA (21.5 ms before) and 42.7 ms on Vulkan (50.2 ms before), medians of three runs.
  New `--fluoro-hardware-sampling` (`FluoroscopySensorCfg.hardware_sampling`) marches the patient CT with hardware texture filtering; on that GPU it takes the navigation demo to 5.6 ms per frame on CUDA and 36.3 ms on Vulkan, but it is off by default because it changes pixels by more than CUDA and Vulkan differ. Navigation recordings and their `run.json` store it as `fluoro_hardware_sampling` (absent means software), appending with the other setting is refused, and `--replay` renders with the recorded setting (NVBug 7202940).
- **Endoluminal replays check their tip path.** `./run.sh endoluminal_navigation --replay` (and `endoluminal_navigation_arm`) samples the catheter tip before every replayed step, prints `[replay] demo_<N>: tip deviates at most <D> mm from diagnostics/tip_world_m ...` per episode against the 0.1 mm replay tolerance, and saves the replayed paths to `replay_tip_world_m.npz` in the run directory. The endoluminal guide states that replay is not bit-exact and that scripted recordings stay within 0.1 mm on the same checkout, twin and host; 18 replays of both scenes and solvers on an RTX PRO 6000 Blackwell Workstation Edition stayed within 0.037 mm. `DESIGN.md`'s replay row says the same (NVBug 7048574).
- **Mounted-arm legacy replays start from the settled catheter.** Since the settled episode start, `./run.sh endoluminal_navigation_arm --replay` of the workflow's own `--mode demo --record` recording printed `tip deviates at most 7.57 mm ... OUTSIDE the 0.1 mm replay tolerance`. Isaac Lab's `reset_to` writes the recorded arm state after the reset has restored the settled start, the write queues Newton's solver reset for that world, and the reset put the catheter back on its unsettled seed.
  `LegacyNavigationEnv.reset_to` now restores the settled start again after that write and gives the arm back the joint targets it settled with, in place of the recorded joint velocity Isaac Lab leaves as a velocity target. Measured at v0.10.0-rc4 with this change, the replayed catheter is bit-exact (0.0000 mm) on an L40S, a DGX Station and a DGX Spark; the arm's joints, up to 1.2 rad off before, are bit-exact on the L40S and within 0.004 rad on the DGX Station and the DGX Spark. Armless and numerical replays are unchanged (NVBug 7048574).
- **The liver-scan VLM judge counts how long the probe touches the phantom.** A scene's `annotate` block may name a `state` that must hold for much of the attempt and a `min_fraction`; `tools/annotator` (`--state`, `--min-fraction`, `--state-samples`) asks the model a yes/no question about it at 8 evenly spaced instants from the first frame to the last, each shown from every camera enlarged by a whole factor to at least 448 px on the shorter side (twice `panda_phantom`'s 224 px cameras), and fails an attempt where it holds at fewer than that fraction before asking the whole-attempt question.
  `panda_phantom` declares probe touchdown at 0.6, so `ultrasound_liver_scan` attempts that never or only just touch down are no longer graded SUCCESS; scenes without a `state` are graded as before, and `--write` adds `vlm_success_state_fraction` (NVBug 7066075).
  `i4h-annotator --scene <scene or workflow>` grades with the scene manifest's `annotate` block (criterion, cameras, judge, frames, state and min_fraction), any grading flag given as well overriding its field; the block's `min_fraction` applies to a `--state` given as well unless `--min-fraction` is, and `--state ''` grades without the count, so a direct call such as `--scene ultrasound_liver_scan` applies the touchdown count too; `./run.sh show` prints the block and that command for a scene that declares one (NVBug 7066075).
- **No tablecloth USD thread limit.** The tablecloth workflows no longer declare `PXR_WORK_THREAD_LIMIT=1`, which Isaac Sim 6.2 replaces when Kit starts; their guide says why no limit is needed (NVBug 7187297).
- **A non-finite endoluminal action is refused at its step.** The catheter, arm-driven catheter and C-arm orbit action terms raise before the physics step on a NaN or infinite action, naming the episode step, the environment and the action, so a replay, policy or device run stops where the bad command entered instead of later in the rod solver (NVBug 7203589).
- **The Endoluminal Solver panel no longer logs a Traceback when the scene closes.** A windowed numerical navigation run, the armless default, ended with `[Error] [i4h_arena.ui.live] sensor window refresh failed; the panel stops updating` and the Traceback of `RuntimeError: Physics binding invalidated by stop, hard rebuild, failure or close; bind again`: Kit kept refreshing the panel after the environment had closed its solver binding. The panel now reads the solver only while it is bound and keeps its last readout through a stop, a rebuild or a close; **Apply and reset** on a solver that is not running reports that instead of raising.
- **A blank scene ends at its step budget.** A scene built without a task, such as a fresh `create_blank_environment.py` scaffold, gets Isaac Lab's `time_out` termination, so `./run.sh my_workflow --rule-based --episodes 1` ends after the scene's `max_steps` and reports `1 episode(s) ran; the scene has no success term` instead of running until killed; scenes whose task declares any termination term, including liver_reach_retract's own deadline, are unchanged (NVBug 7210253).
- **Tablecloth teleoperation saves accepted demonstrations.** The tablecloth scenes have no success term, so `record_demos.py` could never export a demonstration. `./setup.sh` now installs `third_party/isaaclab_teleop_accept.patch`, which binds `A` in the Kit window to save the current demonstration as successful, count it and reset the scene; it is ignored in scenes with a success term, while paused, with `--no_record` and on the step the episode times out (that episode resets unsaved), and the start-up warning about the missing success term now points at `A`. Rerunning `./setup.sh` recognises the recording patch underneath it (NVBug 7185735).
- **The rule-based liver scan finishes its sweep.** `ProbeSweepPolicy` moves on from a contact or sweep waypoint the pressed probe stops short of after a 0.4 s settle budget (the last waypoint is exempt and still waits for the probe to arrive), and eases its press by up to 4 cm while friction holds the probe more than 4 cm behind its sweep, so the probe slides again. Phantom poses where the probe stuck mid-sweep, and so timed out short of the 10 cm scan, now succeed (NVBug 7083324).
- **Patient twins whose centerline is in pieces build and run.** The patient twin pin is `a01431d`, which adds `--allow-disconnected-centerline` to the builder. The endoluminal guide builds the training subjects `s0058`, `s0223` and `s0250` with it and gives their centerline piece counts (`s0058` has two pieces, 66.4 mm apart). The legacy solver already builds the vessel wall from the piece the catheter route runs through (#346); the numerical solver now does the same without stitching (legacy first stitches pieces up to 30 mm apart), instead of seeding the unreachable piece with no arc length from the root, and its WARNING gives the nodes left out and the gap (NVBug 7198901).
- **Skill signature drift is reported.** `scripts/check_skill_signatures.py` compares each skill's files with the digests in its `skill.oms.sig` and lists changed, removed and unsigned files and skills without `skill.oms.sig` or `BENCHMARK.md`; `--all` exits 1 on any drift. TESTING.md says how to check and verify signatures and how skills are re-signed (NVBug 7079852).
- **Release documentation (NVBug 7035531).**
  - The README Python badge and Requirements give the per-environment range, 3.11 or 3.12.
  - This file has the 0.9.0, 0.8.0 and 0.7.1 entries.
  - CONTRIBUTING.md has a Releasing checklist: the final-release PR renames `[Unreleased]` to the version, with its pins. `tests/test_release_docs.py` fails when the newest heading and its `RELEASED` list disagree, and on a checkout of a final `vX.Y.Z` tag that has no `[X.Y.Z]` entry. Release candidates keep `[Unreleased]`.
  - TROUBLESHOOTING's CUDA Toolkit note points to the Isaac Sim driver floor.
  - The Local Agent requirements state each profile's GPU and how DGX hosts are picked.
  - Isaac Sim 6.2.0 (#292) with driver 595.99.02 or newer (#324) is the current stack.
- **Supported arm64 policy targets are documented.** The Docker guide and README say the arm64 image targets policy serving on DGX Spark, DGX Station and Jetson AGX Thor (JetPack 7), with GR00T N1.5 the stack tested on Thor, and not Jetson or IGX Orin (JetPack 6.x, IGX OS 1.x, integrated or discrete GPU), where the GR00T stacks need a CUDA 13 driver and their flash-attn and PI0's PyTorch and JAX builds have no Orin kernels; serve the policy from a supported host instead (NVBug 7084040).
- **QA fixes for setup, tests and documentation.** `./setup.sh clean` reads its keep-list from the `!` lines of `third_party/.gitignore`, so it keeps the tracked `third_party/LICENSE.setup` that `NOTICE.txt` points to (NVBug 7208349).
  `run_tests.py --coverage` measures `tasks/gr00t_n17`, whose tests the light suite runs, and a CPU test checks that every task and tool package a suite tests is in `.coveragerc` (NVBug 7208955).
  The `viz.sh` newest-dataset test dates the dataset directories it compares, so it no longer fails when two directories get the same mtime on a coarse-clock filesystem (NVBug 7211438).
  The endoluminal guide gives the GR00T N1.7 catheter fine-tune's measured step time and GPU memory on an RTX PRO 6000 Blackwell (0.325 s per step, about 39 GB, measured with one dataset on the v0.9.0 code), so a return of the slow patch-embed path can be spotted (NVBug 7048504).
  The endoluminal guide documents that catheter navigation is post-trained from the GR00T N1.7 base model, not GR00T-H, and that no catheter-navigation SFT checkpoint is published. GR00T-H weights are published as `nvidia/GR00T-H-N1.7`; an earlier version of this note said they were not (NVBug 7203814).
  `./setup.sh` now applies `third_party/gr00t_n17_gr00t_h_base.patch` to the pinned Isaac-GR00T N1.7, so `i4h-tasks-gr00t-n17-train --base-model nvidia/GR00T-H-N1.7` accepts that checkpoint as an experimental base (a 200-step smoke fine-tune and one closed-loop episode ran on x86; no trained catheter checkpoint). The patch ports GR00T-H's per-embodiment state-dropout buffer and its aspect-preserving image resize, and drops the 22 pretrained embodiment configs in GR00T-H's processor that this version cannot read, keeping the catheter's. The light suite runs its CPU tests in the GR00T N1.7 environment when `third_party/Isaac-GR00T-1.7` is checked out. The guide documents the option as experimental; the default base is unchanged, and the GR00T-H deliverable itself remains open (NVBug 7203814).
  `tools/cosmos/scripts/serve.sh` documents the transfer request its service accepts for a clip from `i4h-cosmos export` (endpoint, control hints, frame count, the resize back to the camera's size that import needs, and the GPU caveat), with links to the upstream vLLM-Omni recipes pinned to a revision; `DESIGN.md` points to it (NVBug 7067142).
- **Documentation moved.** Each specialty's workflows, environments, and commands are in `docs/workflows/<specialty>.md`.
- **Authoring tools run on their own.** `local-agent/bridge.sh` opens a scene for live editing with `run.sh --live` and its timeline paused, `arena/scripts/robot_pd_tune.py` runs as an Isaac Lab script, and `scripts/create_blank_environment.py <scene> --specialty <specialty>` creates a scene that is an Arena environment by name, with its workflow declaration.

See the [v0.10.0 release notes](https://github.com/isaac-for-healthcare/i4h-workflows/releases/tag/v0.10.0) for the full list of changes.

## [0.9.0] - Arm-mounted Endoluminal Navigation, Tablecloth XR, Public Physics

- **Arm-mounted endoluminal navigation.** New `endoluminal_navigation_arm` workflow, which carries the catheter on a Franka Panda flange.
- **GR00T N1.7 for the endoluminal workflows.** Both endoluminal workflows have a `policy_n17` mode, and RLinf post-trains GR00T N1.7 with PPO.
- **Tablecloth XR workflows restored.** The G1 and H2 tablecloth XR workflows are back (#243).
- **Signed skills.** The i4h workflow skills are published as signed artifacts (#240, #246, #247).
- **Public physics.** Setup fetches the physics simulation from the public repository. Pins: physics `5005619`, sensor simulation `5d6ba85`, digital twin `6b6470c`, asset build `7cf86a1`.
- **Per-run pid tracking.** Each run records its backends in its own pid file (#277).
- **CUDA Toolkit troubleshooting.** The CUDA Toolkit needed for CUDA fluoroscopy is documented, and Slang's CUDA device is checked before Kit starts (#263).
- **QA fixes.** Replay, rule-based, PI0, GR00T N1.7, Newton grasp, DSA and episode-termination fixes (#265, #272, #275, #281-#283).
- **Stack.** Still Isaac Sim 6.0.1 with driver 580.95.05.

See the [v0.9.0 release notes](https://github.com/isaac-for-healthcare/i4h-workflows/releases/tag/v0.9.0) for the full list of changes.

## [0.8.0] - Unified Workflow Runtime on Isaac Sim 6

- **Runtime rewrite.** One Scene, Task, Workflow and Engine stack replaces the separate per-product workflow trees.
- **Specialty catalog.** Workflows are grouped as laparoscopic, ultrasound, endoluminal and hospital-automation robotics.
- **Single entry point.** `./run.sh`, `./setup.sh` and `./train.sh` replace `./i4h` and `workflows/<name>/`.
- **Stack.** Isaac Sim 6.0.1 with driver 580.95.05 or a compatible production-branch driver.
- **Local Agent.** The Local Agent runs Nemotron 3.5 Lightning by default.

See the [v0.8.0 release notes](https://github.com/isaac-for-healthcare/i4h-workflows/releases/tag/v0.8.0) for the full list of changes.

### Replaced and Removed Products

| 0.7.1 | 0.8.0 |
| --- | --- |
| Agentic surgical environments | Laparoscopic specialty (same workflow IDs) |
| Agentic ultrasound / scissor / G1 / trocar | Ultrasound and hospital-automation specialties |
| Rheo loco-manip, trocar, cloth | Hospital-automation workflows; the cloth stack was removed in 0.8.0 and restored as the tablecloth workflows in 0.9.0 |
| Catheter Navigation / Endoluminal Workflow | `endoluminal_navigation` |
| Robotic Surgery (standalone Isaac Lab / Holoscan) | Laparoscopic Arena workflows |
| Robotic Ultrasound (raysim, DDS, Holoscan) | `ultrasound_liver_scan` / `ultrasound_probe_reach` |
| SO-ARM Starter (sim + Jetson/DGX deploy, DDS) | `scissor_pick_and_place` (simulation only) |
| Telesurgery (HSB, StreamLift, Holoscan) | Removed |
| `i4h-catheter-navigation*` skills | Generic workflow skills plus the `endoluminal_navigation` docs |

- The in-repo `tutorials/`, the root `CMakeLists.txt` and Holoscan C++ operators, and the `i4h` CLI package were removed.
- The catheter CLI modes `preprocess_ct`, `segment_vessels`, `render_drr` and `interactive_viewport` were replaced by `endoluminal_navigation` modes plus `tools/patient_twin`.
- Scene-edit and policy plumbing follow Arena manifests, not the 0.7 agentic `arena/run.sh` scripts.

## [0.7.1]

- The catheter navigation requirements and Dockerfile reference the public repositories (f815694).

## [0.7.0] - Endoluminal Workflow, Agentic Surgical Environments, NVSkills Agent Platform, Rheo Deformable Cloth

- **Endoluminal Workflow**: New GPU fluoroscopy + XPBD catheter navigation workflow with CT digital-twin generation, Slang DRR/DSA rendering, interactive viewport, and `./i4h` CLI modes; user-facing name is **Endoluminal Workflow** (directory remains `workflows/catheter_navigation/`).
- **Agentic Surgical Environments**: Six new dVRK/STAR Arena environments ported from Robotic Surgery, plus rule-based controller rollouts and a surgical baseline policy path for smoke validation.
- **NVSkills Agent Platform**: Skills relocated to top-level `skills/` with NV-BASE validation, signed artifacts, eval datasets, `AGENTS.md` entry point, and a new **Local Agent** runner.
- **Rheo Surface-Deformable Simulation**: New tablecloth-spreading task with Newton/PhysX backends, XR teleop recording, and dedicated cloth Docker image.

### Endoluminal Workflow

New `workflows/catheter_navigation/` workflow for simulation-driven development of endovascular navigation systems.

- **Fluoroscopy Simulator (`fluorosim`):** Slang-based differentiable DRR renderer with fused Beer-Lambert catheter compositing, batched multi-env rendering, DSA pipeline, and detector realism.
- **Physics Solver:** XPBD Cosserat rod solvers with vessel-mesh containment, track-guided insertion, and hardened bend containment.
- **Vasculature Digital Twin:** CT ingestion (DICOM/NIfTI), segmentation, meshing, and centerline extraction; bring your own CT patient data.
- **Interactive Viewport:** Multi-projection C-arm fluoroscopy with guided catheter navigation; fluoro and mesh-rail viewport paths removed in favor of guided-only runtime.
- **I4H CLI Integration:** Registered workflow with modes `preprocess_ct`, `segment_vessels`, `render_drr`, and `interactive_viewport`; host and Docker execution paths.
- **Pip-Installable Packages:** Runtime pulls `fluoro-simulator`, `vasculature-digital-twin`, and `catheter-vasculature-solver` from pinned Git dependencies.
- **Agent Skills:** Seven `i4h-catheter-navigation*` skills (overview, setup, digital twin, DRR render, viewport, smoke, e2e) with eval prompts and NVSkills signatures.

See [Endoluminal Workflow README](https://github.com/isaac-for-healthcare/i4h-workflows/blob/v0.7.0/workflows/catheter_navigation/README.md).

### Surgical Agentic Workflow Updates

Expands the Agentic workflow from five pre-trained environments to eleven registered environments.

- **Six New Surgical Environments:** `surgical_reach_psm`, `surgical_reach_dual_psm`, `surgical_reach_star`, `surgical_lift_block`, `surgical_lift_needle`, and `surgical_lift_needle_organs`.
- **New Robot Embodiments:** dVRK PSM, dual PSM, STAR, and ECM configs under `config/robots/`.
- **Rule-Based Controllers:** Local TaskGraph controllers for policy-free rollouts with explicit success semantics; supported on scissor, ultrasound, and all six surgical environments via `--rule-based`.
- **Surgical Baseline Policy:** Zero-action GR00T N1.5 inference daemon for validating policy/Arena/Zenoh plumbing on new surgical envs.
- **Policy Health Routing:** Readiness checks for skill and automation flows via `policy_routing.py`.
- **Scene-Edit Bridge:** Per-env bridge port from YAML (`arena.bridge_port`); resolve via `arena/run.sh bridge-url --env <env>`.
- **E2E Pipeline:** Headless camera rendering in record/replay/validate stages; vLLM annotator gains `wait`/`ensure` modes.

See the historical [workflow README](https://github.com/isaac-for-healthcare/i4h-workflows/blob/v0.7.0/workflows/agentic/README.md).

### Rheo Deformable Cloth

First surface-deformable asset support in Rheo, alongside existing rigid-body tasks.

- **Spread Tablecloth Task:** G1 29DoF + Inspire hands and Fourier H2 + Sharpa Wave hands teleop environments.
- **Physics Backends:** Switchable `--physics_backend newton` (default) or `physx`.
- **XR Teleop Recording:** `record_demos_tablecloth.py` with CloudXR hand tracking.
- **Dedicated Container:** `Dockerfile.rheo_cloth` with separate IsaacLab checkout so cloth deps do not affect other Rheo tasks.
- **Newton Fixes:** Improved G1 Inspire hand finger tracking and hand–cloth collision behavior.

See [Rheo Workflow README](https://github.com/isaac-for-healthcare/i4h-workflows/blob/v0.7.0/workflows/rheo/README.md).

### NVSkills Agent Platform

Major reorganization of the agent skill system introduced in v0.6.0.

- **Skills Relocated:** Canonical catalog moves from `.claude/skills/i4h-workflow-*` to top-level `skills/`; `.claude/skills` and `.codex/skills` are symlinks.
- **`AGENTS.md`:** New agent entry point with skill routing, supported env table, and `$I4H_WORKFLOWS` bootstrap.
- **NV-BASE Validation:** All skills include `BENCHMARK.md`, `skill-card.md`, `skill.oms.sig`, and `evals/evals.json`.
- **`TESTING.md`:** Validation guide for NV-BASE offline validation, eval schema checks, and acceptance criteria.
- **Local Agent (`local-agent/`):** Run skills with local SGLang or NVIDIA-hosted inference; includes `validate-env.sh`, `validate-bake.sh`, and `vlcheck.py`.
- **Removed Skill:** `i4h-workflow-dataset-transfer` (Cosmos Transfer augmentation) is no longer in the skill catalog.

### Other Updates

- **Documentation:** Updated Agentic, Arena, Rheo, and Telesurgery READMEs; fixed Holoscan Sensor Bridge doc links after docs.nvidia.com restructure.
- **Dependencies:** Agentic GR00T policy stacks switch flash-attn wheels to public URM URLs; catheter workflow container with pinned Python deps in `requirements.txt`.
- **I4H CLI:** Metadata discovery skips agentic virtualenvs to eliminate spurious `metadata.json` scan errors.
- **Fixes:** Catheter viewport input reliability and vessel containment at bends; agentic G1 import and GR00T N1.6 health metadata fixes; skill link and smoke-test alignment fixes.

### Breaking Changes and Renames

- **Skills Path:** Update references from `.claude/skills/i4h-workflow-*` to `skills/i4h-workflow-*`.
- **Removed Skill:** `i4h-workflow-dataset-transfer` no longer shipped; Cosmos Transfer must be invoked manually outside the skill catalog.
- **Workflow Display Name:** **Catheter Navigation** → **Endoluminal Workflow** in user-facing docs; CLI/HoloHub id remains `catheter_navigation`.
- **Catheter Viewport Modes:** Fluoro and mesh-rail paths removed; `interactive_viewport` is guided-only.
- **Scene-Edit Bridge Port:** No longer hardcoded to `8765`; read per-env from YAML via `bridge-url`.
- **Vendor Spelling:** **LightWheel** → **Lightwheel** in Rheo attribution.

---

## [0.6.0] - Agentic Workflow, Claude Code Skills, SO-ARM Starter on GR00T N1.7

- **Agentic Workflow**: New unified IsaacLab-Arena + GR00T/openpi pipeline with five pre-trained environments, covering teleop recording, mimic expansion, VLM annotation, LeRobot conversion, fine-tuning, and rollout validation from a single CLI.
- **Claude Code Agent Skills**: Composable `.claude/skills/i4h-workflow-*` skills that drive the agentic workflow from natural-language prompts, from env creation and scene editing through end-to-end smoke runs.
- **SO-ARM Starter on GR00T N1.7**: SO-ARM workflow upgraded to GR00T N1.7 with refreshed DGX Spark / Jetson Thor / Jetson Orin container images.

### Agentic Workflow

New workflow runtime unifying IsaacLab-Arena, GR00T (N1.5/N1.6/N1.7), and openpi PI0 behind YAML-driven dispatch.

See the historical [workflow README](https://github.com/isaac-for-healthcare/i4h-workflows/blob/v0.6.0/workflows/agentic/README.md).

### Claude Code Agent Skills

Composable skills under `.claude/skills/i4h-workflow-*` covering setup, env creation, scene editing, dataset capture/curation, finetuning, validation, end-to-end runs, and LeRobot visualization. Includes documented scene-edit bridge recipes (live teleport, USD edits, camera bake-to-YAML) and hybrid env recipes (e.g. G1 + scissor scene) with pre-resolved component choices.

### SO-ARM Starter

- **GR00T N1.7 Upgrade:** SO-ARM Starter workflow updated to GR00T N1.7.
- **Container Refresh:** DGX Spark, Jetson Thor, and Jetson Orin Dockerfiles upgraded.

---

## [0.5.0] - New Rheo workflow, I4H CLI, and StreamLift

- **Rheo Workflow**: New end-to-end workflow for smart hospital automation and Physical AI development, featuring digital twin composition, expert demonstration capture, synthetic data generation, GR00T policy training with RL post-training, and pre-deployment validation.
- **I4H CLI**: Unified command-line interface across Robotic Surgery, Robotic Ultrasound, and SO-ARM Starter workflows, streamlining Docker builds, asset downloads, and workflow execution.
- **StreamLift for Telesurgery**: GPU-accelerated 4K image upsampling and downsampling operators for low-latency, high-resolution video streaming in telesurgery pipelines.
- **Repository Restructure**: Tutorials moved to a separate repository; improved layout, consolidated linting, and updated asset paths.

### Rheo Workflow

New comprehensive workflow for autonomous clinical environment development, built on NVIDIA Isaac Lab and Isaac Lab Arena.

- **Digital Twin Composition:** Rapid environment assembly using Isaac Lab-Arena for OR-scale task composition and Isaac Lab for task-centric, manager-based environments with curriculum design and large-scale RL.
- **Expert Demonstration Capture:** Teleoperation via Meta Quest Controls for loco-manipulation tasks (surgical tray pick-and-place, case cart pushing) and precision bimanual manipulation (trocar assembly). Keyboard teleoperation is also supported for loco-manipulation tasks.
- **Synthetic Data Generation:** Simulation-driven data amplification with Isaac Lab Mimic/SkillGen-style pipelines, combined with Cosmos Transfer 2.5 guided generation for cross-scene generalization.
- **Policy Training:** Supervised fine-tuning of GR00T N1.5/N1.6 VLA models on curated datasets, with online RL post-training (PPO via RLinf) for precision manipulation tasks such as multi-step trocar assembly.
- **Pre-Deployment Validation:** Closed-loop policy evaluation runners with WebRTC camera streaming and trigger-based action execution for system-level verification.
- **VLM Agents:** Configurable VLM-powered agents for peri-operative annotation, surgical monitoring, robot control, and user command handling, with automated setup scripts.
- **TensorRT Support:** GR00T N1.6 TensorRT acceleration for Arena-based tasks.

See [Rheo Workflow README](https://github.com/isaac-for-healthcare/i4h-workflows/blob/v0.5.0/workflows/rheo/README.md).

### Isaac for Healthcare Command Line Interface (I4H CLI)

Unified `./i4h` command-line interface to simplify setup and execution across workflows. Workflows using I4H CLI now favor containerized development rather than setting up Conda environments on the host system.

- **Robotic Surgery:** CLI support for Docker build, asset download, and simulation launch.
- **Robotic Ultrasound:** CLI support for state machine, teleoperation, and evaluation modes with camera runtime configuration.
- **SO-ARM Starter:** Full CLI integration for simulation, teleoperation recording, policy training, and real-world deployment on DGX Spark, Jetson Orin, and Jetson Thor; simplified HDF5 recording path arguments; non-root simulation execution.
- **Performance:** Faster asset downloads by excluding blob data from CLI download steps.

### StreamLift for Telesurgery

- **4K UpSampling/DownSampling:** New GPU-accelerated Holoscan operators (C++ with Python bindings) for real-time 4K image upsampling and downsampling in telesurgery video pipelines.
- **DGX Spark Support:** Added workflow container support for DGX Spark platform.
- **IGX Orin (CUDA 12):** Real-world telesurgery workflow supported on IGX Orin.

See [Telesurgery Workflow README](https://github.com/isaac-for-healthcare/i4h-workflows/blob/v0.5.0/workflows/telesurgery/README.md).

### Other Workflow Updates

- **Robotic Ultrasound:** Unified container environment for GR00T N1 and Pi0; re-enabled raysim; removed Cosmos Transfer 1 (placeholder for Cosmos Transfer 2.5); improved documentation and Quick Start guide with `i4h` CLI commands.
- **SO-ARM Starter:** Optimized x86_64 Dockerfile; added DGX Spark Isaac Sim container support and optimized DGX Dockerfile; aligned Jetson Thor environment to DGX; fixed Jetson Orin Dockerfile; improved documentation and Quick Start guide.
- **Robotic Surgery:** Updated README to streamline demo experience with `i4h` CLI commands.
- **Repository:** Improved layout and directory structure; added markdown linting; merged linting configs to root; updated IsaacSim 5.1 and IsaacLab compatibility fixes.

## [0.4.0] - Workflow updates

- **SO-ARM Starter Expansions**: Added DGX platform and Jetson Thor/Orin support, plus Holoscan integration for real-time streaming.
- **Workflow Updates**: Updates for IsaacSim 5.x and IsaacLab 2.2/2.3 across ultrasound, telesurgery, and surgery workflows, plus migration to Python 3.11 across all workflows.

### SO-ARM Starter Expansions

- **Jetson Orin and Thor Support:** Deploy to edge with Jetson Orin and Thor for on-device inference.
- **DGX Support:** Simulation and deployment on DGX Spark (IsaacSim 5.1) for accelerated development.
- **Holoscan Integration:** Enable low-latency streaming and processing in the SO-ARM workflow.
- **Documentation Enhancements:** Expanded SO-ARM Starter docs and guidance.

See [SO-ARM Starter Workflow README](https://github.com/isaac-for-healthcare/i4h-workflows/blob/v0.4.0/workflows/so_arm_starter/README.md).

### Workflow Updates

All workflows now support IsaacSim 5.x and IsaacLab 2.2/2.3 with Python 3.11.

- **Robotic Ultrasound Workflow:** Consolidated on IsaacSim 5.0 and IsaacLab 2.3; updated SE(3) teleoperation for latest IsaacLab API changes; improved documentation for Cosmos-Transfer1; pip-based installation of the ultrasound raytracing package to avoid manual CMake steps.
- **Telesurgery Workflow:** Consolidated on IsaacSim 5.0 and IsaacLab 2.3.
- **Robotic Surgery Workflow:** Consolidated on IsaacSim 5.0 and IsaacLab 2.3.

---

## [0.3.0]

- **SO-ARM Starter Workflow**: Complete end-to-end pipeline for autonomous surgical assistance using SO-ARM101 robotic platform with GR00T N1.5 foundation model integration.
- **HSB and AJA Support for Telesurgery Workflow**: Professional-grade camera support for ultra-low latency video streaming.
- **New Tutorials**: Bring Your Own Operating Room, Cosmos-Transfer1 domain randomization, Medical Data Conversion (CT-to-USD), and Telesurgery Latency Benchmarking.

### SO-ARM Starter Workflow

- **Complete End-to-End Pipeline:** Three-phase workflow covering data collection, GR00T N1.5 model training, and policy deployment for surgical assistance tasks with comprehensive simulation and real-world support.
- **SO-ARM101 Hardware Integration:** Full support for SO-ARM101 leader and follower arms with integrated dual-camera vision system.
- **Multi-Modal Data Collection:** Flexible data collection supporting both simulation-based teleoperation and real-world hardware recording.
- **Sim2Real Mixed Training:** Strategic combination of simulation and real-world data for robust performance.
- **GR00T N1.5 Foundation Model:** Advanced foundation model training and fine-tuning with automated HDF5 to LeRobot format conversion and TensorRT optimization.
- **DDS Communication Framework:** Real-time communication with RTI DDS support.

See [SO-ARM Starter Workflow README](https://github.com/isaac-for-healthcare/i4h-workflows/blob/v0.3.0/workflows/so_arm_starter/README.md).

### Enhanced Camera Support for Telesurgery Workflow

- **IMX274 Camera with HSB Integration:** High-resolution CMOS sensor supporting 4K and 1080p at 60fps with Holoscan Sensor Bridge and RDMA support.
- **AJA Professional Video Capture:** Broadcast-quality video capture with configurable channel selection and optional RDMA support.
- **YUAN-HSB HDMI Source Support:** HDMI input capture for professional medical imaging devices with 3D-to-2D format conversion and HSB-accelerated processing.

### New Tutorials

- Bring Your Own Operating Room
- Cosmos-Transfer1 Domain Randomization
- Medical Data Conversion (CT-to-USD)
- Telesurgery Latency Benchmarking

---

## [0.2.0]

- **GR00T N1 Policy for the Robotic Ultrasound Workflow**: Integration of NVIDIA's GR00T N1 foundation model with complete training pipeline for multimodal manipulation tasks.
- **Cosmos-Transfer1 as Augmentation Method for Policy Training**: Training-free guided generation bridging simulated and real-world environments.
- **Telesurgery Workflow**: Remote surgical procedures with real-time, high-fidelity interactions.
- **Enhanced Utility Modules**: Apple Vision Pro teleoperation, Haply Inverse3 controller support, and runtime asset downloading.

### GR00T N1 Policy for the Robotic Ultrasound Workflow

- **Complete Training Pipeline:** End-to-end workflow from data collection through trained model inference deployment.
- **LeRobot Format Support:** Automated conversion from HDF5 simulation data to LeRobot format with GR00T N1-specific feature mapping.
- **Liver Scan State Machine with Replay:** Enhanced state machine with replay functionality for HDF5 trajectories.
- **Inference Deployment:** Policy evaluation for trained models in robotic ultrasound simulation.

See [GR00T N1 Training README](https://github.com/isaac-for-healthcare/i4h-workflows/blob/v0.2.0/workflows/robotic_ultrasound/scripts/training/gr00t_n1/README.md) and [Robotic Ultrasound Workflow README](https://github.com/isaac-for-healthcare/i4h-workflows/blob/v0.2.0/workflows/robotic_ultrasound/README.md).

### Cosmos-Transfer1

- **Training-free Guided Generation:** Preserves appearance of phantoms and robotic arms while generating diverse backgrounds.
- **Multi-view Video Generation:** Multiple camera perspectives with room-to-wrist view warping.
- **Controllable Realism-Faithfulness Trade-off:** Adjustable guided denoising steps.
- **Spatial Masking Guidance:** Latent-space encoding and spatial masking for generation.

See [Cosmos-transfer1 README](https://github.com/isaac-for-healthcare/i4h-workflows/blob/v0.2.0/workflows/robotic_ultrasound/scripts/simulation/environments/cosmos_transfer1/README.md).

### Telesurgery Workflow

- **Real-World & Simulation Support:** Physical MIRA robots and Isaac Sim-based simulation.
- **Low-Latency Communication:** WebSockets for robot control, DDS for real-time video with NVIDIA Video Codec.
- **Multi-Controller Support:** Xbox controllers and Haply Inverse3 devices.
- **Advanced Video Streaming:** Configurable H.264/HEVC encoding with NVIDIA Video Codec and NVJPEG.

See [Telesurgery Workflow README](https://github.com/isaac-for-healthcare/i4h-workflows/blob/v0.2.0/workflows/telesurgery/README.md).

### Enhanced Utility Modules

- **Apple Vision Pro Teleoperation:** Spatial computing integration with hand tracking and gesture recognition.
- **Haply Inverse3 Controller Support:** Haptic device integration for telesurgery and imitation learning.
- **Runtime Asset Downloading:** On-demand workflow-specific asset downloads.

---

## [0.1.0]

Initial release of Isaac for Healthcare Workflows.

- **Robotic Ultrasound Workflow**: Simulation environment for robotic ultrasound procedures with teleoperation, state machines, and realistic ultrasound imaging.
- **Robotic Surgery Workflow**: Tools and examples for simulating surgical robot tasks with state machines and reinforcement learning.
- **Tutorials**: Step-by-step guides for customizing simulation environments.

### Robotic Ultrasound Workflow

- **Policy Evaluation & Runner:** Examples for running pre-trained policies in simulation.
- **State Machine Examples:** Structured task execution (e.g. liver scan state machine with data collection).
- **Teleoperation:** Keyboard, SpaceMouse, or gamepad control of the robotic arm and ultrasound probe.
- **Ultrasound Raytracing:** Standalone ultrasound raytracing simulator for realistic images from 3D meshes.
- **DDS Communication:** RTI Connext DDS for inter-process communication.

See [Robotic Ultrasound Workflow README](https://github.com/isaac-for-healthcare/i4h-workflows/blob/v0.1.0/workflows/robotic_ultrasound/README.md).

### Robotic Surgery Workflow

- **State Machine Implementations:** State-based control examples for surgical procedures.
- **Reinforcement Learning:** Framework for training RL policies for surgical subtasks.

See [Robotic Surgery Workflow README](https://github.com/isaac-for-healthcare/i4h-workflows/blob/v0.1.0/workflows/robotic_surgery/README.md).

### Tutorials

- Bring Your Own Patient: Import custom CT or MRI scans into USD for simulation.
- Bring Your Own Robot: Import custom robot models (CAD/URDF) and replace components.
- [Sim2Real Transition](https://github.com/isaac-for-healthcare/i4h-workflows/blob/v0.1.0/tutorials/sim2real/README.md): Adapt simulation-trained policies for physical deployment using DDS.
