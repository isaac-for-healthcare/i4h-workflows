# Isaac for Healthcare - Workflows

[![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-6.2.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/index.html)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)](https://docs.python.org/3/)
[![License](https://img.shields.io/badge/License-Apache--2.0-yellow.svg)](LICENSE)
[![General Linting](https://github.com/isaac-for-healthcare/i4h-workflows/actions/workflows/pre-commit.yml/badge.svg?branch=main)](https://github.com/isaac-for-healthcare/i4h-workflows/actions/workflows/pre-commit.yml)

Healthcare robotics workflows as IsaacLab-Arena environments: the scenes, robots, success criteria, policies, and teleoperation devices for each procedure, run with the tools Isaac Lab and IsaacLab-Arena users already have.

Each workflow is an i4h scene that runs as an IsaacLab-Arena environment. Arena's policy runner evaluates a rule-based controller or a policy checkpoint in it, Isaac Lab's `record_demos.py` and `replay_demos.py` record and replay demonstrations, and each policy checkpoint is served from its own environment by its stack's own server. `./run.sh` runs each workflow's modes with those tools, and `./stop.sh` stops them.

Arena setup fetches the public `isaac-for-healthcare/i4h-physics-simulation` repository at `827dc426888b614d4e75d4cd309e66f1ae9ce753` (the PR #17 stack with catheter runtime capabilities; migration qualification is recorded separately), which supplies both the Numerical Sim packages and the catheter solver. Ordinary CPU CI runs independently of it.

## Layout

The repository has seven main components:

- `workflows/` — each workflow's declaration: its scene and the policy, policy server, or device of each mode, which `run.sh` runs
- `arena/` — the scenes as IsaacLab-Arena environments, with their embodiments, policies, teleoperation devices, and operator UI
- `common/` — scene and task manifests, robot descriptors, and the recording schema
- `tasks/` — policy stacks (GR00T, openpi), each with its server, fine-tuning, and task manifests
- `rl/` — reinforcement learning profiles and trainers
- `tools/` — dataset processing and visualization tools
- `docs/workflows/` — each specialty's workflows, environments, and commands

See [DESIGN.md](DESIGN.md) for detailed architecture and ownership rules.

## Requirements

- Ubuntu 22.04 or 24.04 on `x86_64` or `aarch64`. On `aarch64`, policy serving targets DGX Spark, DGX Station and Jetson AGX Thor, not Jetson or IGX Orin; the [Docker guide](docker/README.md#supported-arm64-policy-targets) says which stacks have been tested on each
- RTX-capable NVIDIA GPU with 16 GB VRAM minimum for Isaac Sim; 48 GB recommended for i4h workflows
- Linux driver `595.99.02` or a compatible newer production-branch driver. On DGX Spark, install Ubuntu's `nvidia-driver-595-open` with the prebuilt `linux-modules-nvidia-595-open-$(uname -r)` module; driver `595.58.03` crashes Isaac Sim there with `ERROR_DEVICE_LOST`
- Some training profiles require more VRAM or multiple GPUs; see the workflow-specific documentation
- `uv` and `git`
- Python 3.11 or 3.12. `./setup.sh` has `uv` install the right one per environment, so no system Python is needed:
  - 3.12 for `arena` and `tools/patient_twin` (Isaac Sim 6.2)
  - 3.11 for the GR00T and openpi policy stacks and the `annotator`, `dataset` and `mimic` tools
  - either version for `common`, `rl` and `tools/cosmos`

  Python 3.13 is not supported.
- CUDA Toolkit 12.x or 13.x, no newer than the driver supports, for endoluminal RL (CUDA fluoroscopy by default) or the standalone `xray-simulator` CLI; the endoluminal environments otherwise render patient-CT fluoroscopy on Vulkan. See [TROUBLESHOOTING.md](TROUBLESHOOTING.md#failed-to-create-device-from-slang-fluoroscopy)
- Network access for Python packages, third-party checkouts, models, and assets
- Tens of GB for dependencies, plus additional model-cache space (large checkpoints such as GR00T N1.7 can require several dozen GB)
- Optional for natural-language prompts: Claude Code, Codex, or the repository's [Local Agent](local-agent/README.md). Tested with Opus 4.8 (1M context) and GPT-5.5 at low or medium reasoning effort.

## Supported Workflows

Workflows are organized by clinical robotics specialty. Each specialty page lists its workflows' IsaacLab-Arena environments and commands.

`✓` means available, `—` means unavailable, and “RL training required” means you must train and export a policy first.

SO-ARM Starter, Telesurgery, the standalone Robotic Surgery and Robotic Ultrasound trees, the in-repo tutorials and the `./i4h` CLI were replaced or removed in 0.8.0; see the [CHANGELOG](CHANGELOG.md#080---unified-workflow-runtime-on-isaac-sim-6) for what replaced each.

### [Laparoscopic Robotics](docs/workflows/laparoscopic-robotics.md)

| Preview | Workflow | Purpose | Robot | Policy readiness | Rule-based |
| --- | --- | --- | --- | --- | --- |
| ![PSM block lift scene](docs/workflows/images/thumbnail-surgical_lift_block.webp) | [`surgical_lift_block`](docs/workflows/laparoscopic-robotics.md) | Grasp and lift a peg-transfer block. | dVRK PSM | — | ✓ |
| ![PSM needle lift scene](docs/workflows/images/thumbnail-surgical_lift_needle.webp) | [`surgical_lift_needle`](docs/workflows/laparoscopic-robotics.md) | Grasp and lift a suture needle. | dVRK PSM | — | ✓ |
| ![PSM organ-bed needle scene](docs/workflows/images/thumbnail-surgical_lift_needle_organs.webp) | [`surgical_lift_needle_organs`](docs/workflows/laparoscopic-robotics.md) | Lift a suture needle from an organ bed. | dVRK PSM | — | ✓ |
| ![Dual PSM reach scene](docs/workflows/images/thumbnail-surgical_reach_dual_psm.webp) | [`surgical_reach_dual_psm`](docs/workflows/laparoscopic-robotics.md) | Reach two targets with two arms. | dual dVRK PSM | — | ✓ |
| ![PSM reach scene](docs/workflows/images/thumbnail-surgical_reach_psm.webp) | [`surgical_reach_psm`](docs/workflows/laparoscopic-robotics.md) | Reach a target with one PSM arm. | dVRK PSM | — | ✓ |
| | [`surgical_three_psm_chole`](docs/workflows/laparoscopic-robotics.md#three-psm-chole-exploration) | Interactive three-arm chole scene with graspers and a diathermy hook. | three dVRK PSM arms | — | — |
| ![STAR reach scene](docs/workflows/images/thumbnail-surgical_reach_star.webp) | [`surgical_reach_star`](docs/workflows/laparoscopic-robotics.md) | Reach a target with a STAR arm. | STAR | — | ✓ |
| | [`liver_reach_retract`](docs/workflows/liver_reach_retract.md) | Reach, acquire, retract, hold and release a pinned liver patch. | Virtual grasper | RL training required | ✓ |

### [Ultrasound Robotics](docs/workflows/ultrasound-robotics.md)

| Preview | Workflow | Purpose | Robot | Policy readiness | Rule-based |
| --- | --- | --- | --- | --- | --- |
| ![Ultrasound phantom scene](docs/workflows/images/thumbnail-ultrasound_liver_scan.webp) | [`ultrasound_liver_scan`](docs/workflows/ultrasound-robotics.md) | Sweep an ultrasound probe across an abdominal phantom. | Franka-style arm | ✓ openpi PI0 | ✓ |
| ![Ultrasound probe reach scene](docs/workflows/images/thumbnail-ultrasound_liver_scan.webp) | [`ultrasound_probe_reach`](docs/workflows/ultrasound-robotics.md) | Align a probe with a randomized target. | Franka-style arm | RL training required | — |

### [Endoluminal Robotics](docs/workflows/endoluminal-robotics.md)

| Preview | Workflow | Purpose | Robot | Policy readiness | Rule-based |
| --- | --- | --- | --- | --- | --- |
| ![Fluoroscopy scene](docs/workflows/images/thumbnail-fluoroscopy_catheter_navigation.webp) | [`endoluminal_navigation`](docs/workflows/endoluminal-robotics.md) | Navigate a catheter with live fluoroscopy. | XPBD catheter + orbital C-arm | GR00T N1.7 training required | — |
| ![Fluoroscopy scene](docs/workflows/images/thumbnail-fluoroscopy_catheter_navigation.webp) | [`endoluminal_navigation_arm`](docs/workflows/endoluminal-robotics.md) | Navigate a catheter carried on a Franka Panda flange with live fluoroscopy. | Franka Panda + XPBD catheter + orbital C-arm | GR00T N1.7 training required | — |
| | [`endoluminal_aorta_fluoroscopy`](docs/workflows/endoluminal-robotics.md#static-numerical-aorta) | Exercise the numerical static-aorta catheter under fixed fluoroscopy. | Numerical Sim catheter + fixed fluoroscopy detector | — | — |

### [Hospital Automation Robotics](docs/workflows/hospital-automation-robotics.md)

| Preview | Workflow | Purpose | Robot | Policy readiness | Rule-based |
| --- | --- | --- | --- | --- | --- |
| ![G1 trocar scene](docs/workflows/images/thumbnail-assemble_trocar.webp) | [`assemble_trocar`](docs/workflows/hospital-automation-robotics.md) | Assemble and place a trocar. | Unitree G1 + dex hands | ✓ GR00T N1.5 | — |
| ![G1 cart scene](docs/workflows/images/thumbnail-locomanip_push_cart.webp) | [`locomanip_push_cart`](docs/workflows/hospital-automation-robotics.md) | Walk to and push a cart. | Unitree G1 | ✓ GR00T N1.6 | — |
| ![G1 tray scene](docs/workflows/images/thumbnail-locomanip_tray_pick_and_place.webp) | [`locomanip_tray_pick_and_place`](docs/workflows/hospital-automation-robotics.md) | Move a surgical tray from a shelf to a cart. | Unitree G1 | ✓ GR00T N1.6 | — |
| ![SO-ARM scissor scene](docs/workflows/images/thumbnail-scissor_pick_and_place.webp) | [`scissor_pick_and_place`](docs/workflows/hospital-automation-robotics.md) | Pick up scissors and place them in a tray. | SO-ARM 101 | ✓ GR00T N1.5 / N1.7 | ✓ |
| [![G1 tablecloth scene](docs/workflows/images/thumbnail-spread_tablecloth_g1.webp)](docs/workflows/images/spread_tablecloth_g1.webp) | [`spread_tablecloth_g1`](docs/workflows/tablecloth.md) | Tablecloth spreading via XR hand tracking. | Unitree G1 + Inspire hands | — | — |
| [![H2 tablecloth scene](docs/workflows/images/thumbnail-spread_tablecloth_h2.webp)](docs/workflows/images/spread_tablecloth_h2.webp) | [`spread_tablecloth_h2`](docs/workflows/tablecloth.md) | Tablecloth spreading via XR hand tracking. | Unitree H2 + Sharpa hands | — | — |

PhysX is the default physics backend except for the tablecloth workflows, which use coupled Newton cloth physics. The laparoscopic workflows also support Newton physics. `assemble_trocar` also provides an RLinf PPO post-training profile.

## Use with an AI Agent

Use this interface with Claude Code, Codex, or the repository's [Local Agent](local-agent/README.md). Describe the outcome you want; the agent selects the appropriate repository skill, resolves the direct commands, performs the work, and reports validation evidence. Setup, execution, authoring, and the data-to-policy pipeline can all be requested through prompts.

### Setup with an AI Agent

```text
What does the i4h workflow include, and where should I start?
Set up the i4h workflow on this machine and tell me if any host requirements are missing.
```

The agent checks host requirements, installs or repairs the repository dependencies, and reports anything that still blocks execution.

### Run Workflows with an AI Agent

Choose this path when one of the supported workflows already matches the robot, scene, and task you want to run. Give each prompt separately so follow-up requests such as replay and annotation can use recordings produced by the preceding evaluation.

```text
Evaluate scissor pick and place in policy mode and record 2 successful episodes.
Replay the second episode.
Run annotation on all recorded episodes and summarize.

Evaluate ultrasound_liver_scan in policy mode for 1 episode.
Evaluate trocar assembly in policy mode for 1 episode.
Evaluate locomanip tray pick and place in policy mode for 1 episode.
Evaluate locomanip push cart in policy mode for 1 episode.

Run surgical_reach_psm in rule-based mode for 1 episode.
Run surgical_reach_psm in rule-based mode for 1 episode with Newton physics.
Run surgical_lift_needle in rule-based mode for 1 episode.
```

### Author New Workflow with an AI Agent

Start with an empty scene, then add the robot and its behavior, define the goal, and add the ways to run it.

```text
create a new workflow with an empty scene
          ↓
edit the scene: add assets, robot, cameras, layout, physics
          ↓
add a rule-based policy for the behavior
          ↓
define the goal + success condition
          ↓
add the ways to run it: rule-based, teleop, replay, policy
          ↓
validate each one in the simulator
```

A scene owns the simulated world, its robot, and its success condition, and runs as an IsaacLab-Arena environment. A rule-based controller is an Arena policy; a trained checkpoint runs behind its stack's server with an Arena client policy.

Issue the following prompts in order. Each prompt completes one ownership boundary before the next stage depends on it:

```text
Create a blank hospital-automation-robotics workflow named my_workflow.

Edit my_workflow live.
  - Add a surgical table.
  - Add scissors and tweezers on the table.
  - Add two destination trays named tray_a and tray_b.
  - Add a Unitree G1 robot.
  - Move G1 so its base starts 2 m from the nearest table edge.
  - Keep G1 upright and facing the center of the table.
  - Set the perspective view to frame the room, then add a room camera from that view.
  - Visually verify that the tabletop, scissors, tweezers, and both trays are visible in at least one camera.
  - Bake all changes and stop.

Continue authoring my_workflow with a rule-based G1 reach-table Task.
  - Behavior: have G1 walk forward and stop near the surgical table.

Define the goal and success condition for my_workflow.
  - Goal: G1 reaches the surgical table.
  - Success: G1 stops upright within 0.3 m of the nearest table edge.

Add these run modes to my_workflow:
  - rule-based
  - trainable GR00T N1.6 policy
Validate the rule-based rollout and statically validate all modes.

Run and record 5 successful rule-based episodes for my_workflow.
Convert and visualize the recorded data.
Fine-tune for 200 steps with a batch size of 32. Turn off vision tuning.
Evaluate the new checkpoint.
Stop all
```

### Author New Workflow with an RL Policy using an AI Agent

Online RL is a separate training lifecycle. It trains a policy against a scene's environment, then returns the verified checkpoint for policy evaluation under Arena's policy runner.

```text
create a blank scene
          ↓
author and validate the scene
          ↓
define the RL objective: observations + actions + rewards + success + resets
          ↓
train from scratch or RL post-train a pretrained policy
          ↓
evaluate the policy in vectorized simulation
          ↓
export the trained checkpoint
          ↓
evaluate it in the environment under Arena's policy runner
```

Issue these prompts in order:

```text
Create a blank ultrasound-robotics workflow named robotic_instrument_reach.

Edit robotic_instrument_reach live.
  - Add a table and a surgical training pad.
  - Add a Franka-style arm with a probe attached to its tool frame.
  - Add a target marker on the pad and a room camera.
  - Frame the arm, probe, pad, and target in the camera view.
  - Visually verify that the arm, probe, pad, and target are visible in the room camera.
  - Bake all changes and stop.

Add an RL training objective to robotic_instrument_reach.
  - Goal: move the probe tip to the marked point on the training pad.
  - Observe the robot joints, probe pose, and target pose.
  - Control the probe with end-effector pose actions.
  - Reward reducing tip-to-target distance, with a small penalty for abrupt actions.
  - Sample a reachable target position on the pad at reset.
  - Success: hold the probe tip within 2 cm of the target for 20 steps.
  - Use PPO and run a small vectorized smoke configuration first.
  - Dry-run the training configuration.

Train the robotic_instrument_reach policy with RL and evaluate 20 randomized episodes.
Export the verified checkpoint.
Validate robotic_instrument_reach in policy mode and report its simulator success rate.
```

`ultrasound_probe_reach` demonstrates PPO training from scratch. `assemble_trocar` demonstrates RL post-training from a GR00T checkpoint. The agent resolves the appropriate profile, trainer, export, and policy-runner validation path.

## Use from the Command Line

Use this interface when running, debugging, scripting, or integrating the workflows without an agent. Run commands from the repository root.

### Setup from the Command Line

```bash
./setup.sh
```

This is the command-line equivalent of asking an AI agent to set up the repository. Arena installs stock `warp-lang==1.19.0` from the package index; no locally patched wheel is required. The upstream captured-HashGrid issue is tracked as [Warp #2426](https://github.com/NVIDIA/warp/issues/2426); see [the known-issue notes](TROUBLESHOOTING.md#warp-hashgrid-queries-return-incorrect-results-after-cuda-graph-replay).

Physics simulation, sensor simulation and the patient digital twin are now checked out as `third_party/i4h-physics-simulation`, `third_party/i4h-sensor-simulation` and `third_party/i4h-digital-twin`. An older checkout still has `*-internal` copies that nothing reads any more; setup names them, and you can remove them:

```bash
rm -rf third_party/i4h-physics-simulation-internal third_party/i4h-sensor-simulation-internal third_party/i4h-digital-twin-internal && ./setup.sh
```

Before switching a v0.9.0 checkout to this release, discard the lock files v0.9.0's `setup.sh` rewrote. It ran `uv sync` without `--locked`, so every v0.9.0 setup leaves `arena/uv.lock` and `tasks/gr00t_n15`, `gr00t_n16` and `gr00t_n17` `uv.lock` modified (about 1,500 changed lines), and `git checkout` of this release then stops with "Your local changes to the following files would be overwritten". Do not stash or commit them: that would carry v0.9.0's re-locked versions forward. This release's `setup.sh` installs from the committed locks with `--locked` / `--frozen`, so nothing is lost:

```bash
git restore -- arena/uv.lock tasks/gr00t_n15/uv.lock tasks/gr00t_n16/uv.lock tasks/gr00t_n17/uv.lock
git fetch origin && git checkout <release tag>
```

A checkout upgraded from v0.9.0 also keeps the environments of the projects this release removed and the third-party checkouts at v0.9.0's pins. Nothing reads them either, and you can remove them:

```bash
rm -rf engine/.venv workflows/.venv tasks/basic/.venv tasks/ik/.venv tasks/rsl_rl/.venv tasks/teleop/.venv \
  third_party/IsaacLab-ffff603 third_party/IsaacLab-Arena-0a1b8c2 third_party/IsaacSim-045ca8b
```

Container builds, DGX Spark, Jetson AGX Thor, and sibling vLLM usage are documented in the [Docker guide](docker/README.md). On `aarch64` hosts, apply the OpenMP preload Isaac Sim and torch need before launching anything that runs Isaac Sim:

```bash
eval "$(python3 rl/i4h_rl/runtime.py --shell)"
```

### Run Workflows from the Command Line

Run a workflow with `./run.sh <workflow>` and a mode. Every workflow runs as an IsaacLab-Arena environment: `run.sh` runs its modes with Arena's policy runner, and teleoperation and replay with Isaac Lab's `record_demos.py` and `replay_demos.py`. Each specialty page lists its workflows' modes; for example:

```bash
# List the workflows, their environments and modes.
./run.sh list

# Pick and place the scissors with the rule-based controller for 3 episodes.
./run.sh scissor_pick_and_place --rule-based --episodes 3

# Evaluate the GR00T N1.5 checkpoint headless and record the episodes.
./run.sh scissor_pick_and_place --policy --episodes 3 --headless --record

# Reach a target with a dVRK PSM on Newton physics.
./run.sh surgical_reach_psm --rule-based --presets newton
```

Teleoperation with `--teleop` runs without dataset capture. Add `--record` to save successful demonstrations to `demos.hdf5` in the run directory, or `--record <path>.hdf5` to choose a file. `--episodes N` stops after N successful episodes with or without recording; otherwise teleop stays open until stopped.

Each run writes its outputs, recordings and policy-server log to `runs/<workflow>/<timestamp>/` and prints how many episodes succeeded. A policy mode starts the checkpoint's server from its own environment, runs the episodes once the server listens, and stops it afterwards. Each episode ends on its environment's success term or after the step budget its workflow was validated with. `./run.sh show <workflow> [mode] [options]` prints the Arena or Isaac Lab commands a run would execute; [`workflows/<specialty>/<workflow>.yaml`](workflows/) declares them.
Stop a run with Ctrl+C or by closing its window, or a background one with `./stop.sh <workflow>`, and a background `./train.sh rl` run with `./stop.sh rl-<workflow>`; `./stop.sh` stops everything `run.sh`, `train.sh` and the e2e visualizer started in this checkout, and only while each process is still the one it recorded. Run `./run.sh --help` for every option.

<!-- markdownlint-disable MD033 -->

<details>
<summary>Show workflow authoring instructions</summary>

### Author New Workflow from the Command Line

Create a blank workflow:

```bash
./scripts/create_blank_environment.py my_workflow --specialty hospital-automation-robotics --validate
```

The generator creates the scene source, asset source, scene manifest, the workflow declaration `workflows/<specialty>/my_workflow.yaml`, and a contract test, and stops without writing files if the scene or workflow already exists. The scene is an IsaacLab-Arena environment from then on, under its name in CamelCase; `./run.sh list` lists the workflow, and `run.sh` opens it with the robot held still:

```bash
./run.sh my_workflow
```

Use `--dry-run` to preview the files or `--description TEXT` to customize the scene description. Do not combine `--dry-run` with `--validate`.

#### Edit the Scene Live

Edit the generated source directly, or keep one simulator session open while iterating visually. The bridge opens the scene in a Kit window with its timeline paused and Isaac Sim's Python server listening:

```bash
./local-agent/bridge.sh start my_workflow
```

Run individual edits from a second terminal:

```bash
arena/.venv/bin/python scripts/live_scene_edit.py add-known-asset \
  --asset surgical_table \
  --prim-path /World/envs/env_0/Table
```

When the scene is ready, export it and capture reusable authoring facts in the bridge's run directory, then stop the session:

```bash
RUN_DIR="$(./local-agent/bridge.sh rundir my_workflow)"

arena/.venv/bin/python scripts/live_scene_edit.py export-scene \
  --workflow my_workflow \
  --root-path /World/envs/env_0 \
  --output-path "$RUN_DIR/live_scene.json"

arena/.venv/bin/python scripts/authoring_info.py snapshot \
  my_workflow "$RUN_DIR/live_scene.json" > "$RUN_DIR/authoring_info.json"

./local-agent/bridge.sh stop my_workflow
```

These files are run artifacts, not scene source. Apply the confirmed scene, asset, and manifest changes to their owning source files. Run `scripts/live_scene_edit.py --help` to list the available live operations.

#### Add the Robot, Goal, and Policies

1. Declare the scene's capabilities in `arena/i4h_arena/scenes/manifest/<scene>.yaml`, including its embodiment and its step budget.
2. Build the robot, the observations, and the success termination in the scene's IsaacLab-Arena embodiment and task under `arena/i4h_arena/`.
3. Add a rule-based controller as an Arena policy (a `PolicyBase` subclass) under `arena/i4h_arena/policies/`, and a teleoperation device as an Isaac Lab device in the scene's `teleop_devices`.
4. For a trained checkpoint, add or reuse a task manifest under `tasks/<stack>/` and an Arena client policy that builds its requests.
5. Declare the workflow's modes in `workflows/<specialty>/<workflow>.yaml`: per mode, the policy, policy server, or teleoperation devices. The files beside it are the examples, and `tests/test_run_workflow.py` checks that each declaration names what exists.
6. Add focused CPU tests under `arena/tests/` or the owning stack.

#### Validate the Workflow

Run the scene's contract test and the scene tests, then a visible simulator run of each way to run it:

```bash
common/.venv/bin/python -m pytest tests/test_my_workflow_contract.py tests/test_run_workflow.py -q
arena/.venv/bin/python -m pytest arena/tests/test_scene.py -q
./run.sh my_workflow --rule-based --episodes 1
```

A scene with no success termination yet, such as a fresh blank scene, still ends each episode at its step budget, and the run reports `1 episode(s) ran; the scene has no success term`.

### Author New Workflow with an RL Policy from the Command Line

Online RL trains a policy against a scene's environment, then returns the verified checkpoint for policy evaluation under Arena's policy runner. Author and validate the scene before adding RL.

#### Define the Training Contract

1. Define observations, actions, rewards, resets, success, and termination in the scene's Arena task.
2. Add `rl/profiles/<workflow>.yaml` and a trainer configuration under `rl/config/`.
3. Add `rl/i4h_rl/adapters/<workflow>.py` only when the backend needs scene-specific conversion or registration.

#### Train and Export the Policy

List the maintained profiles, inspect one, and dry-run its configuration:

```bash
./train.sh rl list

./train.sh rl show ultrasound_probe_reach
./train.sh rl ultrasound_probe_reach \
  --num-envs 128 --epochs 400 --dry-run

./train.sh rl show assemble_trocar
./train.sh rl assemble_trocar \
  --model-path /absolute/path/to/gr00t-sft-checkpoint \
  --num-envs 64 --epochs 1000 --dry-run
```

After the dry run succeeds, repeat the training command without `--dry-run`. Evaluate the native checkpoint and export it:

```bash
./train.sh rl <workflow> \
  --eval --checkpoint <checkpoint> --episodes 20

./train.sh rl export <workflow> \
  --checkpoint <checkpoint> \
  --output-dir <export-directory>
```

The checkpoint depends on the trainer. RSL-RL (`ultrasound_probe_reach`, `liver_reach_retract`) takes the `model_final.pt` (or a `model_<N>.pt`) that its training run wrote. RLinf (`assemble_trocar`, `endoluminal_navigation`, `endoluminal_navigation_arm`) takes the run directory (its `checkpoint.json`), a native checkpoint directory, or `full_weights.pt`.

Then evaluate the checkpoint with `./run.sh <workflow> --policy --checkpoint <path>`: an RSL-RL checkpoint runs with Arena's `rsl_rl` policy (see [Ultrasound Robotics](docs/workflows/ultrasound-robotics.md#rl-training)), and an exported GR00T checkpoint behind its stack's server with the matching Arena client policy (see [Assemble trocar RL post-training](docs/workflows/hospital-automation-robotics.md#assemble-trocar-rl-post-training), which also documents the two-GPU runtime). `ultrasound_probe_reach` demonstrates RSL-RL PPO training from scratch; `assemble_trocar` demonstrates RLinf post-training from a GR00T checkpoint.

The trainer owns vectorized stepping only while learning. Do not add RL optimization or simulator stepping to a policy or scene.

</details>

<!-- markdownlint-enable MD033 -->

## Run the End-to-End Pipeline

With an AI agent:

```text
Run end-to-end smoke pipeline for scissor pick-and-place.
```

From the command line:

```bash
./scripts/e2e/run.sh --env scissor_pick_and_place --dry-run
./scripts/e2e/run.sh --env scissor_pick_and_place
```

The runner streams progress to the terminal and prints the exact per-run `workflow.log` path. It performs setup, policy recording, mimic expansion, VLM filtering, replay, LeRobot conversion, visualization, fine-tuning, and checkpoint validation. Use its `--skip-*` flags to omit optional stages, and `--headless` on a host without a display. The smoke fine-tune (500 steps on 3 recorded and 3 mimic demos) yields a checkpoint that succeeds in roughly 40% of its episodes, so checkpoint validation runs 10 episodes and the run exits 1 only when none succeeds; set `VALIDATE_EPISODES` for more or fewer, and `RECORD_EPISODES`, `MIMIC_EPISODES` or `FINETUNE_STEPS` for a stronger checkpoint.

VLM filtering grades each episode against the `annotate` block of the scene manifest (`arena/i4h_arena/scenes/manifest/<scene>.yaml`), which names the visible success criterion, the cameras to show, whether to judge the final state or the motion, and optionally a `state`, such as the probe touching the phantom, that must hold at a `min_fraction` of sampled instants; a scene without one is graded on its policy task's prompt. Fine-tuning needs no Weights & Biases account: PI0 logs there only with `--wandb` or `train.wandb: true` in its task manifest, and GR00T N1.5 logs to TensorBoard, and GR00T N1.6 and N1.7 print the training loss to the console without writing TensorBoard events.

## Profile a Workflow

With an AI agent, through the [`i4h-workflow-profile`](skills/i4h-workflow-profile/SKILL.md) skill:

```text
Profile surgical_reach_psm in rule-based mode with Nsight and tell me where the step time goes.
```

From the command line, with [Nsight Systems](https://developer.nvidia.com/nsight-systems) 2024.5 or newer:

```bash
RUN_DIR="$PWD/runs/surgical_reach_psm/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"
nsys profile --output "$RUN_DIR/profile" --trace=cuda,nvtx \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  ./run.sh surgical_reach_psm --rule-based --headless --episodes 1 --run-dir "$RUN_DIR" --nsys-range
```

`--nsys-range` opens the capture after `--nsys-warmup` steps (default 20), so the report holds only warm steps. `profile.json` beside the report records the workflow, mode and requested warmup, including runs without recording. This metadata describes the requested run; confirm the capture opened in the console output. Each step's policy inference is marked as `tick`, its environment step as `env.step`, and Isaac Lab's recorder inside that step as `record`. Teleop and replay run Isaac Lab's own tools and cannot be captured this way. The skill's [analysis reference](skills/i4h-workflow-profile/references/nsys-analysis.md) turns the report into a per-step cost table.

## Further Documentation

- See the [troubleshooting guide](TROUBLESHOOTING.md) for setup, policy-backend, determinism, and Docker failures.
- See the individual links in the [workflow catalog](#supported-workflows) for workflow-specific setup and usage.
- See [DESIGN.md](DESIGN.md) for the architecture and ownership rules.
- Use the repository skills under `skills/` for AI-agent workflows. Generic Isaac Sim scene, physics, camera, USD, rendering, and spatial-authoring work routes through the upstream skills selected by [`i4h-workflow-scene-edit`](skills/i4h-workflow-scene-edit/references/isaacsim-skill-routing.md).

