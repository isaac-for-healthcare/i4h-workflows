# Laparoscopic Robotics Workflows

These workflows use dVRK PSM or STAR robots, or a virtual grasper on a Numerical Sim liver, for laparoscopic manipulation and instrument positioning.

## Workflows

Each workflow is an [IsaacLab-Arena](https://github.com/isaac-sim/IsaacLab-Arena) environment run by Arena's policy runner with an i4h rule-based policy, declared in [`workflows/laparoscopic-robotics/`](../../workflows/laparoscopic-robotics/). The environment classes live in [`i4h_arena.environments`](../../arena/i4h_arena/environments.py) and the policies in [`i4h_arena.policies`](../../arena/i4h_arena/policies/).

| Workflow | Demonstration | Environment (class, name) | Rule-based policy (`i4h_arena.policies.`) |
| --- | --- | --- | --- |
| `surgical_reach_psm` | One dVRK PSM reaches a target. | `PsmReach`, `psm_reach` | `reach.CartesianReachPolicy` |
| `surgical_reach_dual_psm` | Two dVRK PSM arms reach separate targets in parallel. | `DualPsmReach`, `dual_psm_reach` | `reach.CartesianReachPolicy` |
| `surgical_reach_star` | A STAR arm reaches a target. | `StarReach`, `star_reach` | `reach.CartesianReachPolicy --duration_s 0.01` |
| `surgical_three_psm_chole` | Three PSM arms manipulate life-size chole anatomy. | `ThreePsmChole`, `three_psm_chole` | Keyboard teleoperation |
| `surgical_coupled_poke` | A STAR probe indents a deformable tissue block. | `CoupledPoke`, `coupled_poke` | `coupled_poke.CoupledPokePolicy` |
| `surgical_coupled_poke_chole` | A STAR probe indents the original enlarged liver anatomy. | `CoupledPokeChole`, `coupled_poke_chole` | `coupled_poke.CoupledPokePolicy` |
| `surgical_lift_block` | A dVRK PSM grasps and lifts a peg-transfer block. | `PsmBlock`, `psm_block` | `lift.CartesianLiftPolicy` |
| `surgical_lift_needle` | A dVRK PSM grasps and lifts a suture needle. | `PsmNeedle`, `psm_needle` | `lift.CartesianLiftPolicy` |
| `surgical_lift_needle_organs` | A dVRK PSM lifts a suture needle from an organ bed. | `PsmNeedleOrgans`, `psm_needle_organs` | `lift.CartesianLiftPolicy --position_tolerance 0.07` |
| `liver_reach_retract` | A virtual grasper reaches, acquires, retracts, holds and releases a pinned liver patch ([guide](liver_reach_retract.md)). | `LiverReachRetract`, `liver_reach_retract` | `liver.LiverReferencePolicy` |

A reach or lift episode succeeds when every tool tip is within its radius of the sampled target (1 cm, STAR 3 cm) or when the object is lifted above its success height, and ends then or at its 5 s time-out. A `liver_reach_retract` episode succeeds on the full reach, acquire, retract, hold and release cycle within its 20 s deadline; see its [guide](liver_reach_retract.md).

The rule-based lift holds the arm still for 0.5 s, then waits up to 1 s for the object to settle, that is, for its speed to fall below 1 cm/s or for it to stay within 1 mm of one point for 0.2 s, before it approaches, descends onto, grasps and lifts the object. When the approach and descent arrive on schedule, the lift starts by 3.5 s, inside the 5 s time-out, even for an object that never settles. The policy logs a `lift:` warning when the object did not settle (with its speed and how far it moved), when a phase has not arrived 1 s after its schedule, and when a lift leaves the object behind.

## Demonstrations

Open the preview to view the animated demonstration.

| Rule-based workflow evaluations |
| :---: |
| [![Laparoscopic robotics workflow evaluations](images/surgical-workflows.png)](images/surgical-workflows.gif) |

Note: Complete the [project setup](../../README.md#setup-from-the-command-line) before you begin.

## Run with an AI Agent

Paste any prompt into Claude Code, Codex, or the repository's [Local Agent](../../local-agent/README.md):

```text
Run surgical_reach_psm in rule-based mode for 1 episode.

Run surgical_reach_dual_psm in rule-based mode for 1 episode.

Run surgical_reach_star in rule-based mode for 1 episode.

Run surgical_lift_block in rule-based mode for 1 episode.

Run surgical_lift_needle in rule-based mode for 1 episode.

Run surgical_lift_needle_organs in rule-based mode for 1 episode.
```

The agent runs the selected workflow, verifies the episode result, and inspects its recorded artifacts.

## Run from the Command Line

Run from the repository root with `./run.sh`, which runs the rule-based policy under Arena's policy runner:

```bash
# Reach a target with one dVRK PSM for 3 episodes and record them to runs/psm_reach/demos.hdf5.
./run.sh surgical_reach_psm --rule-based --episodes 3 --record runs/psm_reach/demos.hdf5
```

Swap in the other workflow names from the table; `liver_reach_retract` first needs the offline snapshots its [guide](liver_reach_retract.md#setup-and-offline-snapshots) prepares. Common additions:

- `--headless` runs without the viewport; `--seed N` fixes the randomization; `--presets newton` runs on Newton. The run logs `[i4h] physics backend: newton`, and a recording's `run.json` and HDF5 `env_args` (and the run's `metrics/` files) store it as `physics_preset` and `physics_backend`.
- On DGX Spark (GB10), the plain needle's rule-based lift (`surgical_lift_needle --rule-based`) under the default PhysX preset ran to its 5 s time-out in the default run (seed 42) up to v0.10.0-rc4, while seeds 0 to 9 lifted the needle (NVBug 7233927, split from NVBug 7192053). The jaws closed on the needle on schedule and lifted it 28 mm, then it fell out of them (`lift: ... the grasp is not holding it`).
- The cause was the needle's PhysX depenetration speed. The jaws close to 0.09 rad, where their pads stand 1.60 to 1.67 mm apart over the 0.4 mm of their tips that reach the needle's 1.65 mm wire, so the grasp is an overlap of about 0.1 mm. PhysX resolved it by moving the 0.13 g needle at up to 1 m/s, 5 mm per solver step, and the needle rattled between the pads instead of resting in them, on every host; at seed 42 on the GB10 it was thrown out. The needle and the organ-bed needle now allow that correction 0.1 m/s (`NEEDLE_MAX_DEPENETRATION_VELOCITY`), 0.5 mm per solver step.
- With that value, at v0.10.0-rc4 with PhysX, the needle lifts on DGX Spark for seeds 0 to 9 and 42 (11 of 11; 10 of 11 before), on DGX Station GB300 for seeds 0 to 19 and 42 (21 of 21, as before) and on x86 (L40S and A40) for seeds 0 to 9 and 42 (11 of 11 each, as before). In every one of those runs it is at rest between the pads within 0.1 s of the lift's start; before, it was still moving 0.2 s into the lift in 5 to 8 of each host's runs. The organ-bed needle lifts for seeds 0 to 19 20 of 20 times on DGX Station (19 of 20 before) and on an x86 L40S (20 of 20 before too, with the needle still moving 0.2 s into the lift in 13 runs before and 4 after).
- The rule-based lifts run a fixed approach, grasp and lift schedule and do not retry a grasp that slips, so they do not lift every start pose. A grasp that is marginal for a start pose can hold on one host and slip on another, because GPU PhysX contact is not bit-identical across GPU architectures, so which seeds fail can differ between hosts. Compare success rates over many seeds, not one seed's outcome across hosts (NVBug 7089506; the DGX Spark PhysX needle lift was NVBug 7233927).
- Before the move to Arena's policy runner, QA's seeds 0 to 19 with PhysX lifted the needle 19 of 20 times on an x86 A40 and 18 of 20 on DGX Station GB300, each host failing different seeds, and lifted the block and organ-bed needle all 20 times. Those runs mapped seeds to start poses differently and ended on a 0.5 s check after the lift, so their failing seeds do not carry over and their rates are only a guide: episodes now end on the success term at any step up to the 5 s time-out, and on the current runner, with PhysX, seeds 0 to 19 lifted the needle and the block 20 of 20 times each on an x86 RTX PRO 6000 and the needle 20 of 20 times on DGX Spark (NVBug 7192053); other hosts and the organ-bed needle have not been measured over these seeds.
- Without a mode, `./run.sh surgical_reach_psm` holds the arm still to look at a scene.
- `./run.sh show surgical_reach_psm --rule-based` prints the policy-runner command instead of running it.
- Each run writes per-episode results to `outputs/<time>/episode_results_rank0.jsonl` in its run directory, `runs/<workflow>/<time>/` unless `--run-dir` names one, and prints how many episodes succeeded. Recordings use the Isaac Lab dataset format and keep every episode with its `success` flag.

Replay a recording with Isaac Lab's `replay_demos.py`:

```bash
./run.sh surgical_reach_psm --replay runs/psm_reach/demos.hdf5
```

Replay restores each episode's initial scene state and steps its recorded actions. Reach targets are sampled commands rather than scene state, so a replayed reach drives the same arm motion toward a newly sampled target. A replay is not recorded: `run.sh` refuses `--record` with `--replay`.

## 📚 Citations

This workflow originated from the [ORBIT-Surgical](https://orbit-surgical.github.io/) framework. If you use it in academic publications, please cite:

```text
@inproceedings{ORBIT-Surgical,
  author={Yu, Qinxi and Moghani, Masoud and Dharmarajan, Karthik and Schorp, Vincent and Panitch, William Chung-Ho and Liu, Jingzhou and Hari, Kush and Huang, Huang and Mittal, Mayank and Goldberg, Ken and Garg, Animesh},
  booktitle={2024 IEEE International Conference on Robotics and Automation (ICRA)},
  title={ORBIT-Surgical: An Open-Simulation Framework for Learning Surgical Augmented Dexterity},
  year={2024},
  pages={15509-15516},
  doi={10.1109/ICRA57147.2024.10611637}
}

@inproceedings{SuFIA-BC,
  author={Moghani, Masoud and Nelson, Nigel and Ghanem, Mohamed and Diaz-Pinto, Andres and Hari, Kush and Azizian, Mahdi and Goldberg, Ken and Huver, Sean and Garg, Animesh},
  booktitle={2025 IEEE International Conference on Robotics and Automation (ICRA)},
  title={SuFIA-BC: Generating High Quality Demonstration Data for Visuomotor Policy Learning in Surgical Subtasks},
  year={2025},
  pages={4534--4541},
  publisher={IEEE},
  doi={10.1109/ICRA55743.2025.11127797}
}
```

## Three PSM chole exploration

![Rendered three-PSM chole scene with two lateral graspers and a central hook](images/three-psm-chole-overview.png)

Visible Kit capture from the interactive workflow on 2026-12-11. The perspective
camera was moved for this overview; scene layout and physics were unchanged.

`./run.sh surgical_three_psm_chole --teleop` opens a life-size medium chole
scene with two Cadiere graspers and a diathermy hook. The abdominal cavity and
its contact systems are removed. The tissue mechanics are not calibrated and
this interactive scene has no surgical success criterion. It uses one-way
coupling: tools deform tissue, without reaction feedback to the arms. The
medium case retains its blood and bile systems.

Cavity removal changes physics as well as display: tissue and blood/bile no
longer collide with the abdominal wall, and fluids retain only their remaining
contacts and bounds. This is an intentional exploration setting; cavity-free
tissue/fluid stability has not been qualified. The visible view was inspected with all three tool tips and the liver present.
Synthetic keyboard callbacks verified selected-arm target motion, grip/energy
channels, finite state and reset. Operator checks of contact grasping, actual
hook cutting and recording/replay remain required; these checks do not qualify
physical devices or training data.

Use **1/2/3** to select the left grasper, right grasper or hook. **W/S, A/D,
Q/E** move the selected tip; **U/O, I/K, J/L** rotate it. **F/V** close/open
a selected grasper, and holding **Shift** energizes the selected hook. **R**
resets the scene. The teleop session runs without recording by default.
This workflow currently supports keyboard input; MiniMou is not integrated.

To record, run `./run.sh surgical_three_psm_chole --teleop --record` and press
**Enter** to accept and save the current demonstration, then begin a new one.
**R** discards the current attempt and resets. Acceptance is the operator's
label; it does not establish surgical task success or qualify the data for training.

## Coupled poke

These Newton-only tasks share the physics package's STAR robot, 6 mm spherical
probe and measured-indentation controller. Success requires 3 mm ±1.5 mm tissue
indentation for 0.5 seconds, lateral error below 6 mm and tip-to-patch distance
below 12 mm. The control rate is 30 Hz and the episode limit is 150 steps.
The chole workflow uses the shared original enlarged `chole` profile, retaining
its cavity contacts, robot configuration and tissue patch. It applies no local
life-size or cavity-free overrides.

```bash
./run.sh surgical_coupled_poke --rule-based --episodes 10 --presets newton
./run.sh surgical_coupled_poke_chole --rule-based --episodes 10 --presets newton
```

The published STAR asset loads by default; `I4H_STAR_USD` selects a local copy.
The workflow needs the matching numerical package revision and production tissue
data. Actions are three normalized XYZ velocities, with fixed tool orientation.
A zero action holds the current target. Contact reactions feed back to the arm.

Final-revision scripted qualification remains outstanding for both Arena workflows:
eager and CUDA-graph runs with two environments, at least 9/10 successful episodes,
per-episode termination checks, contact/reaction and selected-reset checks, and
visual inspection. Earlier experiments and results from other robots or anatomy
setups do not establish acceptance of these workflows. See the physics package's
[Coupled poke README](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/main/numerical_sim/examples/coupled_poke/README.md)
for native Isaac Lab commands and the training gate.
