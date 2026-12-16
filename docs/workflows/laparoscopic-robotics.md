# Laparoscopic Robotics Workflows

Explore deformable anatomy with three instruments, measure tissue indentation with a STAR probe, or run a liver retraction task. For catheter navigation, see [Endoluminal Robotics](endoluminal-robotics.md).

[![Two graspers flank a central hook above the liver in the three-arm simulator](images/three-psm-chole-overview.png)](#three-psm-chole-exploration)

*Three PSM chole exploration in Isaac Sim. The camera was repositioned for this overview.*

## Workflows

These four workflows use [i4h Numerical Sim](https://github.com/isaac-for-healthcare/i4h-physics-simulation/tree/main/numerical_sim) with Newton. Each [workflow declaration](../../workflows/laparoscopic-robotics/) selects an [Arena environment](../../arena/i4h_arena/environments.py) and its control modes.

| Workflow | Environment | Control | Task |
| --- | --- | --- | --- |
| [`surgical_three_psm_chole`](#three-psm-chole-exploration) | `ThreePsmChole` | Keyboard | Explore life-size anatomy with two graspers and a hook. |
| [`surgical_coupled_poke`](#coupled-poke) | `CoupledPoke` | Rule-based | Indent a deformable block with a STAR probe. |
| [`surgical_coupled_poke_chole`](#coupled-poke) | `CoupledPokeChole` | Rule-based | Repeat the indentation task on enlarged liver anatomy. |
| [`liver_reach_retract`](#liver-reach-and-retract) | `LiverReachRetract` | Rule-based or checkpoint | Grasp, retract, hold and release a pinned liver patch. |

## Quick start

Complete [project setup](../../README.md#setup-from-the-command-line), then run one command from the repository root.

```bash
# Control three arms with the keyboard.
./run.sh surgical_three_psm_chole --teleop

# Run one scored episode on the tissue block.
./run.sh surgical_coupled_poke --rule-based --episodes 1 --presets newton
```

With an AI agent, ask it to open `surgical_three_psm_chole` for keyboard teleoperation or run one rule-based episode of `surgical_coupled_poke` and report the result.

## Three PSM chole exploration

Select one instrument at a time. The other arms hold their targets.

| Keys | Action |
| --- | --- |
| **1**, **2**, **3** | Select the left grasper, right grasper or hook. |
| **W/S**, **A/D**, **Q/E** | Move the selected tip. |
| **U/O**, **I/K**, **J/L** | Rotate the selected tip. |
| **F/V** | Close or open the selected grasper. |
| **Shift** | Hold to energize the selected hook. |
| **R** | Reset and discard the current attempt. |
| **Enter** | Accept and save the demonstration when recording. |

Recording is off by default. Run `./run.sh surgical_three_psm_chole --teleop --record` to capture demonstrations. Acceptance is an operator label. The scene has no surgical success criterion and supports keyboard input only.

**Physics and validation.** Two Cadiere graspers and a diathermy hook deform tissue without sending reaction forces back to the arms. The scene retains blood and bile but removes the abdominal wall and its contacts. Tissue mechanics are uncalibrated. Tissue and fluid stability without the cavity remains unqualified.

The viewport and synthetic keyboard callbacks were checked for tool visibility, motion, grip, energy, finite state and reset. Operator testing of grasping, cutting and recording/replay remains open.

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

## Liver reach and retract

[Prepare the offline snapshots](liver_reach_retract.md#setup-and-offline-snapshots) before running the reference policy. The grasper must complete the full reach, acquisition, retraction, hold and release sequence within 20 seconds.

```bash
./run.sh liver_reach_retract --rule-based --episodes 1
```

See the [liver guide](liver_reach_retract.md) for checkpoint evaluation and the [minimal RL example](liver_rl_minimal.md) for training.
