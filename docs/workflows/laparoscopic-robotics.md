# Laparoscopic Robotics Workflows

Explore deformable anatomy with three instruments or run a liver retraction task. For catheter navigation, see [Endoluminal Robotics](endoluminal-robotics.md).

## Workflows

Both workflows use [i4h Numerical Sim](https://github.com/isaac-for-healthcare/i4h-physics-simulation/tree/main/numerical_sim) with Newton. Each [workflow declaration](../../workflows/laparoscopic-robotics/) selects an [Arena environment](../../arena/i4h_arena/environments.py) and its control modes.

| Workflow | Environment | Control | Task |
| --- | --- | --- | --- |
| [`surgical_three_psm_chole`](#three-psm-chole-exploration) | `ThreePsmChole` | Keyboard or one or two MiniMou devices | Explore life-size anatomy with two graspers and a hook. |
| [`liver_reach_retract`](#liver-reach-and-retract) | `LiverReachRetract` | Rule-based or checkpoint | Grasp, retract, hold and release a pinned liver patch. |

## Quick start

Complete [project setup](../../README.md#setup-from-the-command-line), then run one command from the repository root.

```bash
# Control three arms with the keyboard.
./run.sh surgical_three_psm_chole --teleop

# Control the two graspers with a pair of MiniMou devices.
./run.sh surgical_three_psm_chole --teleop three_psm_minimou_dual
```

With an AI agent, ask it to open `surgical_three_psm_chole` for keyboard teleoperation or with two MiniMou devices.

## Three PSM chole exploration

| Liver retraction inside the cavity | Three-arm overview |
| --- | --- |
| ![A grasper lifts the liver to expose the gallbladder](images/three-psm-retraction.gif) | ![Three PSM arms moving above the abdominal wall](images/three-psm-arms.gif) |

The Kit viewport opens inside the abdominal cavity with the liver and both grasper tips in view. **Camera Light** starts in **Spot** mode at intensity **1000**. Kit uses RTX reflections on the steel instruments. In the **Three PSM** panel, select an arm and hold a motion button to move or rotate it. Use **Arm overview** to see all three arms and **Anatomy close-up** to restore the starting view. **Reset anatomy and arms** discards the current attempt.

The default keyboard controls one instrument at a time. The other arms hold their targets.

| Keys | Action |
| --- | --- |
| **1**, **2**, **3** | Select the left grasper, right grasper or hook. |
| **W/S**, **A/D**, **Q/E** | Move the selected tip. |
| **U/O**, **I/K**, **J/L** | Rotate the selected tip. |
| **F/V** | Close or open the selected grasper. |
| **Shift** | Hold to energize the selected hook. |
| **R** | Reset and discard the current attempt. |
| **Enter** | Accept and save the demonstration when recording. |

Recording is off by default. Run `./run.sh surgical_three_psm_chole --teleop --record` to capture demonstrations. Acceptance is an operator label. The scene has no surgical success criterion.

### MiniMou teleoperation

Install the optional Follou SDK from a local checkout into the Arena environment.
The SDK needs a compatible native library and permission to open the USB serial devices.
Close other applications using the devices before launching.

```bash
uv pip install --python arena/.venv/bin/python /path/to/follou-sdk

# One handle, starting on the left grasper
./run.sh surgical_three_psm_chole --teleop three_psm_minimou

# Two handles, controlling the left and right graspers simultaneously
./run.sh surgical_three_psm_chole --teleop three_psm_minimou_dual
```

Move and rotate each handle to drive its tip. Squeeze to close the grasper.
The **Three PSM** dropdown and **1/2/3** select the left grasper, right grasper or hook.
With one handle, the selection controls that handle. With two, the selection controls the **right handle**.

| Selection | Left handle | Right handle |
|---|---|---|
| Left grasper | Right grasper | Left grasper |
| Right grasper (default) | Left grasper | Right grasper |
| Diathermy hook | Left grasper | Hook |

Changing instruments reanchors the affected handles. An unassigned grasper holds its grip.

Release fully before squeezing to energize the hook. Release to stop.
With two handles, SDK discovery order determines left and right. Press **X** to swap them.
Force feedback is disabled.

Panel motion, grip, hook energy and **Stop motion** pause the connected handles. Use **Resume MiniMou** or **Space** to return control to the handles.

Hold **Left Ctrl** to reposition the handles or press **Space** to pause and resume input.
Both leave the simulation running with grips held and hook energy off. Motion reanchors
on resume. **R** resets the attempt. Add `--record` and press **Enter** to accept a
demonstration. Both modes use the same 24 action channels as the keyboard.

**Physics and validation.** Two Cadiere graspers and a diathermy hook deform tissue without sending reaction forces back to the arms. The abdominal wall is a static collision surface for the liver, fat, gallbladder, blood and bile. Tissue mechanics are uncalibrated.

The viewport and synthetic keyboard callbacks were checked for tool visibility, motion, grip, energy, finite state and reset. Operator testing of grasping, cutting and recording/replay remains open.

## Liver reach and retract

[Prepare the offline snapshots](liver_reach_retract.md#setup-and-offline-snapshots) before running the reference policy. The grasper must complete the full reach, acquisition, retraction, hold and release sequence within 20 seconds.

```bash
./run.sh liver_reach_retract --rule-based --episodes 1
```

See the [liver guide](liver_reach_retract.md) for checkpoint evaluation and the [minimal RL example](liver_rl_minimal.md) for training.

## Acknowledgments and citations

The laparoscopic workflows build on the original surgical workflows, which originated from the ORBIT-Surgical framework. We thank the [ORBIT-Surgical](https://doi.org/10.1109/ICRA57147.2024.10611637) and [SuFIA-BC](https://doi.org/10.1109/ICRA55743.2025.11127797) teams for their contributions. If you use assets from the original workflows in your research, please cite both papers.

```bibtex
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
