# Endoluminal Robotics Workflows

Workflows for navigation and intervention through luminal anatomy.

## Workflows

| Workflow | Demonstration | How it runs |
| --- | --- | --- |
| `endoluminal_navigation` | Navigate a catheter and movable C-arm with a live fluoroscopy view. | IsaacLab-Arena environment `EndoluminalNavigation` (`endoluminal_navigation`): scripted sweep, fluoroscopy check, keyboard teleop, replay, GR00T N1.7 policy ([commands](#run-from-the-command-line)) |
| `endoluminal_navigation_arm` | The same navigation with the catheter drive carried on a Franka Panda flange. | IsaacLab-Arena environment `EndoluminalNavigationArm` (`endoluminal_navigation_arm`): the same commands |
| `endoluminal_aorta_fluoroscopy` | A catheter in a static Numerical Sim aorta under a fixed XY fluoroscopy detector. | IsaacLab-Arena environment `EndoluminalAortaFluoroscopy` (`endoluminal_aorta_fluoroscopy`): unscored scripted sweep ([commands](#static-numerical-aorta)) |

The two navigation environments drive the same catheter to the same goal and accept the same four velocity channels; the arm holds the drive unit rather than being commanded through it. The arm scene spawns a rigid articulation, so it runs the numerical solver with two-way MJWarp coupling instead of the rod-only one, which costs throughput.

## Demonstrations

| `endoluminal_navigation` |
| :---: |
| ![C-arm viewport beside the live fluoroscopy panel](images/endoluminal_navigation_fluoroscopy_session.webp) |

The viewport carries the C-arm, table and patient; the fluoroscopy panel carries the detector image and the controls that drive it. An [animated capture](images/fluoroscopy_catheter_navigation.gif) shows a C-arm sweep in motion.

Note: Complete the [project setup](../../README.md#setup-from-the-command-line) before you begin.

## Run with an AI Agent

Paste any prompt into Claude Code, Codex, or the repository's [Local Agent](../../local-agent/README.md):

```text
Run the endoluminal_navigation sweep for 1 episode without patient CT data.

Segment the aorta from sample s0011 CT using NV-Segment and export a patient twin.
Run the endoluminal_navigation fluoroscopy check with it.

Start endoluminal_navigation keyboard teleop with the prepared s0011 patient twin.
```

## Run from the Command Line

Run both navigation workflows with `./run.sh` from the repository root. It runs each mode as an IsaacLab-Arena environment with Arena's policy runner, or with Isaac Lab's `record_demos.py` and `replay_demos.py`. [`workflows/endoluminal-robotics/endoluminal_navigation.yaml`](../../workflows/endoluminal-robotics/endoluminal_navigation.yaml) declares the modes and runs the catheter on Newton. Each run opens a Kit window unless you pass `--headless`. Add `show` after `./run.sh` to print the commands instead of running them. Swap in `endoluminal_navigation_arm` for the arm-borne drive.

### Catheter solver

Both navigation workflows use the Numerical Sim solver from [i4h-physics-simulation](https://github.com/isaac-for-healthcare/i4h-physics-simulation). `--catheter-backend numerical` remains a compatibility alias. The legacy backend is retired and rejected before launch.

Mounted navigation aligns each arm/cart and flange to its own patient, retaining the 11 cm sheath and 45 degree introducer tilt. It also supports the procedural demonstration without a patient twin. Numerical mounted navigation uses eight constraint iterations; compatible checkpoint qualification is reported separately.

- Give `--patient-twin` once to share one patient, or once per environment to preserve the supplied patient order. Patients may have different topology and catheter lengths; the batch shares a catheter segment count and padded storage capacities.
- Fresh recordings store numerical continuation schema 2: episode-specific patient identity, physical configuration, padded layout, numerical/controller state and renderer history. Select an episode from a mixed-patient recording with `--replay <file> --episode N`; it reconstructs that episode alone with its recorded padded layout.
- Replay requires the original Numerical Sim revision, Workflows source, configuration and anatomy. Legacy, metadata-less and older numerical recordings require their original compatible release. Workflows `c9d00786` with its physics `v0.10.0-rc5` pin is the last supported legacy reference. Offline HDF5 inspection, annotation and conversion remain available.
- Both maintained navigation RL profiles select numerical. Evaluate checkpoints on their compatible solver and image configuration; matching action dimensions alone does not qualify older checkpoints.

The numerical solver is configured in `arena/i4h_arena/envcfg/endoluminal_navigation/numerical.py` from the shared `CatheterRodSpec`. See [Profiling with Nsight Systems](endoluminal-profiling.md) for phase attribution.

For numerical iteration experiments, these environment variables override the embodiment's `CatheterRodSpec` values:

Free numerical navigation uses 16 contact coupling iterations with one vessel sweep, one pre-sweep and one containment pass. Mounted numerical navigation retains four vessel sweeps, four pre-sweeps and two containment passes with its eight contact coupling iterations. The free-catheter reduction was measured on s0011 only; it does not qualify other anatomies or reduced mounted-arm budgets. Physics-owner sign-off and additional anatomy qualification remain required before broad reliance on the reduced budget.

| Environment variable | Spec field | Accepted values |
| --- | --- | --- |
| `I4H_CATHETER_CONTACT_ITERATIONS` | `contact_coupling_iterations` | Integer ≥ 1 |
| `I4H_CATHETER_VESSEL_SWEEPS` | `vessel_sweeps` | Integer ≥ 1 |
| `I4H_CATHETER_VESSEL_PRE_SWEEPS` | `vessel_pre_sweeps` | Integer ≥ 0 |
| `I4H_CATHETER_CONTAINMENT_PASSES` | `containment_passes` | Integer ≥ 1 |

`I4H_CATHETER_CONTACT_ITERATIONS` overrides the selected numerical embodiment's contact count, including the arm's value of 8. Unset it to restore the authored default. Overrides apply when building the solver; invalid numerical overrides raise an error naming the variable.

`scripts/profile_navigation_backends.py` saves the effective counts from the built solver configuration in each result's `numerical_iterations` object. Numerical runs without a vessel use one contact iteration and report `null` for the absent vessel and containment systems. Historical legacy comparisons require a compatible older checkout selected with `--repo-root`.

### Procedural demonstration

Exercise every channel once without patient data: settle, advance, hold, rotate, bend and unbend the tip, retract, then orbit the C-arm out and back.

```bash
# The fluoroscopy panel opens beside the viewport.
./run.sh endoluminal_navigation --mode demo
```

This uses a procedural patient shape, synthetic fluoroscopy, and the default physics settings. The catheter still runs on the catheter solver, but with no vessel to contain it, so the episode has no goal and ends after the sweep's 192 steps. The demo and the fluoroscopy validation are sweeps rather than navigation, so `run.sh` reports how many episodes they ran, not how many reached the target, also with a patient twin.

### Patient CT

Patient preparation preserves the source CT grid. Bundles contain native
`volume.npy` + `volume.yaml`, aorta labels, centerlines, and USD; the workflow owns
world placement and sensor-simulation owns HU → μ conversion. NIfTI, DICOM CT,
and existing volume artifacts are supported; see the [preparation examples](../../tools/patient_twin/README.md).

```mermaid
flowchart LR
    CT["CT"] --> P["Segment + export native bundle"]
    P --> W["Place patient in simulator"]
    P --> S["Map HU → μ and render with full affine"]
    W --> N["Catheter navigation + fluoroscopy"]
    S --> N
```

Download the public [TotalSegmentator small dataset](https://zenodo.org/records/10047263) (3.2 GB) and prepare subject `s0011`:

```bash
mkdir -p ./data/TotalSegmentator

curl -L --fail --show-error \
  "https://zenodo.org/records/10047263/files/Totalsegmentator_dataset_small_v201.zip" \
  -o ./data/Totalsegmentator_dataset_small_v201.zip

unzip -q ./data/Totalsegmentator_dataset_small_v201.zip -d ./data/TotalSegmentator
./tools/patient_twin/run.sh --source nvsegment \
  --input ./data/TotalSegmentator/s0011/ct.nii.gz --classes aorta \
  --bundle-root /path/to/NV-Segment-CTMR/NV-Segment-CTMR \
  --output ./data/patient_twins/s0011_aorta
```

Preparation calls `patient_digital_twin.__main__` to run NV-Segment inference on the CT,
extract the requested meshes and missing vessel centerlines, and export the complete
`patient_twin.yaml` bundle. The dataset's supplied masks are not used. CT and navigation
artifacts retain the source scan frame, units, and array order. `PatientTwin` converts
them to patient LPS millimetres once on load, so named C-arm views, the catheter path,
and the renderer agree regardless of how the scan stores its axes. Orthogonal oblique
scans are supported; sheared grids need explicit resampling before centerline extraction.
Bundles from the earlier workflow pipeline (schema 1) are no longer read; rebuild them.

Install the optional backend with `uv sync --project tools/patient_twin --extra nvsegment`
and prepare the source checkout and checkpoint following the
[patient pipeline guide](https://github.com/isaac-for-healthcare/i4h-digital-twin/blob/main/patient-digital-twin/README.md).
Inference uses imports in the current environment; `--python` optionally selects a separate one. Use `--source nvgenerate --source-root /path/to/NV-Generate-CTMR`
without `--input` to generate paired CT/anatomy. See the [builder setup](../../tools/patient_twin/README.md)
for the pinned library and local development override. Always choose a new output directory.

The IL dataset and the RL stages below use subjects `s0058`, `s0223` and `s0250`. Build them the same way, adding `--allow-disconnected-centerline`:

```bash
for subject in s0058 s0223 s0250; do
  ./tools/patient_twin/run.sh --source nvsegment \
    --input "./data/TotalSegmentator/${subject}/ct.nii.gz" --classes aorta \
    --bundle-root /path/to/NV-Segment-CTMR/NV-Segment-CTMR \
    --allow-disconnected-centerline \
    --output "./data/patient_twins/${subject}_aorta"
done
```

NV-Segment leaves the `s0058` aorta centerline in two pieces, of 164 and 15 nodes, 66.4 mm apart at the nearest. Without the flag the builder refuses that twin ("Navigation centerline for aorta is disconnected (2 components)"). With it, the build prints a warning and records the count as `quality.centerline_components` in `patient_twin.yaml`.
The numerical solver builds the vessel wall from the connected piece the catheter route runs through and logs a warning giving how many nodes it leaves out and how far away they are. It never stitches disconnected pieces. `s0223` and `s0250` give one piece each, so the flag changes nothing for them. These counts come from an NV-Segment-CTMR output per subject saved in October 2026, and a fresh inference with the command above at twin `a01431d` gave the same counts; check `quality.centerline_components` in your own build.

Pass the generated manifest to any command with `--patient-twin`:

```bash
./run.sh endoluminal_navigation --mode demo --patient-twin ./data/patient_twins/s0011_aorta/patient_twin.yaml
```

With a twin, an episode succeeds when the catheter tip reaches the distal end of the vessel centerline and holds there, and times out after 600 steps. Patient-CT fluoroscopy renders with Slang on CUDA or Vulkan; see [Fluoroscopy device](#fluoroscopy-device).

### Fluoroscopy device

Patient runs default to `--fluoro-device auto`, which renders on CUDA after a successful preflight and falls back to Vulkan otherwise; `--fluoro-device cuda` or `vulkan` picks one. CUDA needs the CUDA Toolkit's NVRTC on the host ([TROUBLESHOOTING.md](../../TROUBLESHOOTING.md#failed-to-create-device-from-slang-fluoroscopy)). The online RL profiles render on CUDA.

Each run prints the renderer's frame time when the simulation stops, and every 500 frames during a long run. It leaves out the first 10 frames, which compile shaders and allocate. A frame is one render of every environment, timed until its pixels are complete on the simulation GPU; the navigation scenes render at 1024 px with DSA and the cinematic look, one frame every other control step:

```text
[fluoroscopy] frame time on cuda at close: 10.52 ms per frame (max 11.17 ms) over 88 frames of 1 env, after 10 warm-up frames
```

On an otherwise idle NVIDIA RTX PRO 6000 Blackwell Workstation Edition (driver 595.112.07, x86_64) with a 1-environment `--mode demo --seed 0` run of a patient twin (CT of 311 x 311 x 431 voxels), CUDA took 10.5 to 10.6 ms per frame and Vulkan 42.5 to 45.2 ms over three runs each, so Vulkan takes about **4 times** as long. Vulkan hands each frame to PyTorch through the host; CUDA keeps it on the GPU. Before the per-frame host round trips and synchronizes were removed (NVBug 7202940), the same runs took 21.0 to 21.8 ms on CUDA and 50.0 to 51.5 ms on Vulkan (about 2.3 times). Other GPUs and hosts give other figures.

The two devices do not produce bit-identical frames, and the catheter drawn into each frame changes it more than the device does, so compare the devices only along the same catheter path. Record the same scripted run on each device, for example `--mode demo --seed 0 --record` with `--fluoro-device cuda` and then `vulkan`, and check that the two recordings' `diagnostics/tip_world_m` are identical before comparing their `obs/fluoroscopy_attenuation` frames:

```bash
arena/.venv/bin/python - <cuda-run>/demos.hdf5 <vulkan-run>/demos.hdf5 <<'EOF'
import sys, h5py, numpy as np
a, b = (h5py.File(path)["data/demo_0"] for path in sys.argv[1:])
print("same tip path:", np.array_equal(a["diagnostics/tip_world_m"], b["diagnostics/tip_world_m"]))
x, y = a["obs/fluoroscopy_attenuation"][:], b["obs/fluoroscopy_attenuation"][:]
d = np.abs(x - y).reshape(len(x), -1)
print(f"largest per-frame mean {d.mean(axis=1).max():.2e}, largest pixel {d.max():.2e}")
EOF
```

On pairs with the same tip path, a CUDA and a Vulkan recording differed by a per-frame mean absolute difference of at most 1.1e-7 and by at most 2.4e-4 in any pixel, on a signal that averages 0.14, and two recordings on one device were bit-identical. Along the same catheter path, expect the devices to agree within a per-frame mean absolute difference of at most **1e-4** and a largest pixel difference of at most **1e-3**; a larger difference there is a renderer difference worth reporting.
These bounds do not apply when the tip paths differ, because the pixels around the catheter change with it: a CUDA run whose tip drifted by 0.037 mm differed from a Vulkan run by 6.9e-6 in per-frame mean but 1.2e-2 in a single pixel, and paths further apart differ more. Record such a pair again rather than judging the renderer by it.

### Keyboard teleoperation

Drive the catheter with Isaac Lab's `record_demos.py`. Teleoperation captures no dataset by default. Add `--record` to save successful demonstrations to `demos.hdf5` in the run directory, or `--record <path>.hdf5` to choose a file. Without `--episodes`, the session stays open until stopped; an explicit count stops after that many successful episodes even when capture is disabled. Patient runs default to `--fluoro-device auto`, which selects CUDA after a successful preflight and logs a Vulkan fallback otherwise. Explicit `--fluoro-device cuda` fails with a diagnostic when unavailable. Replay uses the recorded device when present, Vulkan for older native recordings, or an explicit `--fluoro-device` override.

```bash
./run.sh endoluminal_navigation --teleop --episodes 1 \
  --patient-twin ./data/patient_twins/s0011_aorta/patient_twin.yaml
```

Click inside the Isaac window before using the keyboard. The fluoroscopy window provides image, C-arm view, velocity, and brightness controls; its velocity slider sets the insertion speed.

With `--catheter-backend numerical`, the **Endoluminal Solver** panel also opens.
With a patient vessel, the free numerical catheter starts with 16 contact
iterations; the panel does not change that default. The mounted numerical arm retains
8, and a scene without a vessel retains 1. Launch-time iteration overrides, when
available, are reflected in the panel's active values.
It shows physics/control rates and the effective substep timestep. Edit physics
substeps, constraint iterations, contact passes per iteration, or vessel sweeps
per iteration, then click **Apply and reset**. Changes take effect together at the next
control step; resume the simulation if paused. The physics graph is recaptured
and all environments reset to prepare a fresh settled start. Values apply to all environments
for this session, including subsequent model rebuilds. **Reload active values**
discards unsubmitted edits. Contact and vessel controls appear only with a vessel.
While the solver is stopped, rebuilding or closed the panel keeps its last readout,
and **Apply and reset** reports that the solver is not running.
Tune in teleop without `--record` or an episode limit, after initial settling;
recording and episode-limited sessions reject solver changes. If settling fails,
the previous live and persisted settings and saved settled start are restored.
The reset completes once and returns fresh observations with a manual episode
termination and zero reward; the action sampled before the reset is discarded.
Teleop clears device and success history before sampling another action. A rejected
preparation that never starts a reset preserves the running episode and its action.
These controls do not change
the 120 Hz physics rate, control decimation, material parameters, or settling tolerance.

The panel's **Performance** section averages the latest 30 measured control steps.
Physics time uses completed CUDA events around render-free simulation calls
(CPU wall time on CPU). It shows milliseconds per physics step and per control
step, excluding rendering and the teleop rate limiter's sleep. CUDA timing includes
host dispatch gaps; it is not the sum of isolated kernel durations. `env.step`
wall time includes rendering and observations; actual control Hz also reflects
time spent outside `env.step`, including the teleop limiter (30 Hz by default).
The first five control steps after opening or changing settings, paused simulation
calls, and reset/settling batches are excluded from the physics averages.

| Keys  | Action                                              |
| ----- | --------------------------------------------------- |
| W / S | Insert / retract catheter                           |
| A / D | Rotate catheter                                     |
| Z / C | Steer the tip: curl the distal bend either way      |
| Q / E | Fine C-arm rotation                                 |
| 1 – 4 | C-arm view presets: AP, LAO-45, Lateral, RAO-30     |
| X     | Toggle the simulated contrast (DSA) view            |
| R     | Reset the catheter and C-arm to their initial state |
| L     | Clear a stuck keyboard command                      |

Without a patient twin there is no centerline, so no demonstration can succeed and none is stored. To teach recovery with IL, collect demonstrations that show a successful correction from a wrong branch.

### Fluoroscopy validation

Check that moving the C-arm changes the fluoroscopy image. The policy orbits the C-arm out and back and prints `[fluoroscopy] C-arm sweep PASS` or `FAIL` with the largest mean frame change it saw; that line, not the run summary, is the check's result:

```bash
./run.sh endoluminal_navigation --mode validate_fluoroscopy \
  --patient-twin ./data/patient_twins/s0011_aorta/patient_twin.yaml
```

### Recording and replay

Add `--record` to record a run's episodes into `demos.hdf5` in its run directory, or `--record <path>.hdf5` to choose the file. Recordings, from either tool, store Isaac Lab's actions and states plus what the [converter](../../tools/dataset/i4h_tools/dataset/cli.py) reads: the procedure state as `obs/joint_pos`, the fluoroscopy frame at 256 px as `obs/fluoroscopy` with its display-independent signal as `obs/fluoroscopy_attenuation`, and the rod's tip and root positions, distance to the target, and containment under `diagnostics/`. Each step pairs the action with the state and frame it was chosen from, as Isaac Lab records; recordings made with the earlier `run.sh` launcher stored the state after the action, one control step later.

Replay a recording with Isaac Lab's `replay_demos.py`, against the patient twin it was recorded with. Add `--episode N` to replay one episode:

```bash
./run.sh endoluminal_navigation --replay runs/endoluminal_navigation/<run>/demos.hdf5 \
  --patient-twin ./data/patient_twins/s0011_aorta/patient_twin.yaml
```

Use the same software revision, patient twin and host to record and replay a scripted demo. At each step, the catheter tip must stay within **0.1 mm** of its recorded position. A larger deviation indicates a replay regression. A replay that is not bit-exact can still meet this tolerance. Contact can increase small differences in GPU calculations.

Schema-2 numerical replay validates the episode's source, configuration, anatomy, shapes and dtypes before restoring its complete initial state. Selected replay preserves the recording's padded storage layout even when other patients are unavailable. Renderer/RNG and C-arm history are restored per environment. Legacy and older numerical recordings require their original compatible release.

Before each step, `run.sh` samples the catheter tip position. At the end of each episode, it compares these positions with `diagnostics/tip_world_m` in the recording. The following example shows how `run.sh` reports the maximum deviation.

```text
[replay] demo_0: tip deviates at most 0.0186 mm from diagnostics/tip_world_m (step 126) over 192 of 192 recorded steps, within the 0.1 mm replay tolerance
```

`run.sh` saves the replayed tip paths in `replay_tip_world_m.npz` in the run directory, with one array per episode. If the recording has no `diagnostics/tip_world_m` data, `run.sh` reports that it could not check the path. The `--record` option does not apply to `--replay`.

The table shows the maximum tip deviation for each scripted demo. The tests used `v0.10.0-rc4` with the [legacy replay fix](https://github.com/isaac-for-healthcare/i4h-workflows/pull/401) and Newton `1.9.0rc1`. Each test used the same host for recording and replay.

| Workflow | Catheter solver | Test hardware | Maximum tip deviation |
| --- | --- | --- | --- |
| `endoluminal_navigation` | numerical | NVIDIA L40S, DGX Station (GB300), DGX Spark (GB10) | 0.0000 mm |
| `endoluminal_navigation` | legacy | NVIDIA L40S | 0.0000 mm |
| `endoluminal_navigation_arm` | numerical | NVIDIA L40S | 0.0000 mm |
| `endoluminal_navigation_arm` | legacy | NVIDIA L40S, DGX Station (GB300), DGX Spark (GB10) | 0.0000 mm |

The legacy solver test for `endoluminal_navigation_arm` used patient twin `s0011`. During all 192 steps of episode 0, the arm joint angles matched the recording exactly on the L40S. The maximum joint angle deviation was 0.0023 rad on the DGX Station and 0.0024 rad on the DGX Spark.

The tests did not cover teleoperation, longer episodes or episodes with more contact. If the deviation exceeds 0.1 mm in these cases, check a scripted demo on the same host first. The tolerance does not apply across hosts, software revisions or dependency versions. The numerical solver requires the same software revision for recording and replay (see [Catheter solver](#catheter-solver)).

### Policy rollout

Roll out a finetuned GR00T N1.7 checkpoint against the same goal the demonstrations were terminated on. [`gr00t_n17/catheter_navigation`](../../tasks/gr00t_n17/i4h_tasks/gr00t_n17/manifest/catheter_navigation.yaml) declares no published checkpoint, so pass one with `--checkpoint`.

Catheter navigation in this release is post-trained from the generic GR00T N1.7 base model (`nvidia/GR00T-N1.7-3B`), not from GR00T-H. GR00T-H is published as [`nvidia/GR00T-H-N1.7`](https://huggingface.co/nvidia/GR00T-H-N1.7), the GR00T N1.7 architecture post-trained on real-world surgical-robot data, under the same NVIDIA Open Model License as the base, with its code at [NVIDIA-Medtech/GR00T-H](https://github.com/NVIDIA-Medtech/GR00T-H).
Its [model card](https://huggingface.co/nvidia/GR00T-H-N1.7/blob/04938f866d67568a28a7ea429216b325768ba834/README.md) says the post-training used only real-world surgical datasets from 7 robot platforms, leaving out ultrasound, endoscopy and simulation data. It has no fluoroscopy or endovascular data, so it is not the default; the fine-tune section below shows how to try it as the base.

No catheter-navigation SFT checkpoint is published, so train your own checkpoint with [Fine-tune and evaluate GR00T N1.7](#2-fine-tune-and-evaluate-gr00t-n17) and pass it here:

```bash
./run.sh endoluminal_navigation --mode policy_n17 --checkpoint /path/to/checkpoint --episodes 10 \
  --patient-twin ./data/patient_twins/s0011_aorta/patient_twin.yaml
```

Even with a local checkpoint, the server also loads the N1.7 backbone, so it needs the [Hugging Face access](#2-fine-tune-and-evaluate-gr00t-n17) described for fine-tuning.

Both navigation RL profiles use numerical; checkpoint artifacts from an older solver require their compatible release and separate qualification.

`run.sh` serves the checkpoint with GR00T's inference server (`python -m i4h_tasks.gr00t_n17.serve catheter_navigation`), starts the rollout once the server listens, and stops the server afterwards. The server log is `server.log` in the run directory. To use a server that is already running, pass `--policy-endpoint HOST:PORT` instead of `--checkpoint`.

Swap in `endoluminal_navigation_arm` to roll the same checkpoint out in the arm-borne scene. Both scenes give the policy the same `catheter`, `carm`, `target`, and `route` state and the fluoroscopy image; the arm's seven servo'd joints are additional recorded state that GR00T does not consume. Recordings from either scene train the shared `gr00t_n17/catheter_navigation` task.

## IL to RL Pipeline and Training Strategy

Imitation learning (IL) teaches GR00T N1.7 to copy demonstrated velocity commands. Reinforcement learning (RL) then lets that checkpoint interact with the simulator and updates it with PPO according to the navigation reward. These are separate training stages: the GR00T N1.7 task stack owns IL, and `rl/` owns vectorized simulation and online RL.

```text
Teleoperation -> HDF5 recordings -> LeRobot dataset -> GR00T N1.7 IL checkpoint
    -> baseline Isaac Sim evaluation -> RLinf PPO -> native RL checkpoint
    -> RL evaluation -> GR00T export -> GR00T N1.7 evaluation in Isaac Sim
```

The current RL post-training profiles explicitly use **numerical**. Keep solver, anatomy and image configuration consistent through demonstration collection, IL baseline evaluation, RL and exported-policy evaluation. Matching action dimensions does not imply matching dynamics. End-to-end policy provenance enforcement remains a separate [follow-up](../development/pr322-provenance-follow-up.md).

### Model inputs and actions

The current [modality configuration](../../tasks/gr00t_n17/i4h_tasks/gr00t_n17/config_catheter.py) consumes a fluoroscopy image, a language instruction, and nine numeric state values:

| Input group | Values | Meaning |
| --- | --- | --- |
| `video.fluoroscopy` | One image, resized to 256 × 256 by the Task | Current X-ray projection |
| `state.catheter` | 3 | Insertion depth, axial rotation, and tip bend |
| `state.carm` | 1 | C-arm orbit angle |
| `state.target` | 3 | Target minus tip position in world XYZ, in metres |
| `state.route` | 2 | Remaining curved-route distance and tip lateral offset, in metres |
| Language | Task description | What navigation task to perform |

The RL Scene additionally publishes the tip's 3-D position and direction, producing a 15-value environment state. The [RL adapter](../../rl/i4h_rl/adapters/endoluminal_navigation.py) maps only the nine values above into GR00T. The arm's joint positions are not policy inputs.

The four outputs are insertion velocity (m/s), axial rotation rate (rad/s), tip bend rate (rad/s), and C-arm orbit rate (rad/s). They are commands to move the instrument and imaging gantry, rather than desired XYZ tip coordinates. IL predicts 16-step action sequences; the RL configuration uses one action chunk for its PPO policy.

Older checkpoints trained with only `catheter` and `carm` state do not have the current target/route contract. Reconvert compatible demonstrations and fine-tune with the current modality configuration and normalization statistics before using those checkpoints with this profile. Changing the input configuration alone does not teach an existing checkpoint to use the new values.

#### Detector resolution and checkpoint compatibility

Both navigation RL profiles render native 256 × 256 fluoroscopy through `simulation.fluoro_resolution`. This changes the image distribution from a 1024 × 1024 detector followed by the policy's resize: a native pixel samples one ray, whereas downsampling combines samples, and overlay rasterization differs. Matching the model's 256 × 256 input shape does not establish checkpoint compatibility or policy quality.

Catheter annotations, guidance strokes, nodes, tip outline and tip centre scale from their original sizes at a 1024-pixel detector edge. The 1024 overlay stays unchanged. Thin strokes still have a one-pixel minimum, so native-256 overlays are not pixel-identical to resized-1024 overlays.

For the native-256 profiles, collect demonstrations with `--fluoro-resolution 256`, convert them and retrain the catheter SFT checkpoint before RL post-training. Use `--fluoro-resolution 256` for the IL baseline and exported-checkpoint evaluation as well. Re-resizing old 1024 recordings cannot reproduce native ray sampling. Existing checkpoints trained on 1024-rendered demonstrations should retain `simulation.fluoro_resolution: 1024` in the RL profile and use `--fluoro-resolution 1024` for evaluation until a separate migration is qualified. Keep the solver, patient, action contract and preprocessing consistent across these stages.

Performance measurements alone do not qualify this migration. Checkpoint success, containment and training quality at native 256 still need evaluation against the existing 1024 pipeline; no equivalence is claimed here.

#### Rendering cost under RL

The RL simulator never marches the DSA contrast volume: the policy reads only the plain fluoroscopy image, which is bit-identical without that march, while the DSA and guidance views it does not read lose their vessel contrast. Other runs keep the DSA march unless the scene is given `--no_fluoro_dsa`.

It also skips the catheter guidance strokes, which only the guidance views carry. They are rasterized on the host one environment at a time, about 50 ms per frame at 64 environments, and the plain and DSA images are bit-identical without them. Other runs keep them unless the scene is given `--no_fluoro_guidance`.

Both navigation profiles also set `simulation.fluoro_hardware_sampling: true`, which marches the patient CT with hardware texture filtering. At a 1024-pixel detector this moved about 2% of pixels by at most 4/255 (64.5 dB PSNR); it was not measured at 256. Collect demonstrations and evaluate checkpoints for these profiles with `run.sh ... --fluoro-resolution 256 --fluoro-hardware-sampling`, which recordings carry in their provenance and replay restores. Set the profile value to `false` for a checkpoint trained without it.

### 1. Collect and convert demonstrations

Use a patient twin so recording, goal labels, and reward all refer to the same route. For current RL post-training, collect demonstrations with `--catheter-backend numerical` and evaluate the IL baseline with that same backend. For the intended Franka deployment, collect and validate in `endoluminal_navigation_arm`, which uses the numerical solver with two-way MJWarp coupling. Its four command channels match the armless scene, but the carrier arm changes the simulated dynamics.

```bash
./run.sh endoluminal_navigation_arm --teleop --episodes 10 --catheter-backend numerical \
  --patient-twin /absolute/path/to/patient_twin.yaml \
  --record "$(pwd)/runs/endoluminal_navigation_arm/teleop.hdf5"
```

The tool keeps the demonstrations that reach the goal. Keep the well-controlled ones for the initial IL dataset; blindly copying failed actions does not teach recovery. Demonstrate recovery explicitly when it should become policy behavior.

Inspect the actual HDF5 file, then convert it into a new dataset directory:

```bash
RUN_DIR="$(pwd)/runs/endoluminal_navigation_arm/$(date +%Y%m%d_%H%M%S)"
DATASET_DIR="$RUN_DIR/lerobot/local/catheter_navigation"
uv run --project tools/dataset i4h-dataset inspect /absolute/path/to/recording.hdf5 --segments
uv run --project tools/dataset i4h-dataset convert \
  /absolute/path/to/recording.hdf5 "$DATASET_DIR" \
  --robot franka_catheter --repo-id local/catheter_navigation \
  --patient-twin /absolute/path/to/patient_twin.yaml \
  --successful-only \
  --task "Steer the catheter along the vessel and stop at the target branch"
```

For armless recordings, use `--robot catheter`. The [converter](../../tools/dataset/i4h_tools/dataset/cli.py) derives the five target/route columns from the recorded tip trajectory and the twin's route. It requires the `diagnostics/tip_world_m` trajectory; an old recording without that trajectory cannot supply these columns merely by naming a patient twin. Verify nonzero episode count, camera videos, episode parquet files, and `meta/info.json`, `meta/stats.json`, and `meta/modality.json` before training.

The converter also accepts multiple HDF5 inputs before the output path. This allows recordings of subjects `s0058`, `s0223`, and `s0250` to share one dataset and normalization statistics. For that case, pass one `--patient-twin` manifest per recording, in the order the recordings are given; the converter refuses a single twin for several recordings rather than assign one anatomy's route to all three subjects. Use recordings from the same embodiment descriptor and solver in one conversion. Check their run metadata before mixing them.

### 2. Fine-tune and evaluate GR00T N1.7

Both embodiments train the [shared catheter Task](../../tasks/gr00t_n17/i4h_tasks/gr00t_n17/manifest/catheter_navigation.yaml). Resolve the configuration first:

```bash
uv run --project tasks/gr00t_n17 i4h-tasks-gr00t-n17-train \
  --task gr00t_n17/catheter_navigation \
  --dataset "$DATASET_DIR" --output-dir "$RUN_DIR/il_checkpoints" \
  --max-steps 10000 --save-steps 1000 --batch-size 32 --num-gpus 1 \
  --dry-run
```

Both base models use the N1.7 backbone, [`nvidia/Cosmos-Reason2-2B`](https://huggingface.co/nvidia/Cosmos-Reason2-2B), which is gated on Hugging Face. Before you remove `--dry-run`, request access on the model page. Once access is granted, log in with that account, or export its token as `HF_TOKEN`:

```bash
uv run --project tasks/gr00t_n17 hf auth login
```

The dry run does not load the backbone or check this access. Without it, training, the [policy rollout](#policy-rollout) and [RLinf post-training](#3-post-train-with-rlinf-ppo) fail when they fetch the backbone files, for example with `You are trying to access a gated repo`.

Remove `--dry-run` to train. These example values match the Task defaults: base model `nvidia/GR00T-N1.7-3B`, 10,000 optimizer steps, and checkpoints every 1,000 steps. The training wrapper defaults to learning rate `1e-4`, training the projector and diffusion model while leaving the language backbone and vision tower frozen. The resolved dry-run output is the authority for an individual run.

For reference, QA measured the base configuration (`nvidia/GR00T-N1.7-3B`) on one NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB) with the v0.9.0 code: 0.325 s per step of wall time, or 54 minutes for the 10,000 steps including start-up and checkpoint saves (the trainer itself reported 3.11 steps/s, 0.32 s per step), and a peak of about 39 GB of GPU memory.
This is a measurement on that GPU, not a guarantee for others. It was measured with one dataset; a multi-dataset run should take about the same time per step at the same batch size. A run several times slower points to the bf16 Conv3d patch-embed path having returned (see `tasks/gr00t_n17/i4h_tasks/gr00t_n17/_patch_embed.py`); before it was fixed, a step took about 40 s. Leave about 40 GB of the GPU free before training next to other jobs.

**Experimental: GR00T-H as the base model.** Add `--base-model nvidia/GR00T-H-N1.7` to start from GR00T-H instead; the Task default stays `nvidia/GR00T-N1.7-3B`. The pinned Isaac-GR00T cannot load this checkpoint on its own, so `./setup.sh` applies `third_party/gr00t_n17_gr00t_h_base.patch`, which the trainer, the inference server and RLinf all use. A checkpoint fine-tuned from GR00T-H keeps GR00T-H's settings where they differ from the base's:

- It predicts 50-step action chunks instead of 40. The catheter still executes the first 16.
- It preprocesses images as GR00T-H does, with torchvision transforms instead of albumentations: it resizes the frame to fit 236 × 414 keeping its aspect ratio, pads the rest black, and crops 224 × 392, so the square fluoroscopy frame is scaled to 236 × 236 between black side bars and at inference the centre crop trims 6 rows from its top and bottom; training crops at a random offset instead. The base keeps the aspect ratio too, but differently: it scales the shortest edge to 256, crops 95 % and scales the shortest edge back to 256, so a square frame stays square at 256 × 256. During training GR00T-H also rotates images by up to 5° and applies milder colour jitter.
- Its processor keeps only the catheter's embodiment. All 22 pretrained embodiment configurations in GR00T-H's processor are dropped (its 14 Open-H surgical robots and 8 from GR00T N1.7 pretraining), because the pinned Isaac-GR00T cannot read them.

GR00T-H brings no fluoroscopy or catheter prior, and nothing yet shows that it navigates better than the base. The step time and memory above were measured with the base.
A same-host comparison found no GR00T-H penalty: on one NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 200-step fine-tunes on one small catheter dataset at batch size 32 took a median 0.26 s per optimizer step from either base (three runs each), and the trainer reported 2.88 steps/s from GR00T-H against 3.10 from the base, the difference being GR00T-H's longer start-up. A GR00T-H fine-tune peaked at about 36 GB of GPU memory, against about 40 GB for the base on the same host, so the memory advice above covers it.
Roll the checkpoint out with the [policy rollout command](#policy-rollout). RLinf post-training from a GR00T-H checkpoint has not been tested; RLinf loads GR00T-H's per-embodiment state-dropout values but does not apply them, which makes no difference for the catheter, whose state GR00T-H never drops.

Select an actual saved checkpoint directory and establish a baseline with the [policy rollout command](#policy-rollout), using `--catheter-backend numerical` and the arm environment for arm deployment. Compare success, final route distance, and wall behavior across repeated episodes. A lower IL loss means closer agreement with demonstration commands; it does not establish navigation success.

### 3. Post-train with RLinf PPO

The [arm profile](../../rl/profiles/endoluminal_navigation_arm.yaml) selects RLinf and requires a patient twin plus a compatible local IL checkpoint. Preview it, then resolve a short, one-anatomy smoke run:

```bash
./train.sh rl show endoluminal_navigation_arm
./train.sh rl endoluminal_navigation_arm \
  --model-path /absolute/path/to/il_checkpoint \
  --patient-twin /absolute/path/to/patient_twin.yaml \
  --num-envs 1 --epochs 2 --dry-run
```

Remove `--dry-run` to run. For a training run, choose the environment count and epoch budget explicitly. Logs and checkpoints go under `runs/endoluminal_navigation_arm/<timestamp>/`; `--run-dir` can name a new directory in that layout.

Profiles default to model GPU 0 and simulator GPU 1, with separate Python processes to isolate their dependencies. A single GPU is supported by prefixing the command with `I4H_RL_SIM_GPU=0`; model, simulation, and rendering then share its memory. The defaults of four arm environments and eight armless environments are starting estimates, not measured hardware limits. Measure memory and step throughput before raising them.

The current [PPO configuration](../../rl/config/endoluminal_navigation_arm_ppo_gr00t.yaml) uses:

| Parameter | Default | Interpretation |
| --- | --- | --- |
| PPO epochs | 500 | Maximum outer collection/update cycles |
| Rollout batches per update | 8 | Collect all eight before a PPO update |
| Steps per rollout / episode budget | 600 | At most 20 seconds of simulated control time at 30 Hz |
| PPO passes | 4 | Reuse the collected batch for four optimizer passes |
| Discount `gamma` / GAE `lambda` | 0.995 / 0.95 | Weight future reward and smooth advantage estimates |
| Policy / value learning rate | `5e-6` / `1e-4` | Update the action policy slowly and its reward predictor faster |
| PPO clip ratio | 0.2 | Limit the change in action probability |
| Micro / global batch size | 2 / 240 | Per-device working batch and optimizer batch size |
| Precision / training backend | bf16 / FSDP | Model arithmetic and parameter handling |
| Checkpoint interval | 2 | Save every two outer epochs |

With `N` environments, a collection cycle has a configured budget of `8 × 600 × N` environment steps. Global batch size must divide the trainer's collected sample count; action chunking affects how those samples are represented. Slow wall-clock rollout time is possible even though an episode represents only 20 simulated seconds.

### Dense reward: advance, follow the route, avoid the wall

The reward quantities are implemented in [navigation_reward.py](../../arena/i4h_arena/medical/navigation_reward.py). Their weights and the final three-term wiring are in [`navigation_rewards_cfg`](../../arena/i4h_arena/envcfg/endoluminal_navigation/terms.py). Isaac Lab's reward manager sums the weighted terms with control-step time scaling:

```text
delta_s = clamp(previous_remaining - current_remaining, -0.0025, +0.0025)
lateral_cost = max(tip_lateral - 0.5 * local_lumen_radius, 0) / local_lumen_radius
wall_depth = max_over_rod_particles(max(particle_lateral - local_lumen_radius, 0))

reward = dt_control * (400 * delta_s - 0.1 * lateral_cost - 400 * wall_depth)
dt_control = 1/30 second
```

| Term | Simple meaning | How to interpret it |
| --- | --- | --- |
| `route_progress` | Pay for moving forward along the curved vessel | Forward progress is positive, retreat is negative, standing still earns zero. The ±2.5 mm clamp limits reward from jumps in nearest-route projection. |
| `lateral` | Charge for straying too far from the planned centerline | The inner half of the local radius is free. Beyond it, the cost grows with deviation relative to vessel size. |
| `penetration` | Charge for the deepest rod point outside the modeled lumen | Measures the whole catheter, including the shaft. A 2.5 mm violation cancels a maximum-scale progress term for that step before the lateral cost. |

Remaining distance is measured along an ordered 3-D centerline polyline, including its curves. The shared [route builder](../../common/i4h_common/navigation_route.py) resamples the route at 7.5 mm spacing for both simulation and dataset conversion. The tip is projected onto the nearest segment, and remaining arc equals total route length minus the projected arc position. These sampled points describe one continuous route; the policy is not rewarded for reaching discrete waypoints in sequence. At bifurcations, the selected route encodes the intended branch. Reward can favor that route, but the policy must also receive useful goal cues and demonstrations to steer into it.

The wall cost approximates the lumen with route points and local radii; it is not a tissue-damage model. If radii are absent, both lateral and penetration weights are zero. No approach bonus, arrival bonus, fold flag penalty, or action-rate penalty is configured. Reward is feedback used during training, rather than another observation passed to GR00T.

Success is a separate [termination criterion](../../arena/i4h_arena/medical/navigation_goal.py): the tip must stay within the configured straight-line target tolerance for 15 consecutive control steps (about 0.5 seconds). The endoluminal default is **12 mm**, overridable with `I4H_CATHETER_ARRIVAL_MM`; the generic medical helper defaults to 5 mm. Keep the same tolerance when collecting, training, and comparing evaluations. The 600-step budget is a timeout/truncation, not success. High route progress alone cannot establish arrival or safe navigation.

### Monitoring in TensorBoard and Weights & Biases

Open the run's events using the TensorBoard installation in the GR00T environment:

```bash
tasks/gr00t_n17/.venv/bin/tensorboard \
  --logdir /absolute/path/to/rl_run/tensorboard --port 6006
```

Look in **Scalars** (or the scalar cards in the **Time Series** view). The [rollout monitor](../../rl/i4h_rl/rollout_monitor.py) flushes metrics after each completed rollout batch, while PPO loss appears only after all eight batches and the optimizer update. Its scalar step is the total completed rollout count. Values describe completed batches, not live tip motion between them.

| Metric | Meaning | Useful interpretation |
| --- | --- | --- |
| `monitor/success_rate` | Fraction of environments that satisfied arrival at least once in that batch | Zero means no observed arrival; it does not mean zero movement. With one environment the batch value is 0 or 1, so compare many batches. |
| `monitor/mean_return` | Mean accumulated reward across environments | Compare trends with the same anatomy, weights, tolerance, and horizon. Higher can mean better progress or fewer costs; it is not itself success. |
| `monitor/mean_reward` | Mean of accumulated reward divided by elapsed steps | Average reward per step, rather than total episode return or an individual reward term. |
| `monitor/mean_episode_length` | Mean elapsed episode steps in the adapter | Reaching the budget with zero success suggests timeout. Interpret alongside success because a shorter run alone need not be better. |
| `monitor/rollout_index`, `monitor/progress_fraction` | Position within the eight batches for the current update | Confirms collection is advancing; resets its cycle after each update. |
| `monitor/rollout_duration_seconds`, `monitor/estimated_seconds_to_update` | Measured batch duration and estimated remaining collection time | Throughput indicators; the estimate does not include the upcoming PPO optimization time. |
| PPO policy/value losses and optimizer statistics | Policy update size and error in predicted return | Useful for diagnosing unstable updates. Their decline alone does not prove the catheter is reaching the target. |

`rollout_progress.json` in the run directory provides the same small batch-progress summary for external monitoring. A process being alive, a monitor event file, and a successful rollout are different observations. For assessing learning, prioritize success over repeated evaluations, remaining curved-route distance, lateral deviation, and wall penetration. The latter geometry diagnostics must be read from available simulator logs or explicitly added as metrics; the monitor above does not currently emit them.

During PPO optimization, `rollout_progress.json` stays at `rollouts_complete_waiting_for_optimizer` until collection resumes. Follow the actor log for `PPO optimization started` and one `PPO optimizer step ... finished` line per step, including the count within the current update and elapsed seconds. GR00T N1.7 actor and rollout workers install the same linear Qwen3-VL patch embedding used by fine-tuning and inference, avoiding the slow bf16 Conv3d path (about 40 s per fine-tune step instead of about 0.3 s; see [Fine-tune and evaluate GR00T N1.7](#2-fine-tune-and-evaluate-gr00t-n17)) while preserving checkpoint parameters and gradients. Existing checkouts should rerun `./third_party/setup.sh tasks/gr00t_n17` to apply the worker patch before restarting training.

RLinf defaults to TensorBoard. After authenticating with `tasks/gr00t_n17/.venv/bin/wandb login`, enable both trainer backends with the additional argument `--set 'runner.logger.logger_backends=[tensorboard,wandb]'`. The custom `monitor/*` writer remains a TensorBoard writer; enabling the trainer's W&B backend does not automatically mirror that writer's scalars.

### Anatomy curriculum, evaluation, and checkpoint handoff

Start with an IL baseline and a short one-anatomy RL run to verify compatible inputs, finite rewards, PPO updates, and saved checkpoints. Then evaluate whether progress improves without increasing wall violations. For Franka deployment, include the arm scene in both training and evaluation even when an armless run is useful for faster diagnostics.

The current RL launcher takes one `--patient-twin` per run; increasing `--num-envs` creates more environments on that same anatomy. To continue across `s0058`, `s0223`, and `s0250`, run explicit stages and use `--resume-dir /absolute/path/to/previous_rl_run` with the same compatible `--model-path`. Resume restores training state; it is not automatic per-episode anatomy sampling. Sequential anatomy stages can forget earlier subjects, so re-evaluate all training subjects after each stage and reserve additional anatomies for held-out evaluation. Mixed-anatomy IL data can provide a broader initialization before this sequence.

RLinf saves native actor weights under `actor/model_state_dict/full_weights.pt` inside its checkpoints. On successful completion, the wrapper writes `checkpoint.json` in the run directory to identify the latest weights, base checkpoint, and trainer configuration. Those native weights need export before normal GR00T serving:

```bash
./train.sh rl endoluminal_navigation_arm --eval \
  --checkpoint /absolute/path/to/rl_run \
  --patient-twin /absolute/path/to/patient_twin.yaml --num-envs 1

./train.sh rl export endoluminal_navigation_arm \
  --checkpoint /absolute/path/to/rl_run \
  --output-dir /absolute/path/to/exported_gr00t_checkpoint
```

Then evaluate the exported checkpoint with the [policy rollout command](#policy-rollout) in the arm environment, passing `--checkpoint /absolute/path/to/exported_gr00t_checkpoint`.

Use the run directory containing `checkpoint.json`, or a supported native checkpoint path with its corresponding configuration. Inspect the evaluation output and visibly validate the exported policy in Isaac Sim; written checkpoint files alone do not demonstrate task success. Keep the physics setup, solver revision, arrival tolerance, input contract, and patient twin traceable with the run artifacts.

### Validate checkpoints and check whether the policy is learning

Checkpoint validation has two parts: confirm that inference can load the model, then measure what it does in the simulator. Apply both to the IL checkpoint and to each selected RL checkpoint after export.

Set `CHECKPOINT` to the IL checkpoint directory or the exported RL checkpoint directory. `run.sh` serves it with the GR00T serving backend and starts the rollout once the server has loaded the model; if loading fails, the run stops and `server.log` in the run directory says why. The rollout then verifies that the observation/action contract works and the catheter navigates. Run repeated episodes and record all of them, failures included, so the recordings show the complete evaluation rather than only successful attempts:

```bash
CHECKPOINT=/absolute/path/to/gr00t_checkpoint
EVAL_RUN="$(pwd)/runs/endoluminal_navigation_arm/$(date +%Y%m%d_%H%M%S)"
./run.sh endoluminal_navigation_arm --mode policy_n17 --checkpoint "$CHECKPOINT" \
  --episodes 20 --headless --run-dir "$EVAL_RUN" --record "$EVAL_RUN/evaluation.hdf5" \
  --patient-twin /absolute/path/to/patient_twin.yaml
```

The policy runner writes each episode's success and length to `outputs/<timestamp>/episode_results_rank0.jsonl` under `$EVAL_RUN`, and `run.sh` prints how many succeeded.

Repeat this for an early and a later IL checkpoint, then for the initial IL checkpoint and selected exported RL checkpoints. Use fresh evaluation directories. Compare the same anatomies, initial conditions, sampling settings, solver revision, control rate, arrival tolerance, and 600-step budget. Repeat on held-out anatomies as well as training subjects. Twenty episodes is a useful first comparison, not a guarantee of a reliable success estimate; repeated identical deterministic episodes only test repeatability, so include varied valid starts or additional subjects when assessing robustness.

For a native RL checkpoint, also run the RLinf `--eval` command in the previous subsection. It performs evaluation without PPO updates and writes `evaluation.json` containing `eval/success_once`, `eval/return`, `eval/episode_len`, and `eval/num_trajectories`. For RLinf, `--episodes` is not an episode-count control; evaluation volume comes from the environment count and evaluation rollout configuration. Read the reported trajectory count. The wrapper reports failure when no task success is observed, even if the simulator completed its evaluation normally.

| Comparison | Evidence of improvement | What it does not establish |
| --- | --- | --- |
| Arrival success across matched evaluation episodes | A higher fraction reaches and holds at the target | One lucky success does not establish reliable navigation |
| Final remaining route distance, including failed episodes | Less vessel remains when success is still zero | Minimum distance reached once can hide retreat or unstable motion |
| Lateral offset and deepest wall penetration over the trajectory | More progress with equal or lower deviation and penetration | Shorter route distance achieved by cutting through the wall is not an improvement |
| Completion steps among successful episodes | Reaches and holds sooner with similar wall behavior | A short failed or prematurely stopped episode is not better |
| Performance on held-out anatomies | Gains extend beyond the training route | Better performance on one training subject may be memorization |

Use simulator readouts and recorded trajectories to assess the geometry rows; they are not all automatically included in `monitor/*` or `evaluation.json`. Report both the number of successful episodes and the number evaluated, and preserve timeout/failure results. A reward increase is useful supporting evidence only when the reward configuration is unchanged and wall behavior also improves.

For IL, falling training loss means the model better matches training demonstrations. Check simulator behavior and performance on demonstrations or anatomies excluded from training to see whether that improvement generalizes. For RL, falling PPO or value loss means the optimizer is fitting its collected data; compare independent evaluation runs against the unchanged IL baseline to establish navigation improvement. If success remains zero but remaining route distance decreases without higher lateral offset or penetration, that is measurable partial progress. If those quantities and success are unchanged across several checkpoint evaluations, the losses alone do not support a claim that navigation is improving.

For a real procedure, target offset and route distances require a registered anatomical plan and a compatible estimate of the tip's 3-D position. A fluoroscopy image alone does not directly supply these simulator values. Match the observations available on the real system before deploying a policy trained with them.

## Unified Simulation Loop

The patient twin, Numerical Sim and fluoroscopy renderer share one world coordinate chain. Arena's policy runner or Isaac Lab's recorder is the only caller of `env.step`.

| Owner | State and role |
| --- | --- |
| `PatientTwin` | CT, centerline graph/radii, route and patient-to-world transform |
| `i4h_physics` / `i4h_endoluminal` | Per-environment catheter/wall state, material rest data, controls and containment |
| `i4h_isaaclab` | Shared-model integration and mounted rigid/rod coupling |
| `xray_simulator` | Patient attenuation, catheter image, vessel deformation/contrast and renderer history |

Control runs at 30 Hz over four 120 Hz physics steps. The fluoroscopy sensor refreshes at 15 Hz. Viewport rendering runs at 30 Hz. These rates and the validated workflow step budgets are unchanged.

The explicit numerical configuration orders particle prediction, wall constraints, catheter material/elastic solve, catheter controls and graph containment. Mounted navigation uses the shared-model two-way coupling interface. Rod variants retain their own rest lengths and masses; padded wall nodes/edges remain inactive. Per-environment controller targets and selected reset/continuation preserve other environments.

For the solver's equations, storage ownership and package APIs, see [Numerical Sim documentation](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/main/numerical_sim/DOCUMENTATION.md). Historical legacy equations and implementation details remain in the [compatible release guide](https://github.com/isaac-for-healthcare/i4h-workflows/blob/c9d00786/docs/workflows/endoluminal-robotics.md#unified-simulation-loop).

### Geometry handoff

```text
T(x)                                                # CatheterAttenuation input
  p_i = A^-1 x_i                                    # world metres -> volume millimetres
  spans = { (p_i, p_{i+1}) : i = 0..N-1 },  |p_{i+1} - p_i| > 1e-6
  radius = 1000 * CatheterState.radius_m
  d_i = sum_{j >= i} L_j - L_i/2                    # arclength from the tip to span midpoint
  mu_i = mu_tip   if d_i <= tip_length_mm  else  mu_shaft
```

The transform is the inverse of the twin's declared affine, so a study with non-trivial direction cosines lands correctly instead of relying on a hardcoded rebase. The radius comes from the physics side, so the image and the mechanics cannot disagree about how thick the instrument is, and the tip band is assigned by arclength rather than by a fixed number of spans, whose length depends on the solver's segment count.

### Image formation

`solve_projection_geometry` converts Isaac world poses into the renderer's centred volume frame: it builds an orthonormal detector basis from the source-to-detector axis, takes `SID = SDD/2`, places the isocenter at `source + SID * beam`, expresses the translation as `isocenter - volume centre`, and inverts the renderer's `Rz Rx Ry` Euler convention. Square detector pixels are required and non-square input is rejected rather than silently stretched. The scene gives `SDD = 1020 mm`, `SID = 510 mm`, so magnification `M = SDD/SID = 2`, and a 0.6144 m detector over 1024 pixels gives a 0.6 mm pitch, a 614.4 mm field of view, and 0.3 mm ray spacing at the isocenter.

```text
R_theta(mu (+) S)                                   # per detector pixel (u,v)
  src = T_theta(0, 0, -SID)
  det = T_theta( (u + 1/2 - n_u/2) pitch,  (v + 1/2 - n_v/2) pitch,  SDD - SID )
  e   = normalize(det - src),   span = |det - src|
  [t0, t1] = RayBox(src, e, Omega)                  # slab method on the volume AABB
  if the ray misses:  I(u,v) = I0;  continue
  Sigma_vol = sum_j mu( src + e (t0 + (j + 1/2) ds) ) ds        # midpoint, trilinear
              j = 0 .. floor((t1 - t0)/ds),  capped at 2048 steps
  Sigma_cat = sum_i mu_i * chord(src, e, p_i, p_{i+1}, r, span)
  I(u,v) = I0 exp( -(Sigma_vol + Sigma_cat) )
```

Beer-Lambert is additive in the exponent, which is the whole reason the catheter can be a separate solve without ceasing to be part of the beam: the code multiplies `exp(-Sigma_vol)` by `exp(-Sigma_cat)`, and that product is the single fused line integral. Occlusion by dense bone, cone-beam magnification, and foreshortening where the shaft runs along the beam then all follow from the geometry instead of being painted on.

The catheter chord is solved analytically per span rather than sampled. With `e_axis` the span direction, `d_perp` and `f_perp` the components of the ray direction and of `src - p_i` perpendicular to it:

```text
|d_perp|^2 t^2 + 2 <d_perp, f_perp> t + (|f_perp|^2 - r^2) = 0   -> [t_enter, t_exit]
t clipped to the two end planes  (0 - f_axis)/d_axis, (L - f_axis)/d_axis
t clipped to [0, span]                                          # between source and detector
chord = max(0, t_exit - t_enter)
```

Two details differ from a literal reading of the reference shader. Chords are analytic because a 0.5 mm shaft is thinner than the 1.0 mm march step and sampling aliases it in and out of view along its length. Spans end flat rather than rounded. Collinear spans meet at their end planes, but bent spans can overlap and leave outer wedges. The additive `sum(mu_i * chord_i)` approximation counts overlap once per segment with that segment's coefficient; it does not compute the union of the segments.

Contrast is a second render, not an overlay: `mu` is copied, multiplied by `dsa_boost = 6` inside a centerline mask dilated to 1.2 mm, and marched with the same pose and the same catheter factor. The cyan vessel tint is derived from the difference of the two transmissions, normalised by its 99.5th percentile and capped at 0.82 alpha.

### Display mapping

```text
Psi(I)                                              # xray_simulator.display
  t = I / I0,   p = -ln clip(t, eps, 1)             # back to the line integral, floored
  s = 1 - clip( (p - p_lo)/(p_hi - p_lo), 0, 1 )
  g = s              for polarity "fluoro"
  g = 1 - s          for polarity "diagnostic"
  g = clip(g,0,1)^(1/gamma)
  8-bit image = round(255 g)
  attenuation channel = 1 - t                       # float32, before any of the above
```

The window is fitted once, from the first frame, as the 1st and 99th percentiles of `p` with the low end clamped at zero, and then held fixed so that brightness reflects the anatomy in the beam rather than the frame's own range. The two sliders move that fitted window relatively, which is why the same bounds suit any patient:

```text
W_0 = p_hi_0 - p_lo_0
c   = (p_lo_0 + p_hi_0)/2 + level * W_0             # level in [-1, 1]
W   = max(W_0 * width, 1e-6)                        # width in [0.25, 4]
p_lo = max(c - W/2, 0),   p_hi = p_lo + W           # a line integral cannot start below zero
```

The `cinematic` style adds a 0.9 px blur, a 0.85/0.15 mix with a 2.2 px bloom, 0.76/0.24 temporal persistence, Gaussian noise at sigma 0.012, and a vignette with a 1.06 gamma. Like everything else in `Psi` it touches the displayed image only, never the `attenuation` channel.

## Fluoroscopy Image Appearance

The renderer produces transmission `exp(-∫μ ds)`, so dense anatomy carries less signal than air. Two settings decide how that becomes pixels.

| Setting | Default | Effect |
| --- | --- | --- |
| **Appearance** dropdown in the fluoroscopy panel | `Fluoroscopy` | `Fluoroscopy` draws bone, contrast and the catheter dark on a bright background, as on a cath-lab monitor. `X-ray` inverts it for the film-radiograph look. Also settable in code as `FluoroscopySensorCfg.display_polarity` (`fluoro` or `diagnostic`) to fix the look for a headless or recorded run. |
| **Window level** and **Window width** sliders | `0.0` and `1.0` | Contrast control, in multiples of the window fitted from the first frame. Narrowing the width raises contrast and clips dense structures earlier; the level shifts the whole tone curve. |
| **Recalibrate window** button | — | Re-fits the window to the next frame and returns both sliders to neutral. |
| `./run.sh endoluminal_navigation --hu-to-mu` | `interventional` | Sensor-simulation attenuation preset (`interventional` or `linear`), selected when loading the volume. `interventional` suppresses soft tissue and uses additional contrast, bone, and implant knots. |

Everything in the first three rows is a re-map of the frame already in hand rather than a re-render, so it applies instantly and cannot disturb a run. Polarity only decides which way round the greys go, and switching it preserves the calibrated window, so brightness stays comparable between the two looks. The synthetic CI phantom has no display mapping and keeps its fixed appearance.

Brightness comes from a display window measured once from the first frame of a run and then held fixed, so moving the C-arm or advancing the catheter changes the image only where the anatomy in the beam actually changes. Rescaling every frame by its own range would instead tie background brightness to whatever is in the field of view, which flickers through a sweep and gives a policy a moving target. That fit reflects whatever was in the beam at step zero, which is why a large oblique or a move along the table may warrant **Recalibrate window**. The sliders are expressed as multiples of the fitted width rather than in absolute line-integral units so that the same bounds suit any patient, since the useful range depends on body size and on the selected attenuation curve.

The attenuation curve is selected at launch and held fixed for the episode; the
pinned sensor revision defines each preset's knots. Changing `--hu-to-mu` on the
next run converts the same HU volume and rebuilds its GPU texture; rebuilding the
patient bundle is unnecessary. Use the window
sliders for viewing-time adjustments.

### What Recordings Store

A recording stores two channels per fluoroscopy frame. `obs/fluoroscopy` is the 8-bit image as displayed, which folds in polarity, window and gamma, and is what a human or a VLM annotator should look at. `obs/fluoroscopy_attenuation` is the float32 `1 - exp(-∫μ ds)` the renderer produced, before any display mapping, and is therefore reproducible no matter how the live view was set while recording. Prefer it for training and for anything that has to be comparable across runs. It costs roughly a third more space per frame than the image, so expect recordings to grow accordingly.

## Catheter Appearance

The catheter is part of the beam, not an annotation. Each span between solver nodes is a cylinder with its own attenuation coefficient, and its contribution is added to the line integral of the volume behind it — the same fused Beer-Lambert march the interactive catheter viewport performs in its shader. So the instrument is occluded by dense bone instead of covering it, grows as it approaches the detector, foreshortens into a blob where it runs along the beam, and reaches the `attenuation` channel that rewards and policies read.

| Setting | Default | Effect |
| --- | --- | --- |
| `FluoroscopySensorCfg.catheter_attenuation` | `True` | Composite the catheter into the beam. Setting it to `False` restores the previous behaviour, a flat dark polyline drawn onto the finished image. |
| `FluoroscopySensorCfg.catheter_shaft_mu_per_mm` | `0.8` | Shaft attenuation, in the range of braided nitinol. |
| `FluoroscopySensorCfg.catheter_tip_mu_per_mm` | `3.0` | Marker band at the distal tip, in the range of tungsten-loaded polymer. This is the cue an operator uses to find the tip. |
| `FluoroscopySensorCfg.catheter_tip_length_mm` | `2.0` | Length of the distal end carrying the marker coefficient. |

The shaft's diameter comes from the physics side, as `CatheterState.radius_m`, so the image and the mechanics cannot disagree about how thick the instrument is. The green path in the `guidance` stream stays an overlay: `rgb` and `dsa` are what a detector would measure, `guidance` and `dsa_guidance` add annotation on top.

## Vessel Contrast

By default the contrast-filled lumen stays baked into the scan, so the vessel the image shows does not move when the deformable vessel does. Pass `--vessel-contrast` with a patient twin to make it follow:

```bash
./run.sh endoluminal_navigation \
  --mode demo \
  --patient-twin ./data/TotalSegmentator/s0011/patient_twin.yaml \
  --vessel-contrast
```

The lumen is then carved out of the volume once at startup, and every frame composites the vessel back as tubes along the solver's displaced centerline, with the iodine concentration of the current injection. The carved volume is also the DSA mask, so `dsa` becomes a live-over-mask subtraction in which the bone and soft tissue divide out and only the moving, opacifying vessel remains. Its window is fixed from a reference injection of `FluoroscopySensorCfg.dsa_reference_mg_per_ml` (60 mg I/mL) rather than fitted to the first, pre-injection frame.

The carve, contrast transport and tube compositing live in `xray_simulator.vessel` in [i4h-sensor-simulation](https://github.com/isaac-for-healthcare/i4h-sensor-simulation); this workflow supplies the twin's centerline, mask and attenuation curve, and the solver's displacement. The flag needs the Slang backend, costs a few seconds of carving at startup, and is not available to online RL.

## Current Limitations

This is an integration demonstration, not validated intravascular mechanics. There is no dose model, the C-arm is single-plane rather than biplane, and there is no Zenoh traffic: a GR00T N1.7 rollout reaches its policy server through GR00T's own client. The green catheter guidance is presentation-only.

The vessel wall is a deformable vessel built from the twin's centerline and lumen radii, not the segmented vessel surface, and it is not a tissue model: it keeps the rod inside the lumen without modelling vessel injury. The solver's static-mesh collision path is unused. Containment is a projection, so the rod can still end up partly outside the lumen; the RL reward measures that against the same radii and penalises it.

The rod physics and patient fluoroscopy both run batched across environments: the Slang renderer poses every environment in one dispatch through `render_batch` in the pinned `xray_simulator`, and falls back to one render per environment on a release without it. The catheter's own attenuation is still computed, and the guidance overlays rasterized on the host, one environment at a time; the overlays are composited on the GPU, so no frame is read back for them.

`./run.sh endoluminal_navigation --patient-twin ... --fluoro-hardware-sampling` (`FluoroscopySensorCfg.hardware_sampling`, off by default) marches the CT with one hardware-filtered texture sample per step instead of eight blended in software. In the runs above it took 5.3 to 5.9 ms per frame on CUDA and 35.6 to 36.3 ms on Vulkan, against 10.5 to 10.6 ms and 42.5 to 45.2 ms without it.
It changes pixels slightly: in a 192-step demo recording at 256 px its largest attenuation difference (4.7e-3) is above the 1e-3 bound that CUDA and Vulkan keep, while its per-frame mean difference (1.5e-5) is within 1e-4. So it is not the default, and recordings and checkpoints made without it do not match it exactly. Recordings and their `run.json` note it as `fluoro_hardware_sampling` (a recording without the key is software-sampled). `run.sh` refuses to append to a recording with the other setting, and `--replay` renders with the recorded setting.

Ray marching uses `FluoroscopySensorCfg.step_mm = 1.0` against the twin's 1.5 mm voxels, which is coarser than the 0.75 mm half-spacing that would sample every voxel along a ray. That is a deliberate trade for an interactive frame rate; lower it when line-integral accuracy matters more than throughput.

## Static numerical aorta

`./run.sh endoluminal_aorta_fluoroscopy --mode demo` runs the preserved 115-command normalized catheter sweep through Arena's policy runner. Its declaration selects Newton and a fixed synthetic XY detector. This diagnostic sweep is unscored; it does not establish navigation success. The scene uses the same Numerical Sim dependency and custom-host entry-point support as the liver workflow.

`endoluminal_navigation` runs on this same Numerical Sim solver by default; see [Catheter solver](#catheter-solver) for compatibility and replay requirements.

### Settled episode starts

Numerical navigation (with or without the arm) settle once on the first
whole-batch reset after construction. Controls remain at their reset values while
the catheter and vessel relax; material rest curvature is unchanged. Preparation
requires two consecutive one-second windows below 10 micrometres (0.01 mm)
movement per completed physics step, taking the maximum over every catheter/vessel
point, environment and step in each window. This bounds step-to-step displacement,
rather than total travel over the window. The gate applies after at least five
simulated seconds and fails if this is not reached
within 30 seconds or the state becomes non-finite. This preparation does not call
the environment's policy step, reward calculation or demo recorder.

This is a one-time startup cost: the first `reset()` simulates between 6 and 30
seconds (720 to 3,600 physics steps at the 1/120 s navigation step) before the
first episode starts, so it takes correspondingly longer than later resets.
Progress is logged at INFO by `i4h_arena.medical.navigation_settling`, once per
simulated second. Later resets do not step the simulation.

Later resets restore the saved rod, vessel and, when present, arm/feedback
history of the worlds that start an episode; with an episode limit these are
only the worlds Arena actually started. Other worlds do not advance during
reset. A solver rebuild invalidates the cached start and requires a
whole-batch reset. Recreate the scene after changing physical parameters or
anatomy; the snapshot represents the configuration that was settled. Numerical replay still restores the recording's
complete state after the ordinary reset, rather than substituting the settled
start. Older recordings require their original release. The separate static-aorta diagnostic retains its existing initialization.

Use this together with the physics checkout containing
`i4h_endoluminal.settling`; the existing editable `i4h-endoluminal` dependency
provides the shared preparation routine.

### Routed-root review fixes

This integration pins physics commit
`4b5722ed045ab3559822d7ad3c46bef1ff7b9511`, including physics PR18 and PR49.
Its dependency target is Newton 1.9.0rc1 at
`8cb799e785406b25c800de2a55a0599695e5d3a0`, Warp 1.19.0 and MuJoCo
Core/Warp 4.1.0. Isaac Lab `3939445` and Arena `67f5b19` retain their
maintained setup patches. This checkpoint does not adopt Lab 3.1 or Arena 0.4.
Selected-reset and recorded-action qualification must use these installed
sources and preserve the original arrival criterion. Proxy coupling remains
opt-in; this pin does not establish a difficult-load stability advantage.

The original recording still fails its arrival criterion.

Routed catheter orientation uses parallel transport from the authored root
frame, preserving roll through bends. Explicit axial rotation is composed in
the material frame. Complete orientation changes are capped at 2*pi rad/s, so
the frame briefly lags a sharp route corner. Axial rotation the cap holds back
is dropped rather than caught up later: the reported rotation rate and the
accumulated twist are what the root achieved, as insertion reports the feed the
route allowed. Numerical controls cache route lengths/frames before stepping; host route drivers use the same frame and speed
conventions without adding a cross-package dependency.

With a route, the arm workflow keeps the root and guide fixed to the patient.
Arm displacement does not tow the wire off its guide. Numerical
`mount_position_error` and `mount_rotation_error` state products report holder
error in component axes, in metres and radians, respectively. Scenes without
a route retain their flange-relative feed.

Insertion targets stop at the route endpoints and reverse immediately. Arm
routes also retain their configured roller travel limit. Host
per-environment routes remain supported. Angular history and authored-roll
latches participate in continuation and selected settled resets.

The unchanged recorded-action replay still misses the original 8 mm / 15-step
arrival criterion and retains residual distal contact. These changes do not
qualify that recording as successful expert data. See the physics package's
`endoluminal/routed-root-qualification.md` for review coverage and measurements.

### Experimental iterated numerical coupling

The numerical arm's coupling is configured on `CatheterRodSpec`:
`coupling_solver` (`sequential`, the default, or the opt-in `proxy`),
`coupling_iterations` (repeated solves per physics step, default 2) and
`coupling_relaxation` (`fixed`, the default, or `aitken`, which uses separate
weights per environment). Invalid values are rejected when the spec is built.
`--catheter-backend numerical` is optional; both navigation workflows use it by default.

For experiments without editing the scene, `I4H_CATHETER_COUPLING`,
`I4H_CATHETER_COUPLING_ITERATIONS` and `I4H_CATHETER_COUPLING_RELAXATION`
override the three fields. A malformed override fails when the environment is
configured, naming the variable, rather than inside the solver. Non-default
settings require the integrated physics changes from PRs #18 and #49, a
compatible Newton/Warp environment, and a fresh scene after configuration
changes. Dependency pins are not changed by this trial.

Routed workflows retain patient-owned root commands. Freely carried catheters
can use body-owned control in a separate configuration. Numerical feedback
preserves the full reported root wrench as an equivalent arm load; it does not
introduce a separate model of how hardware and the patient share that load.

Proxy feedback is saved with selected settled resets and continuation snapshots.
Changing coupling settings invalidates a continuation's configuration identity.
The iterated solver remains an opt-in candidate until navigation, difficult
coupling loads and performance pass their qualification gates. Legacy comparison
and legacy recordings require their original compatible release.

### Coupling configuration and routed rotation readback

For numerical arm navigation, `CatheterRodSpec.coupling_solver` (`sequential` or
`proxy`), `coupling_iterations` (a positive integer), and `coupling_relaxation`
(`fixed` or `aitken`) select the coupling settings. Defaults remain sequential,
two iterations and fixed relaxation. `I4H_CATHETER_COUPLING`,
`I4H_CATHETER_COUPLING_ITERATIONS` and `I4H_CATHETER_COUPLING_RELAXATION` are
process-wide diagnostic overrides; invalid values fail during configuration.
Environments sharing a solver share these settings. They cannot select different
solver algorithms independently within that batch.

The host route limits the complete root rotation and drops axial twist withheld
by that limit.
The virtual rotation joint integrates the **applied axial component**, excluding
turning along the route. When the orientation limit saturates, the root temporarily
lags the route tangent and can continue completing that bend after rotation input
stops; withheld axial twist is not banked.
Recording the requested rate would incorrectly claim motion that had not occurred.

Only worlds whose episodes Arena actually restarted receive the settled restore.
The first reset still prepares the whole physical batch. Settling costs wall time
and synchronizes positions each physics step; a 30-second limit is simulated time,
not a wall-clock startup guarantee. Large RL batches require their own qualification.
