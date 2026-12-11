# Tablecloth workflows

The Rheo v0.7.0 tablecloth scenes run as the IsaacLab-Arena environments
`G1Tablecloth` (`g1_tablecloth`, Unitree G1 with Inspire hands, workflow
`spread_tablecloth_g1`) and `H2Tablecloth` (`h2_tablecloth`, Unitree H2 with Sharpa
Wave hands, workflow `spread_tablecloth_h2`). Isaac Lab's `record_demos.py` records
XR hand-tracking demonstrations through Isaac Teleop, and `replay_demos.py` replays
them. The operator accepts each demonstration; the scenes have no success term.
No trained tablecloth policy or autonomous rule-based controller is provided.

The recovered configurations originate from release commit
`568d91db09a167ae23805b82a9c8b5f1ac4ec0c3`. The Lightwheel cloth and table and
both robot USDs load from the Healthcare v0.9.0 asset root. Scene,
physics, and retargeting configurations now live under `arena/i4h_arena/`; the
environment hands its Isaac Teleop retargeting configuration to Isaac Lab.

Run `./setup.sh` after updating. The simulator environment includes
`isaaclab-contrib` for coupled MJWarp rigid-body and VBD cloth physics.
Newton is required for these two scenes. Their workflow declarations in
[`workflows/hospital-automation-robotics/`](../../workflows/hospital-automation-robotics/)
declare `presets: [newton]`, so `run.sh` passes `--presets newton` to every command and
rejects `--presets physx` before it starts the simulator. The inherited PhysX path reports
an invalid cloth simulation view with the pinned runtime, so the environment refuses any
other backend too. Other workflows retain their PhysX default.

## Inspect the scenes

From the repository root:

```bash
# Hold the G1 at its reset pose and watch the cloth; use spread_tablecloth_h2 for the H2.
./run.sh spread_tablecloth_g1
```

Without a mode, `run.sh` runs `HoldPolicy` under Arena's policy runner. `HoldPolicy` commands the measured wrist poses and finger joints, so the robot
settles where it was reset (the H2 within about 20 steps) and stays there. One
environment is supported per session.

These scenes need no USD thread limit. The USD physics parser's race on bodies with many colliders, which
`PXR_WORK_THREAD_LIMIT=1` worked around ([Isaac Sim issue #692](https://github.com/isaac-sim/IsaacSim/issues/692)),
is fixed in the OpenUSD that Isaac Sim 6.1 and later bundle
([OpenUSD PR #4002](https://github.com/PixarAnimationStudios/OpenUSD/pull/4002)). Isaac Sim 6.2 sets
`PXR_WORK_THREAD_LIMIT` itself when Kit starts, to the CPU count capped at 16, and replaces a value already in the
environment, so setting it before `run.sh` has no effect.

The fixed-base G1's intended gravity-free behavior is authored using
`mjc:gravcomp=1` for Newton/MJWarp. A local compatibility fix registers MuJoCo
USD attributes in the pinned coupled importer before model construction;
otherwise that backend ignores the setting. Cloth gravity and the versioned
USD material are retained.

## Start XR and record

Start CloudXR in terminal A using the simulator environment:

```bash
mkdir -p .run
echo 'NV_CXR_ENABLE_PUSH_DEVICES=0' > .run/tablecloth-handtracking.env
arena/.venv/bin/python -m isaacteleop.cloudxr \
  --cloudxr-env-config="$PWD/.run/tablecloth-handtracking.env"
```

Connect a supported hand-tracking headset using the
[Isaac Teleop headset setup](https://nvidia.github.io/IsaacCapture/main/getting_started/quick_start.html#connect-an-xr-headset).
Keep CloudXR running. In terminal B, source its exported runtime environment
and choose a robot:

```bash
source "$HOME/.cloudxr/run/cloudxr.env"
# Use spread_tablecloth_h2 for the H2.
./run.sh spread_tablecloth_g1 --teleop --episodes 10 --record runs/spread_tablecloth_g1/demos.hdf5
```

The teleop mode runs Isaac Lab's `record_demos.py`, which uses Isaac Teleop because
the environment declares its retargeting configuration, and follows Isaac Lab's
recording controls for starting, accepting and resetting a demonstration. The scenes have
no success term, so press `A` in the Kit window to accept the demonstration the operator
just finished: it is saved to the dataset and counted, and the scene resets for the next
one (`B` starts or resumes, `P` pauses, `R` resets without saving). `./setup.sh` installs
this control with `third_party/isaaclab_teleop_accept.patch`. CloudXR is
externally managed here; to have the script start it instead, pass
`--cloudxr-env /absolute/path/to/handtracking.env`. The first start asks the
operator to accept the CloudXR EULA. Teleop requires a visible Kit session.
An episode times out after 3,600 steps for G1 and 9,000 for H2; accept a demonstration
before then, because a timed-out episode resets without being saved.

## Data and replay

| Workflow | Actions | Joint state | Cameras |
| --- | --- | --- | --- |
| `spread_tablecloth_g1` | 38 | 53 | front, left wrist, right wrist |
| `spread_tablecloth_h2` | 58 | 75 | front |

Actions begin with left and right wrist poses (XYZ + XYZW quaternion), followed
by 24 Inspire or 44 Sharpa finger targets. The explicit finger order is preserved
from the original recordings; it must not be replaced with backend articulation order.
Embodiment manifests name every action and state column.

Cameras are recorded with `--enable_cameras`; leave it out for the image-free
behavior of the original v0.7 examples. H2's camera is positioned ahead of its head and
angled down at the table so its torso does not obscure the recording.
H2 downloads its URDF and retargeting assets to
`~/.cache/i4h_workflows/spread_tablecloth/h2_with_sharpa`; an existing asset bundle
can be selected with `RHEO_H2_SHARPA_ASSETS_DIR`.

```bash
./run.sh spread_tablecloth_g1 --replay /absolute/path/to/demos.hdf5

# Also compare the recorded articulation and rigid-object states during replay.
./run.sh spread_tablecloth_g1 --replay /absolute/path/to/demos.hdf5 -- --validate_states
```

Use the workflow matching the recording; replay runs Isaac Lab's `replay_demos.py`
without cameras. Replaying
cloth actions does not restore an arbitrary deformed initial mesh, and
contact-rich trajectories may diverge.

Record H2 demonstrations again after updating to the joint-target reset fix in
[PR #378](https://github.com/isaac-for-healthcare/i4h-workflows/pull/378). Earlier H2
datasets contain leg drift caused by stale drive targets at reset and will not replay
correctly with the corrected targets. Re-recording removes that initial-target mismatch,
but state-validated H2 replay still has the known limitation described below.

## Validation

On 2026-12-09, x86 checks on Isaac Sim 6.2 with the pinned Isaac Lab/Newton stack
recorded two 60-step demonstrations per robot using synthetic wrist/finger targets and
programmatic acceptance. Numeric recorded data was finite and expected camera streams
were present. With `--validate_states`, G1 replay matched all 120 compared frames.
H2 recordings made with the joint-target reset fix matched 14/120 frames; joint-velocity
differences began at action 7 in each demonstration and persisted with hard resets.
This is a known H2 replay limitation, including for newly recorded demonstrations;
re-recording older H2 data does not establish state-equivalent replay. The comparison
uses the existing absolute tolerance of 0.01 and does not compare cloth state. Check the
validation messages: the replay script can finish with exit code 0 despite mismatches.
These checks do not qualify DGX Station/Spark or headset/operator sessions.

Under IsaacLab-Arena on Isaac Sim 6.2 (2026-10-22): `HoldPolicy` held the G1 for
150 steps (joints within 0.0002 rad) and the H2 for 300; Isaac Lab replayed the G1
recording; `record_demos.py` built the G1 environment and its Isaac Teleop device up
to the CloudXR session, which needs a headset and runtime to go further.

Earlier recovery checks on Isaac Sim 6.0.1 with the repository's pinned IsaacLab/Newton stack:

- G1: camera rendering, recording, and a 299-step replay of reset wrist targets.
- H2: camera rendering, recording, and a 150-step synthetic replay including a
  2 cm left-wrist lift. Both replays produced finite joint states.
- Both IsaacTeleop retargeting pipelines constructed successfully in Kit.
- CPU tests cover workflow contracts, XR action ordering, and B/S/R recording
  boundaries.
- All configured pre-commit hooks passed for tracked and new files, and every
  workflow mode passed lint.

These recovery checks exercise the simulator and recording path; they are not successful
cloth-spreading demonstrations. A connected headset and an operator are still
required to validate end-to-end XR tracking, grasping, and manual acceptance.
