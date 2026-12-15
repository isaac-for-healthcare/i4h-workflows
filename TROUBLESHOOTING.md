# Troubleshooting

Symptom first. Each entry says how to confirm the cause and what to do about it.

Keep each run's output under `runs/<workflow>/<YYYYMMDD_HHMMSS>/`: the policy runner's
`--output_base_dir` holds its per-episode results, and a policy server's own terminal or log
holds the server's output. The policy runner's output ends with the simulator's error.

## The policy runner fails at its first request to a policy server

Start the server first and wait until it is ready before starting the runner: GR00T's server
prints `Server is ready`, and openpi's accepts connections on its port once its model has
loaded and compiled. A server downloads its
checkpoint the first time it runs, before it listens. Checkpoints range from a few GB to
38 GB, so on a cold cache this takes minutes; the download in the server's output is progress,
not an error.

Each client waits a bounded time for a reply:

| Client | Wait | Option |
| --- | --- | --- |
| `Gr00tN15RemotePolicy` | 120 s per reply | `--timeout_s` |
| `Gr00tN17RemotePolicy` | GR00T's `PolicyClient`, 15 s per reply | none; start the runner once the server is ready |
| `LiverScanPi0Policy` | 300 s for the server to answer | `--ping_timeout` |

A server on another machine is reached with `--remote_host`.

## A GR00T N1.5 or N1.6 policy server takes minutes to load

On DGX Station (GB300, aarch64) the stock load, which builds the model on the CPU and then
copies it to the GPU tensor by tensor, took 25-126 s per start. On an aarch64 host with a
discrete GPU the N1.5 and N1.6 servers therefore read the checkpoint straight into GPU memory
in bfloat16. `I4H_GR00T_LOAD_ON_DEVICE=1` chooses this load on any host, and `0` restores the
stock one; in the container, add `-e I4H_GR00T_LOAD_ON_DEVICE=1 \` to the `docker run`
command. Any other value stops the server at load with
`ValueError: I4H_GR00T_LOAD_ON_DEVICE must be 1 or 0`. On x86 both loads return the same
actions. The N1.6 GPU load keeps about 2 GiB more GPU memory reserved; the N1.5 one does not.

## A policy server stops during inference

Look at the end of the server's output. If it stops at a native error, such as
`ptxas fatal`, `LLVM ERROR` or a `F external/xla` check, the server process died and waiting
longer cannot help. The PI0 server pins jaxlib 0.5.3, whose XLA builds Triton GEMM kernels
only for the GPUs it knows. On a newer one (DGX Station GB300, compute capability 10.3; DGX
Spark GB10, 12.1) the server passes `--xla_gpu_enable_triton_gemm=false` itself, which sends
those matrix multiplies to cuBLAS. An `XLA_FLAGS` you export that already sets the option is
left as it is. The PI0 server also compiles its model with one inference while it loads, so
the first request does not pay for compilation.

## `does not fit ... The checkpoint does not match this scene`

The checkpoint passed with `--checkpoint` (or a stack server's `--model-path`) was trained for
another robot or camera set. The message names the checkpoint, the task, and each mismatch,
for example `cameras: the task sends [room, wrist], the checkpoint was trained on
[left_wrist_view, right_wrist_view, room_view]`.

- From the policy server, in `server.log`: the server compared the cameras and state/action
  groups the checkpoint records with the task's and exited 1 before loading its weights. The
  simulator never started and no action was applied.
- From the Arena client, as `... returned N action values per step ... but this scene applies
  M`: the served checkpoint's action chunk has another width than the scene's robot. The run
  stops at the first chunk, before it reaches the robot. This also covers a server reached
  with `--policy-endpoint`.

Pass a checkpoint trained for this scene. `./run.sh show <workflow> --policy` names the stack and
task that serve it, and the task manifest under `tasks/<stack>/i4h_tasks/<stack>/manifest/`
names the published checkpoint. If you are sure the checkpoint was trained for this scene,
report the message as a bug: there is no option to skip the check.

## `You are trying to access a gated repo` in a policy server's output

Some policy stacks pull a gated model. Request access on the model page, then export a token
before running:

```bash
export HF_TOKEN=hf_...
```

A repository's metadata endpoint may answer anonymously even while file access returns 403,
so being able to view the model page is not evidence that a download will succeed.

## A run fails after the simulator boots, with a traceback

`run.sh` checks the workflow, its mode, a teleoperation device and a required checkpoint
before anything starts. Arena imports the environment only after Isaac Sim has started, so
other mistakes are reported roughly 40 seconds in rather than at once:

- **An unknown environment,** in a command you run yourself, such as one `./run.sh show`
  printed. The class after `i4h_arena.environments:` must be the scene name in CamelCase,
  and the scene name follows it; `ls arena/i4h_arena/scenes/manifest` lists the scenes.
- **Options on the wrong side of the scene name.** Launcher and policy options, such as
  `--presets newton`, `--enable_cameras` and `--viz kit`, go before it; the environment's
  own, such as `--episode_steps` or `--patient_twin`, after it. `run.sh` passes options
  after `--` on after the scene name.

A policy mode whose task names no published checkpoint stops at once instead and asks for
`--checkpoint`, as do an RSL-RL checkpoint without `params/agent.yaml` beside it, a `--replay`
recording that is missing, corrupt, empty, lacks the replay metadata or top-level actions,
or has an episode index outside the recording, and a
`--presets` backend the workflow's scene cannot run on. A policy server that exits while loading stops the run; its log is
`server.log` in the run directory.

Replay input errors name the recording before Kit starts: `no recording at PATH`
for a missing file, or `cannot read recording PATH: REASON` otherwise. An invalid
`--episode N` reports the episode count and requested index; indices are zero-based
positions in Isaac Lab's `/data` key order (normally lexicographic, so `demo_10`
precedes `demo_2`), rather than the numeric suffix of a demo name.

## `Failed to create device!` from Slang fluoroscopy

Patient-CT fluoroscopy on the CUDA device, which endoluminal RL uses by default, and the
standalone `xray-simulator` CLI, whose default device is CUDA, stop with slangpy's
`RuntimeError: Failed to create device!` when Slang cannot load the CUDA Toolkit's NVRTC. The
endoluminal environments render on Vulkan and do not need NVRTC.

Slang compiles its shaders with NVRTC and loads the toolkit's unversioned `libnvrtc.so`. The
pip wheels ship only the versioned `libnvrtc.so.N`, so they are not enough. Fix it in one of
these ways:

- **Render on Vulkan.** Vulkan does not use NVRTC; it reads each frame back through the
  host. How much that costs depends on the host. On an x86 host with a discrete GPU, Vulkan
  takes several times CUDA's time per rendered frame (RTX PRO 6000: 42.7 ms against 10.5 ms).
  Before NVBug 7202940's frame changes it was roughly twice (RTX PRO 5000: 61.6 ms against
  30.1 ms). On Grace Blackwell systems, where host reads are cheap, the two were close before
  those changes: CUDA's time was about 0.82 of Vulkan's on DGX Station (GB300: 44.1 ms against
  53.5 ms) and about 0.95 on DGX Spark (GB10) (NVBug 7202940). Compare devices on the time
  per rendered frame, the `fluoroscopy.update` total over the `fluoroscopy.display` instances
  in an `--nsys-range` capture, not on single ranges: NVTX ranges time the host, and most of
  the CUDA path's queued render is charged to `fluoroscopy.wait`, the end-of-frame synchronize
  inside `fluoroscopy.update`. Before that range existed, it was charged to `fluoroscopy.display`, so
  single ranges are not comparable across versions either.
- **Install a CUDA Toolkit.** CUDA 12.x or 13.x works if it is no newer than the CUDA version
  `nvidia-smi` reports: shaders that a newer NVRTC emits are rejected by an older driver. For
  NVRTC, CUDA 12.1 with driver 580 (standalone `xray-simulator` CLI only) and CUDA 13.2 with
  driver 610 are known to work. Isaac Sim workflows, including endoluminal RL, also need the
  driver in [Requirements](README.md#requirements) (`595.99.02` or a newer production-branch
  driver), whatever toolkit you install. Slang looks under
  `CUDA_PATH` and `/usr/local/cuda*` and on the loader path; set `CUDA_PATH` to choose a
  toolkit when several are installed.

To see what is installed, run `ls /usr/local/cuda*/lib64/libnvrtc.so*`. A toolkit directory
without `libnvrtc.so` is a partial install, such as one that only provides driver headers.

## The e2e annotate stage fails episodes the simulator passed

The `annotate` stage of `scripts/e2e/run.sh` ends with `0/N succeeded` and `ValueError: no
successful episodes`, although the `record` stage reported every episode succeeded. The VLM
sees only a few sampled frames, so first look at what it was shown. Dump the frames for one
demo, from every camera, with the same sampling the annotator uses:

```bash
uv run --project tools/annotator python - runs/<workflow>/<run>/data/expanded.hdf5 <<'EOF'
import sys, h5py, numpy as np
from PIL import Image
obs = h5py.File(sys.argv[1], "r")["data/demo_0/obs"]
for cam in obs:
    v = obs[cam]
    if v.dtype == np.uint8 and v.ndim == 4:
        idx = np.linspace(0, len(v) - 1, 6).astype(int)
        Image.fromarray(np.concatenate([v[i] for i in idx], axis=1)).save(f"/tmp/annot_{cam}.png")
EOF
```

The driver grades against the `annotate` block of the scene manifest
(`arena/i4h_arena/scenes/manifest/<scene>.yaml`), and against the policy task's prompt when
there is none. If the subject is a few pixels in the graded camera, name a better view in its
`cameras`; any camera the scene records will do. If the prompt names no state a camera can
see, as `Perform a liver ultrasound.` does not, write one as the `criterion`. If success is a
motion rather than a resting place, as for a probe sweep, set `judge: trajectory` so the model
is not asked to find it in the last frame. If the model passes attempts whose action is only
brief, such as a probe that touches down at the very end, name the state that must last as
`state` with a `min_fraction`; the annotator then counts it instant by instant. Grade the same
file by hand with `--camera`, `--judge`, `--task` and `--state` until the verdicts match what
the frames show, then put those values in the manifest.

## `PermissionError` under `~/.cache/huggingface` after serving a model

An earlier `tools/annotator/scripts/vllm.sh` or `./local-agent/run.sh start` ran its model
container as root, so the folders it created in your Hugging Face cache are root-owned and a
later `from_pretrained`, `hf download` or fine-tune cannot write there. Confirm with:

```bash
find ~/.cache/huggingface ! -user "$(id -u)" | head
```

Repair the cache once:

```bash
sudo chown -R "$(id -u):$(id -g)" ~/.cache/huggingface
```

Both helpers now run the container as you. While the cache still has paths you cannot write,
they warn, print this command and fall back to the image's default user (root) so the cached
model still loads. To keep the old behaviour, set `I4H_ANNOTATOR_VLLM_DOCKER_USER=image` or
`I4H_AGENT_DOCKER_USER=image`.

## Isaac Lab's dataset tools rotate a recording's object poses

Current `./run.sh <workflow-or-scene> --replay PATH` runs Isaac Lab's `replay_demos.py`.
It requires an HDF5 `/data` group containing `demo_*` groups, a JSON object in
`/data.attrs["env_args"]`, and a non-empty top-level `actions` dataset in each demo.
A policy-runner recording may leave `env_name` empty because the launcher passes the
selected scene explicitly. Offline readers also support older `obs/actions` files;
that does not make those files compatible with simulator replay. LeRobot datasets
are not replay inputs.

v0.9.0 recordings use the earlier workflow runtime's metadata (`workflow`, `scene`,
`mode`) and may have different action and state contracts. Setting `format_version`
or adding `env_args` alone does not migrate those contracts. There is no supported
general conversion from those recordings to current simulator replay. Use a separate
checkout of the matching recording release and its matching dependencies and assets
(for example `v0.9.0` for a v0.9.0 recording), or make a new recording with a maintained
workflow. `surgical_reach_psm` and `surgical_lift_block`, and their old scenes, have
been retired on current main; choosing a new workflow does not make their recordings
compatible. Offline inspection and dataset conversion remain available through
`tools/dataset`; conversion to LeRobot is for training, not simulator replay.

A recording without Isaac Lab's root `format_version` is interpreted by Isaac Lab
as legacy WXYZ. For a recording otherwise compatible with the selected replay runtime,
and **known to contain i4h XYZW root poses**, copy it and declare the copy's quaternion
order below. This changes metadata only: it neither converts a v0.9.0 workflow
recording nor establishes replay fidelity. Do not apply it to a true WXYZ recording.

```bash
cp /absolute/path/demos.hdf5 /absolute/path/demos-xyzw-copy.hdf5
uv run --project tools/mimic python - /absolute/path/demos-xyzw-copy.hdf5 <<'EOF'
import sys, h5py
from i4h_common.episode import write_dataset_format_version
with h5py.File(sys.argv[1], "a") as handle:
    write_dataset_format_version(handle)
EOF
```

## PI0 fine-tuning stops with `wandb.errors.errors.UsageError: No API key configured`

openpi's training config enables Weights & Biases by default, and logs in before the first
step. The `openpi_pi0` trainer turns it off unless you ask for it with `--wandb` or with
`train.wandb: true` in the task manifest; an exported `WANDB_API_KEY` or a `wandb login` does
not turn it on. Its `--dry-run` prints the resolved `wandb` value and what decided it. Seeing
this error means logging was requested without a working login: run `wandb login`, set
`WANDB_MODE=offline` to log locally without an account, or drop `--wandb`. A checkout that
predates the opt-in needs `WANDB_MODE=disabled` to skip the login. Resuming, with `--wandb`,
a run that was trained without it keeps logging off and says so, because that run has no
W&B id to resume; pass `--overwrite` or a new `--output-dir` to start a logged run.

## The same `--seed` produces a different outcome

Episode outcomes can differ between runs at a fixed seed: PhysX contact and GPU scheduling
are not bit-reproducible. A camera-driven policy diverges from the first step: the cameras do
not render the same frames twice, even from the same reset state, and a GR00T action head
samples fresh noise on every inference, so two `assemble_trocar` runs at `--seed 0` start
from the same state but act differently. Treat one run as an existence proof
rather than a success rate: for anything you intend to report or compare, run several trials
and quote the ratio.

Results are not the same across hosts either: GPU PhysX contact differs between GPU
architectures (for example an x86 A40 and a DGX Station GB300), so the same seed can succeed on
one host and fail on another. Compare success rates over multiple seeds on each host.

## A G1 recording made on a retry drifts on replay

A loco-manipulation demo (`locomanip_push_cart`, `locomanip_tray_pick_and_place`) recorded on
a retry or a later episode replays with the same actions but drifts by tenths of a radian
within a few hundred steps, and the replay may drop the object. The demo's `episode_index`
and `attempt_index` attributes in the HDF5 file say whether it was. A reset leaves internal
PhysX state behind, and the balancing G1 amplifies it, so an episode that follows others in
one process does not match the same episode in a fresh process. These scenes now rebuild the
PhysX scene before every episode after the first, which takes about a second and is logged
as `rebuilt the PhysX scene for a fresh episode`. Re-record demos made before that change;
attempt-1 demos of the first episode replay as before. Teleop does not rebuild, so a teleop
demo recorded after a reset or a retry can still drift. The rebuild comes from
`third_party/isaaclab_arena_fresh_physics_per_episode.patch`, which `third_party/setup.sh`
applies to Arena.

## Isaac Sim exits 139 while it starts

On DGX Station (GB300) and DGX Spark (GB10), about one Isaac Sim start in 75 crashes one to two
seconds into Kit, before any workflow code runs: the log shows `[carb.crashreporter-breakpad.plugin]
[crash] Crash detected` with frames in `libnvidia-eglcore` (headless) or `libnvidia-glcore`
(windowed) under `libcarb.graphics-vulkan.plugin.so`, and the process ends with exit code 139.
The crash is in the NVIDIA driver while Kit creates its graphics device (NVBug 7049218);
newer R580 and R595 drivers have it too. The same command runs when started again.

On aarch64, `run.sh` does that for you once: a rule-based, policy or idle run whose simulator
ends with exit code 139 before Arena has loaded the workflow's environment prints
`the simulator crashed while Kit started ... starting it once more` and starts it again,
keeping the policy server running. A crash after the environment has loaded, or one that
already wrote to `--record`, is the run's own and ends it. Teleoperation and replay are not
restarted. Set `I4H_KIT_STARTUP_GUARD=0` to turn the restart off, or `1` to turn it on on
another host.

## Isaac Sim hangs while it starts

On DGX Spark (GB10), about one Isaac Sim start in ten, headless or windowed, stops after
`Loading experience file: .../isaaclab.python[.headless].rendering.kit` and never continues:
the simulator process has two threads, both waiting in `futex`, inside Kit's plugin startup
(`carbOnPluginPreStartup` in `libcarb.dictionary.plugin.so`), before any workflow code runs
(NVBug 7042290). The same command runs when started again.

On aarch64, `run.sh` stops a simulator that keeps two threads or fewer for 180 seconds
while Kit starts, prints `made no progress ... starting it once more`, and starts it again;
a second stuck start is stopped and the run exits with code 124. Only the startup is
watched: once Arena has loaded the workflow's environment, or the simulator has run more
than eight threads, as a started Kit does, it is waited for to the end, however few threads
it keeps while it shuts down. `I4H_KIT_STARTUP_TIMEOUT_S` sets the wait, and
`I4H_KIT_STARTUP_GUARD=0` turns the watchdog off, with the restart above. `./train.sh rl`
starts are not watched: stop a stuck trainer with `./stop.sh rl-<workflow>` and start it
again.

## A run on a second GPU stalls or uses GPU 0

On a host with several GPUs, Isaac Sim renders on all of them unless told otherwise. For
`--device cuda:N` with N other than 0, `run.sh` keeps the renderer on GPU N
(`--/renderer/multiGpu/enabled=false --/renderer/multiGpu/activeCudaGpus=N,` in the
command `./run.sh show` prints), so the window, the cameras and physics share one GPU. The
default device and `cuda:0` keep Isaac Sim's multi-GPU rendering. Kit settings you pass
after `--` with `--kit_args` come last and override these. If a run on GPU N still
stalls, start it with `CUDA_VISIBLE_DEVICES=N` and without `--device`, so the simulator sees
only that GPU.

## Processes or GPU memory left behind

Stop a run with Ctrl+C, or a background one with `./stop.sh <workflow>`, which stops the
simulator and policy server that `run.sh` started and recorded under `.run/pids.d/`. Stop a
background `./train.sh rl` run with `./stop.sh rl-<workflow>`; `./stop.sh all` also stops
trainers and the e2e visualizer. `stop.sh` stops only processes that are still the ones this
checkout recorded, and reports and skips a recorded PID that now belongs to another process. Stop
anything you started yourself by its process ID; matching on a tool or module name also stops
other people's runs on a shared machine. Stop a live scene session with `./local-agent/bridge.sh stop <scene>`. To find what is
holding a GPU, run `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv`.

## Docker: the first command takes much longer than expected

The container creates its environments into the `i4h-state` volume on first use, and how much
it creates depends on the command. `i4h-policy <stack>/<task>` installs one policy stack and
downloads its checkpoint, on the order of ten minutes and 30 GB; a simulator run installs the
arena environment and every component, which needs substantially more time and disk.

To install only what a given workflow needs, name the projects. Add one more `-e` to the
`i4h-docker` function in [docker/README.md](docker/README.md):

```bash
-e I4H_SETUP_PROJECTS="common arena tasks/gr00t_n15"
```

An unknown name is rejected before anything is installed, so a typo costs nothing. The state
volume is persistent, so whatever does get installed is paid for once per machine rather than
once per container.

## Docker: `cannot attach stdin to a TTY-enabled container`

The `i4h-docker` helper in [docker/README.md](docker/README.md) passes `-it`, which requires a
terminal. From a script, cron, or CI, drop `-t`:

```bash
docker run --rm -i ...
```

## Warp HashGrid queries return incorrect results after CUDA graph replay

[Warp issue #2426](https://github.com/NVIDIA/warp/issues/2426) tracks incorrect neighbor queries when a CUDA graph replays a captured `HashGrid.build()` after another grid build. Rebuilding one grid at different cell widths can also expose the defect. This is an upstream Warp issue, not a reason to require a private binary for all Workflows installations.

Normal setup uses stock `warp-lang==1.19.0` from the package index. It does not require `I4H_WARP_WHEEL`, a local wheel file, or a particular native-library hash. `scripts/arena_stack_artifacts.py verify-native` reports the installed library and hash as provenance only. Historical qualification reports retain the patched binary hashes actually used in those runs; their results should not be relabeled as stock-Warp qualification.

The liver retraction fixture uses mesh/BVH contact and no fluids; its adapter discards Newton's unused particle grid. A workload that captures HashGrid builds, such as a fluid scene, needs its own correctness check. The physics repository retains the regression assertions as an explicit build diagnostic:

```bash
I4H_WARP_HASHGRID_TESTS=1 arena/.venv/bin/python -m pytest   third_party/i4h-physics-simulation/numerical_sim/tests/runtime/test_hashgrid_capture.py -q
```

Those upstream-defect tests are opt-in in the pinned physics revision and do not gate ordinary setup or CPU CI. Enabling them does not fix Warp; failures remain evidence of the known issue. Do not assume that all CUDA graph workloads are affected, or that an untested newer Warp release fixes it.
