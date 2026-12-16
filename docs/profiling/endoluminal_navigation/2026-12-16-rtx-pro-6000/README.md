# Catheter navigation throughput on the RTX PRO 6000 Blackwell

With on-screen guidance off, throughput rose from **57 environment steps per second** for one simulation to **2,690** for 256 running in parallel with fluoroscopy. Doubling the batch to 512 added **1.7% with rendering** and **15.9% without rendering**. In the second sweep, the simulator kept the image buffers at zero and continued to run the catheter physics.

![Throughput from 1 to 512 environments. With rendering, the curve levels off from 2,690 to 2,735 steps per second over the last doubling. Without rendering, throughput rises from 6,461 to 7,488.](throughput.png)

## How to read the curves

An **environment** is one copy of the simulation. A **batch step** advances all copies once. With rendering enabled and 64 environments, a batch step took 36.21 milliseconds and advanced 64 catheters. That works out to 64 ÷ 0.03621, or about 1,767 environment steps per second across the GPU.

The solid blue line shows the rendered runs in the table below. The dashed green line shows the [zero-observation runs](#zero-observation-with-no-fluoroscopy-rendering).

With rendering enabled, the GPU initially handles more work in parallel. From 1 to 16 environments, the batch took only 6 ms longer. From 256 to 512, twice the work took almost twice as long. That is why the blue line flattens. At 256 environments, the GPU delivered 98.3% of the highest measured rendering throughput and updated each view almost twice as often as at 512.

| Parallel environments | Batch step (ms) | Total steps/s | Total frames/s | Frames/s per view |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 17.43 | 57 | 28.7 | 28.68 |
| 16 | 23.60 | 678 | 339.0 | 21.19 |
| 64 | 36.21 | 1,767 | 883.6 | 13.81 |
| 128 | 54.53 | 2,347 | 1,173.6 | 9.17 |
| 256 | 95.18 | 2,690 | 1,344.8 | 5.25 |
| 512 | 187.18 | 2,735 | 1,367.7 | 2.67 |

The simulator generated one fluoroscopy frame every two steps per environment. Each detector update counts once, even when it produces several image variants. Choose a smaller batch if you need frequent updates for one view. For example, 64 environments delivered about 14 frames/s per view.

## Where the time goes

These are average milliseconds per batch step, including steps when no new image was due. Each row divides the elapsed time into separate parts. Small differences in the totals come from rounding.

| Environments | Fluoroscopy | Physics and other work | Catheter control | Recorder hooks | Scripted policy | Total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.36 | 14.56 | 0.92 | 0.49 | 0.10 | 17.43 |
| 16 | 4.19 | 17.85 | 0.96 | 0.50 | 0.10 | 23.60 |
| 64 | 13.66 | 21.02 | 0.94 | 0.48 | 0.10 | 36.21 |
| 128 | 27.04 | 25.94 | 0.94 | 0.49 | 0.11 | 54.53 |
| 256 | 55.48 | 38.14 | 0.95 | 0.51 | 0.11 | 95.18 |
| 512 | 118.84 | 66.70 | 0.95 | 0.58 | 0.12 | 187.18 |

**Fluoroscopy** grew from 8% of the step at one environment to 63.5% at 512. It includes X-ray projection, catheter attenuation, digital subtraction angiography (DSA), display filters and waits for GPU work. Turning off the on-screen guidance marks still leaves all of this imaging enabled.

**Physics and other work** is the time left in `env.step` after subtracting fluoroscopy, control and recorder hooks. It includes vessel contact, catheter mechanics, observations and simulator overhead. The profiler does not isolate all physics in one range. The scripted policy chooses the action, and catheter control sends it to the solver. Recorder hooks still run with dataset recording off.

At 512 environments, the GPU spent an average of **71.06 ms** per batch step projecting X-rays, **27.77 ms** finding the nearest vessel segment and **11.42 ms** solving catheter mechanics. These kernel times overlap the wall-clock categories above. Adding the two sets of numbers would count work twice.

Image cost also depends on movement. Across the 172 measured steps at 512 environments, median `env.step` time was 68.3 ms on the 86 steps without a new frame, 144.4 ms on the 41 that reused a projection, and 453.5 ms on the 45 that computed a new one as the C-arm moved.

## Zero observation with no fluoroscopy rendering

How fast can the simulation advance if it never produces an X-ray? A second sweep kept the image buffers at zero and skipped the detector update on **every** step. The same scripted catheter motion, physics, non-image observations and recorder hooks still ran. The policy follows a fixed schedule, so it can run without seeing an image.

| Environments | With imaging (steps/s) | Zero image (steps/s) | Zero image batch (ms) | Throughput ratio |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 57 | 61 | 16.39 | 1.06× |
| 16 | 678 | 824 | 19.42 | 1.22× |
| 64 | 1,767 | 2,663 | 24.03 | 1.51× |
| 128 | 2,347 | 4,631 | 27.64 | 1.97× |
| 256 | 2,690 | 6,461 | 39.62 | 2.40× |
| 512 | 2,735 | 7,488 | 68.38 | 2.74× |

At 512 environments, skipping imaging shortened a batch step from **187.18 to 68.38 ms**. The 118.80 ms difference closely matches the 118.84 ms measured inside fluoroscopy. Throughput still rose 15.9% from 256 to 512 without imaging, so the rendered plateau does not apply to every workload.

The zero-image run produces **zero usable frames**. It measures the cost of running the rest of the workflow and cannot evaluate a policy that needs images. A skipped frame in the normal sweep still leaves the previous image available.

## Workstation and run settings

The captures used one RTX PRO 6000 Blackwell Workstation Edition on 16 December 2026. Each row comes from one Nsight Systems capture. The plateau describes these measured batch sizes. Repeated runs would be needed to establish whether the small difference between 256 and 512 is repeatable.

| Setting | Value |
| --- | --- |
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 96 GB, CUDA device 0 |
| Host | AMD Ryzen Threadripper PRO 7965WX, 24 cores and 48 threads, 62.3 GiB usable RAM |
| OS and driver | Ubuntu 24.04.5 LTS, x86-64, Linux 7.0.0-44-generic, NVIDIA 595.112.07 |
| Power | 600 W default and enforced limit when checked. The captures did not log sustained power or clocks. |
| Simulation | Isaac Sim 6.2.0.0, Isaac Lab 28.0.2, IsaacLab-Arena 0.3.0, Newton 1.9.0, Warp 1.19.0 |
| Imaging and compute | SlangPy 0.43.1, PyTorch 2.11.0+cu130, CUDA runtime package 13.0.96 |
| Workflow | `endoluminal_navigation`, headless demo, `CatheterSweepPolicy`, numerical solver, seed 42 |
| Patient | One shared `s0011` aorta, 311 × 311 × 431 CT volume, [asset checksums](patient.sha256) |
| Timing | Physics at 120 Hz, controls at 30 Hz, detector at 15 Hz in simulated time. The table reports rates in real elapsed time. |
| Rendered sweep | 256 × 256 Slang CUDA fluoroscopy, software sampling, DSA and catheter attenuation on, guidance off |
| Measurement | Nsight Systems 2026.6.1, one 192-step episode, first 20 steps excluded, 172 measured steps |

The demo exercises the catheter and C-arm. It does not measure navigation success or model training speed. Throughput uses elapsed time in `tick` plus `env.step`. It excludes startup, warmup and time outside those ranges.

### Source revisions

| Repository | Commit |
| --- | --- |
| `i4h-workflows` | `bb6b7ebc8822dc172abfffff37d4cd61fff0f225` |
| `i4h-physics-simulation` | `dd10501bc75ae7d74db22d58f86e7a482f492ecb` |
| `i4h-sensor-simulation` | `25ed548696dd1a69b51eba63fe34be8c48ce6635` |
| `i4h-digital-twin` | `70ba6ebf74e05c8c0c77fa1ef386d71e3058baa6` |

The rendered sweep used these revisions. The zero-image sweep used an isolated copy of the same baseline with one [benchmark patch](zero-image.patch) to bypass the fluoroscopy buffer update. Its traces contain 172 `zero_image_observation` calls per run and no X-ray projection kernels.

## Reproduce the measurements

Start in a configured checkout of the workflow revision above with Nsight Systems on `PATH`. Set `PATIENT_TWIN` to the absolute path of the matching `patient_twin.yaml`. Run this Bash block once for the rendered sweep. Each capture writes to a fresh directory.

```bash
set -euo pipefail
: "${PATIENT_TWIN:?Set PATIENT_TWIN to the s0011 patient_twin.yaml path}"
mkdir -p runs/endoluminal_navigation
for n in 1 16 64 128 256 512; do
  run_dir=$(mktemp -d "$PWD/runs/endoluminal_navigation/$(date +%Y%m%d_%H%M%S)_envs${n}_XXXXXX")
  nsys profile --output "$run_dir/profile" \
    --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    ./run.sh endoluminal_navigation --mode demo --headless --episodes 1 --envs "$n" \
    --patient-twin "$PATIENT_TWIN" --catheter-backend numerical \
    --fluoro-backend slang --fluoro-device cuda --fluoro-resolution 256 \
    --nsys-range --nsys-warmup 20 --run-dir "$run_dir" \
    -- --no_fluoro_guidance 2>&1 | tee "$run_dir/console.log"
  python3 scripts/nsys_step_table.py "$run_dir" | tee "$run_dir/nsys_step_table.txt"
done
```

For the zero-image sweep, use a separate checkout of the same revision. Apply `git apply /absolute/path/to/zero-image.patch` from its root and repeat the block. Check the console for the capture opening after 20 steps and closing. Confirm 172 `env.step` calls in both modes and 86 `fluoroscopy.drr` calls only in the rendered mode.

### Compare another run

- [Scaling results](scaling.csv) give one row per capture. Compute total steps/s as `1000 × environments ÷ batch_ms`. Compare matching environment counts and image settings.
- [Phase timings](phases.csv) include nested ranges and GPU projections. A GPU projection spans the GPU work launched by a range and can overlap other ranges.
- [Download the comparison data](comparison.zip) for all 12 captures. The archive includes both summary CSVs and `steps.csv`, which lists each step’s frame type and policy and environment times in nanoseconds. It also contains a capture index, checksums, profiling settings, step tables and six Nsight CSV exports per capture. It omits native traces, event databases, environment variables and console logs.

Extract the ZIP to a temporary directory. From the pinned workflow checkout, compare a new 256-environment run with the rendered reference. The script writes step tables, so use a working copy of the reference.

```bash
REFERENCE=/path/to/extracted/comparison
NEW_RUN=/path/to/new/run
python3 scripts/nsys_step_table.py "$REFERENCE/guidance-off/envs-256" --compare "$NEW_RUN"
```

For a run without rendering, use `zero-image/envs-256` instead. Match the environment count in the folder name to the new run.
