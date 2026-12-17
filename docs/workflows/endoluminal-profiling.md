# Profiling Catheter Navigation with Nsight Systems

Use the shared `--nsys-range` profiler for numerical navigation. See [Endoluminal Robotics](endoluminal-robotics.md) for workflow setup and [the profiling skill](../../skills/i4h-workflow-profile/SKILL.md) for report analysis.

For the fluoroscopy frame time alone, no profiler is needed: every patient-CT run, which renders with Slang, prints a `[fluoroscopy] frame time on <device>` line; procedural runs without a twin print none ([Fluoroscopy device](endoluminal-robotics.md#fluoroscopy-device)).

See the [RTX PRO 6000 Blackwell report](../profiling/endoluminal_navigation/2026-12-16-rtx-pro-6000/README.md) for a worked example with throughput curves, phase timings and downloadable reference data.

## Capture warm steps

```bash
RUN_DIR=runs/endoluminal_navigation/$(date +%Y%m%d_%H%M%S)
mkdir -p "$RUN_DIR"
nsys profile --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --output="$RUN_DIR/profile" \
  ./run.sh endoluminal_navigation --mode demo --headless \
    --patient-twin /absolute/path/to/patient_twin.yaml \
    --fluoro-backend slang --fluoro-device cuda \
    --nsys-range --nsys-warmup 20 --run-dir "$RUN_DIR"
```

The capture opens after 20 completed control steps, excluding startup and first-use compilation, and closes when the rollout finishes. Increase warmup if compilation remains in the capture. `--capture-range-end=stop` stops collection while allowing the workflow to finish and write its results. Teleoperation and replay use different runners and do not support `--nsys-range`.

Add `--record` to include observation/frame export overhead, including the rod diagnostics: like the other observation recorder terms, they run only when a dataset is requested, so compare captures made with and without `--record` only phase by phase. Add `--envs 16` for a matched scaling comparison. One `--patient-twin` shares a patient across the batch; multiple values must match the environment count and preserve order. Both free and mounted navigation use numerical by default, including mounted procedural demonstrations without a twin. `--catheter-backend numerical` remains a compatibility alias. Legacy comparisons and legacy recordings require their compatible older checkout.

## Shared phase ranges

Ranges are opt-in through `--nsys-range`, including the domain phases below. Ordinary runs make no NVTX calls.

| Range | Work |
|---|---|
| `tick` | Policy action calculation |
| `env.step` | Environment step, including physics and observations |
| `record` | Recorder hooks inside stepping and resets |
| `catheter.control` | Actual routed or mounted rod drive writes, through the numerical component |
| `fluoroscopy.update` | Selected environments' fluoroscopy update |
| `fluoroscopy.inputs` | Catheter, C-arm and vessel input preparation |
| `fluoroscopy.drr` | Slang patient projection |
| `fluoroscopy.overlays` | Guidance overlays rasterized on the host after the projection is queued, and uploaded |
| `fluoroscopy.vessel` | Contrast-filled lumen |
| `fluoroscopy.catheter` | Catheter attenuation |
| `fluoroscopy.dsa` | Subtraction |
| `fluoroscopy.display` | Per-world display mapping |
| `fluoroscopy.cine` | Blur, persistence, noise and vignette |
| `fluoroscopy.composite` | Guidance overlays composited onto the frames on the device |
| `fluoroscopy.wait` | End-of-frame wait for the frame's queued GPU work, when the simulation tensors are on a CUDA device (in navigation, with both `--fluoro-device cuda` and `vulkan`) |
| `catheter.diagnostics` | Rod measurements on every policy-runner step of a `--record` run; absent without `--record` |

Physics kernels appear in `env.step` outside the sensor and recorder phases. CPU NVTX durations measure host submission and waiting, not completed GPU execution; CUDA operations are generally asynchronous. Compare the CUDA kernel and memory-transfer rows with the launch ranges before attributing cost. CPU work need not synchronize, while device-to-host copies and scalar reads may wait for queued work.

CUDA fluoroscopy avoids the Vulkan projection's host transfer, but provider inputs, guidance overlays, and diagnostics can still copy data. The sensor reads its environment mask to the host once per update, before any frame is queued. Overlays are rasterized on the host into small palette-index layers, uploaded once and composited on the device, so no frame is read back. The torch work inside the frame (overlays, display, cine and output writes) makes no synchronizing call after that mask read, so most of the frame's queued GPU time shows in `fluoroscopy.wait` rather than in the display, cine or overlay ranges.

Slang's own calls are not covered by the torch checks, but a `torch.profiler` (CUPTI) timeline of the sensor and renderer on CUDA, outside Isaac Sim (40 frames on an RTX PRO 6000), shows no CUDA synchronize or blocking-copy call in `fluoroscopy.drr` or `fluoroscopy.dsa` either.
`fluoroscopy.dsa` still takes about 3.2 ms on the host with only about 0.15 ms in CUDA calls; that time is not explained yet and may be a wait inside the second Slang dispatch. On that GPU the frame is bound by the two patient marches (DRR and DSA, about 3.9 ms of GPU time each per 1024 px frame); `fluoroscopy.display` takes about 0.25 ms on the host, `fluoroscopy.cine` about 1.5 ms (kernel launches), `fluoroscopy.composite` about 0.13 ms, and `fluoroscopy.wait` about 2.1 ms. The overlay rasterization in `fluoroscopy.overlays` (about 1 ms) runs entirely while the DRR march executes.

Diagnostics use one batched position copy per measurement and additional containment reads. None of this means the entire step has only one host round trip. A long host range may include both its own work and waiting for earlier kernels.

```bash
python3 scripts/nsys_step_table.py "$RUN_DIR"
```

The helper exports `profile.nsys-rep` into `nsys/stats_*.csv` and writes `nsys/step_table.json`, dividing phase totals by completed captured `env.step` instances for per-control-step costs. Rendering need not happen every step. Compare matched solver, patient, environment count, warmup, recording, and rendering settings. Keep reports in the run directory.

For a matching A40 or GB300 capture, add `--budget scripts/navigation_step_budget.json` to check the [navigation phase budget](../../scripts/navigation_step_budget.json).
