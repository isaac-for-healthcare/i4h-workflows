# Profiling Catheter Navigation with Nsight Systems

This page covers capturing an [Nsight Systems](https://developer.nvidia.com/nsight-systems) timeline of `endoluminal_navigation` or `endoluminal_navigation_arm` and reading which phase of a step costs what. It assumes the workflow already runs; see [Endoluminal Robotics](endoluminal-robotics.md).

## What Is Marked

`I4H_NVTX=1` turns on NVTX ranges around the catheter workflow's own per-step work. Without it the ranges cost nothing.

| Range | What it covers |
|---|---|
| `navigation.step` | One environment step on the numerical solver, physics and observations included |
| `catheter.control` | Writing the drive command into the rod solver |
| `fluoroscopy.update` | One fluoroscopy frame for every selected environment |
| `fluoroscopy.inputs` | Reading the catheter, C-arm and vessel state the frame is drawn from |
| `fluoroscopy.drr` | The patient volume projection, the Slang dispatch |
| `fluoroscopy.vessel` | The contrast-filled lumen, with `--vessel-contrast` |
| `fluoroscopy.catheter` | The catheter's attenuation in the beam |
| `fluoroscopy.dsa` | The subtracted (DSA) frame |
| `fluoroscopy.display` | Mapping each environment through its display window |
| `fluoroscopy.cine` | Blur, persistence, noise and vignette |
| `fluoroscopy.overlays` | Guidance overlays drawn on the host, the frame's one device-to-host round trip |
| `catheter.diagnostics` | The recorder's per-environment rod measurements, with `--record` |

The solvers' own kernels are not wrapped: the numerical solver and the legacy Newton rod both launch Warp kernels from inside the physics step. They appear by kernel name in the CUDA rows, inside `navigation.step` and outside every `fluoroscopy.*` range.

## Capture

Kit startup, asset loading and first-use kernel compilation take most of a short run's wall clock, so skip them with `--delay` and bound the capture with `--duration`. The values below fit a cached run on a workstation; raise `--delay` when the log shows that stepping starts later.

```bash
RUN_DIR=runs/endoluminal_navigation/$(date +%Y%m%d_%H%M%S)
mkdir -p "$RUN_DIR"
I4H_NVTX=1 nsys profile \
  --trace=cuda,nvtx,osrt \
  --delay=60 --duration=20 \
  --output="$RUN_DIR/navigation" \
  ./run.sh endoluminal_navigation --mode demo --headless \
    --patient-twin ./data/patient_twins/s0011_aorta/patient_twin.yaml \
    --run-dir "$RUN_DIR"
```

- Add `--envs 16` to see how the batch scales. The numerical solver shares one patient twin across every environment.
- Add `--catheter-backend legacy` to profile the legacy rod. It has no `navigation.step` range. `endoluminal_navigation_arm` runs the legacy rod by default; add `--catheter-backend numerical` to profile it on the numerical solver.

## Read the Report

```bash
nsys stats --report nvtx_sum,nvtx_gpu_proj_sum,cuda_gpu_kern_sum:nvtx-name --format csv \
  --output "$RUN_DIR/navigation" "$RUN_DIR/navigation.nsys-rep"
```

- `nvtx_sum` is each range's CPU time, and `nvtx_gpu_proj_sum` is the GPU time of the kernels it launched. A range with much more CPU time than GPU time is bound by launch overhead or host work.
- Divide a range's total time by the `navigation.step` instance count for its cost per step. Compare totals rather than instance counts: a step does not always render a fluoroscopy frame.
- `fluoroscopy.overlays` and `catheter.diagnostics` copy to the host, so they wait for the GPU work queued before them. A long range there usually points at the kernels before it.
- `cuda_gpu_kern_sum:nvtx-name` groups kernels by the range that launched them, which separates solver kernels from rendering kernels.

Open the report in the Nsight Systems GUI (`nsys-ui "$RUN_DIR/navigation.nsys-rep"`) to see the ranges on the timeline.

Keep reports under the run directory; they are runtime artifacts, not repository files.
