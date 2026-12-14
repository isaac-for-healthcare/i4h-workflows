# Catheter Navigation Profiling Audit

This page records the profile and audit findings for the v0.10 catheter navigation optimization (PoR DLV-010-40, NVBug 7203811): which phases of a navigation control step were the bottlenecks, which change fixed each one, and the per-step cost before and after on the same host. The capture method is [Profiling Catheter Navigation with Nsight Systems](endoluminal-profiling.md); the guard that keeps the fixed phases fixed is [Step-time budget](#step-time-budget).

## How it was measured

One capture per commit on each host, with the documented command (20 warm steps, then the rest of the demo rollout; 172 captured control steps every time), tabled with `scripts/nsys_step_table.py`:

```bash
RUN_DIR=runs/endoluminal_navigation/$(date +%Y%m%d_%H%M%S)
mkdir -p "$RUN_DIR"
nsys profile --output "$RUN_DIR/profile" --force-overwrite=true --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  ./run.sh endoluminal_navigation --mode demo --seed 0 --headless \
    --patient-twin /absolute/path/to/s0011_aorta/patient_twin.yaml \
    --fluoro-backend slang --fluoro-device cuda --run-dir "$RUN_DIR" --nsys-range --nsys-warmup=20
python3 scripts/nsys_step_table.py "$RUN_DIR"
```

| | Before the fixes | After the fixes |
| --- | --- | --- |
| Commit | `7eed234d` (v0.10.0-rc3 with its `./setup.sh` fix, #353) | `ebb1151d` (v0.10.0-rc5) |
| x86_64 host | NVIDIA A40, driver 595.99.02, CUDA 13.2 | same host |
| aarch64 host | DGX Station, NVIDIA GB300, driver 595.99.02, CUDA 13.2 | same host |

Both commits ran with one environment, the numerical solver (the armless default), the s0011 patient twin built by `./tools/patient_twin/run.sh` as [Endoluminal Robotics](endoluminal-robotics.md) documents, CUDA fluoroscopy at the default 1024 px, no `--record`, and Nsight Systems 2025.3. The rc3 tables use the rc5 `scripts/nsys_step_table.py` on the rc3 reports, since the script is newer than rc3.

## Findings

Each row is a bottleneck the profile showed, in milliseconds per control step (`ms/step` of `scripts/nsys_step_table.py`), with the change that removed it.

| GPU | Phase | Bottleneck | Fix | Before (ms/step) | After (ms/step) |
| --- | --- | --- | --- | --- | --- |
| A40 | `env.step` | Rod solve as a one-thread-per-environment Thomas sweep; vessel containment scanned one lane per sample; per-substep host syncs for the C-arm pose and drive axis; the route rail feed as about a hundred small kernels per substep | #373, #384, #387, #388 | 288.7 | 47.7 |
| A40 | `record` | Catheter diagnostics copied the rod to the host and measured it on every step, without a dataset | #373 | 29.9 | 1.0 |
| A40 | `fluoroscopy.update` | Host round trips and syncs in the Slang frame (vessel tint percentile, overlays read back, numpy vessel wall), one catheter launch per environment, eager cine blurs | #355, #368, #385, #390 | 29.1 | 12.4 |
| GB300 | `env.step` | Rod solve as a one-thread-per-environment Thomas sweep; vessel containment scanned one lane per sample; per-substep host syncs for the C-arm pose and drive axis; the route rail feed as about a hundred small kernels per substep | #373, #384, #387, #388 | 238.3 | 44.3 |
| GB300 | `record` | Catheter diagnostics copied the rod to the host and measured it on every step, without a dataset | #373 | 26.1 | 1.8 |
| GB300 | `fluoroscopy.update` | Host round trips and syncs in the Slang frame (vessel tint percentile, overlays read back, numpy vessel wall), one catheter launch per environment, eager cine blurs | #355, #368, #385, #390 | 21.0 | 9.5 |

The whole step (`tick` + `env.step`) went from 290.2 to 47.9 ms on the A40 (6.1x) and from 241.2 to 44.8 ms on the GB300 (5.4x). Without a dataset the `catheter.diagnostics` range (24.9 ms on the A40, 16.5 ms on the GB300 before) no longer runs. Inside the frame, `fluoroscopy.display` fell from 12.4 to 0.3 ms (A40) and from 7.4 to 0.4 ms (GB300).

The fixes are described with their own measurements in the pull requests and in the [Changelog](../../CHANGELOG.md): #355 keeps the vessel wall on the GPU, #368 removes the frame's host round trips, #373 solves the rod by block cyclic reduction and records diagnostics only into a dataset, #384 and #388 drop per-substep and per-step host synchronizations, #385 integrates every environment's catheter in one launch, #387 graphs the route rail feed, and #390 graphs the cine blurs. #379 made the iteration budgets overridable for measuring them.

## Open bottlenecks

These remain after the fixes and are not yet addressed:

- `fluoroscopy.update` is now the largest phase after physics: 26% of the A40 step and 21% of the GB300 step, bound by the two patient marches (DRR and DSA).
- `fluoroscopy.dsa` still spends about 3.7 ms (A40) and 1.1 ms (GB300) of host time per step with little CUDA work in it; see [Shared phase ranges](endoluminal-profiling.md#shared-phase-ranges).
- `fluoroscopy.overlays` takes 3.2 ms of host time on the GB300 (1.4 ms on the A40); it overlaps the DRR march, so it does not add to the frame, but the CPU is busy for it.
- With more environments fluoroscopy dominates the step (see the 16- and 64-environment figures in the Changelog); navigation RL renders at 256 px for that reason.

## Step-time budget

`scripts/navigation_step_budget.json` holds, for each GPU above, a limit per phase of the findings: twice its after figure. A capture of the same workload is checked with:

```bash
python3 scripts/nsys_step_table.py "$RUN_DIR" --budget scripts/navigation_step_budget.json
```

It exits 4 and names the phase when a fixed bottleneck comes back, and reports a GPU without an entry as not judged. Re-measure with the command above and update the findings and the budget together when a change makes a phase faster or a new GPU is profiled.
