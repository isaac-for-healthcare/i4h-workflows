# v0.10 performance qualification

Reviewed 2026-12-14 at Workflows `21ad72ae`. Both issues below remain open;
this review adds no runtime fix or current-release performance benchmark.

## Navigation — NVBug 7203811

Use the [profiling guide](endoluminal-profiling.md) for capture commands.
Keep solver budget, patient, resolution, sampling, camera cadence and recording
settings matched. Report physics, rendering, control-step and loop times separately;
CPU NVTX submission time is not completed GPU solve time.

Historical Dec-10 diagnostics found a 0.048 mm live-surface crossing with free
navigation at 16 iterations and 1/1/1 wall sweeps, and 0.156 mm with the mounted
baseline at 8 iterations and 4/4/2 sweeps. These are control-boundary samples,
not bounds on substep peaks; physics and QA acceptance remain pending.
Captured traces had incomplete buffers, so they do not establish whole-capture GPU
utilization or overlap. Reduced solver budgets and changed image settings require
separate qualification; their gains are not equivalent-workload speedups.

## DGX Station rendering — NVBug 7197504

Qualification on DGX Station remains pending. A successful local x86 episode does
not resolve the historical Station streaming timeouts and NGX/DLSS failures.
Run the default case and diagnostic control sequentially on the same Station:

```bash
./run.sh surgical_reach_psm --rule-based --headless --episodes 1
./run.sh surgical_reach_psm --rule-based --headless --episodes 1 --no-cameras
```

Retain source/component revisions, driver/GPU, logs, exit codes, startup, episode
and total wall times, plus RTX timeout and NGX/DLSS error counts. Bound each attempt
at 1,200 seconds and retain failures. Repeat a passing default-camera attempt;
owner and QA acceptance require acceptable timing and errors, not completion alone.
