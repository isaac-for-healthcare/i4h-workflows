# v0.10 performance qualification

Reviewed 2026-12-14 at Workflows `21ad72ae`. Both issues below remain open;
timing checks do not establish physics or release acceptance.

## Navigation — NVBug 7203811

Use the [profiling guide](endoluminal-profiling.md) for capture commands.
Keep solver budget, patient, resolution, sampling, camera cadence and recording
settings matched. Report physics, rendering, control-step and loop times separately;
CPU NVTX submission time is not completed GPU solve time.

Historical Dec-10 diagnostics found a 0.048 mm live-surface crossing with free
navigation at 16 iterations and 1/1/1 wall sweeps, and 0.156 mm with the mounted
baseline at 8 iterations and 4/4/2 sweeps. These are control-boundary samples,
not bounds on substep peaks; physics and QA acceptance remain pending.
The Dec-10 traces had incomplete buffers, so they do not establish whole-capture GPU
utilization or overlap. Reduced solver budgets and changed image settings require
separate qualification; their gains are not equivalent-workload speedups.

The optional [phase budget](../../scripts/navigation_step_budget.json) covers A40
and GB300: one environment, s0011 patient, numerical solver, CUDA fluoroscopy
1024 px, 20 warmup steps and no recording. Limits are twice the recorded rc5
phase times; source revisions and driver are in the budget. It does not cover
other GPUs or workloads, or establish equivalent physics across release defaults.

```bash
python3 scripts/nsys_step_table.py "$RUN_DIR" --budget scripts/navigation_step_budget.json
```

Pass `--gpu "NVIDIA GB300"` when analyzing that GPU's capture on another host or a
host with mixed GPU models. Missing or over-budget phases exit 4; an unsupported
GPU is reported as not judged. Keep raw captures and exports in the run directory.

## DGX Station rendering — NVBug 7197504

Qualification on DGX Station remains pending. A successful local x86 episode does
not resolve the historical Station streaming timeouts and NGX/DLSS failures.
Run the default case and diagnostic control sequentially on the same Station:

```bash
./run.sh scissor_pick_and_place --rule-based --headless --episodes 1
./run.sh scissor_pick_and_place --rule-based --headless --episodes 1 --no-cameras
```

Retain source/component revisions, driver/GPU, logs, exit codes, startup, episode
and total wall times, plus RTX timeout and NGX/DLSS error counts. Bound each attempt
at 1,200 seconds and retain failures. Repeat a passing default-camera attempt;
owner and QA acceptance require acceptable timing and errors, not completion alone.
