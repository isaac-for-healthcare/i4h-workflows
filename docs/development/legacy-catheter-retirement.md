# Legacy catheter retirement qualification

> Historical December 14 qualification at the revisions listed below. Current main integration and repeated evidence are documented in [the December 15 refresh](legacy-catheter-retirement-refresh.md).

Status: implementation and local qualification complete. Required hosted GPU CI is tracked on the current Workflows PR head; all required checks must pass before merge. Two skill signatures remain assigned to a maintainer.
Do not merge the deletion stage until the Workflows migration passes its correctness gates.
Performance differences are reported and do not gate retirement. No release tag is rewritten.

## Change sequence

1. Physics [PR #90](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/90), `fc4d152294584eeb8e355f4448dca3eb749590c1`: numerical anatomy variants, unequal lengths/masses, variant-aware inertia/material/control, per-world mounts and explicit padded reconstruction. Legacy remains available. The final review fixes also reject mismatched declared controller free-node counts and accept valid per-environment SI rigidities.
2. This Workflows migration: numerical-only navigation and RL profiles, solver-independent specifications/markers, patient-aware mounted placement, native vessel motion/contrast and schema-2 continuation. Legacy recordings require their original compatible release; offline dataset tools remain available.
3. Physics [PR #91](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/91) deletes the package. Its merge is gated on Workflows qualification and merge. Workflows pins immutable revision `f80120f43cf037801fb365ad3c75140c695f6b87`, incorporating those reviewed support fixes. Preserve that commit when merging, or refresh the pin to the final merged revision before release. Earlier measurements and installation evidence explicitly name the preceding `6a415bed` revision; final-pin checks are listed separately.

The implementation starts from Workflows `c9d00786` and physics `1675b89`, refreshed against current main before work. Cristiana's `94248edd` and `b09f401` histories were implementation inputs. Existing dirty checkouts are preserved in separate worktrees.

## Compatibility

- One `--patient-twin` shares a patient; a list must match the environment count and preserves order.
- `--catheter-backend numerical` remains accepted. `legacy` fails before launch with a compatible-release message.
- Schema 2 stores each episode's own anatomy identity, physical configuration (including live Model/material values), padded layout, numerical/controller state and renderer/RNG/C-arm/contrast histories. Selected mixed-patient replay reconstructs one episode without loading the other patients.
- Source/configuration/anatomy and every shape/dtype are validated before state restoration. Legacy, metadata-less and older numerical continuations are rejected. Workflows `c9d00786` and its rc5 physics pin remain the reference for older legacy replay.
- Action/observation widths, success criteria, workflow budgets and image defaults remain unchanged.

## Current evidence

| Check | Result |
| --- | --- |
| Physics full runtime/package suite | Final pin `f80120f`: 1,587 passed, 22 skipped (25m34s); eager/captured mixed anatomy, unequal lengths and reviewed binding guards included |
| Six numerical package builds and artifact/private-access checks | Passed; physics changed-file pre-commit passed |
| Workflows CPU CI | Run 49379252950 at combined source `778502e3` passed: core/common 1,843 passed, 14 skipped; mimic 22, Cosmos 8, annotation 93, dataset 84, RL 283 passed and 1 skipped; 63.0% aggregate coverage |
| Final Arena suite | Workflows `76af4a54` / physics `f80120f`: 1,728 passed, 8 skipped, 127.54 seconds |
| Physical references | All five passed with original tolerances and the original four-iteration elastic-reference configuration |
| Selected episode/configuration/continuation | 23 passed, including live material values and standalone padded reconstruction |
| Vessel contrast | 18 passed, including non-cubic RAS/metre geometry, nonzero bolus, exact transport-history continuation and peer reset isolation |
| Clean locked Arena installation | Final main-integrated graph installed 383 packages; 389 distribution metadata entries include source metadata. Legacy and `orjson` are absent; all six numerical imports resolve the final deletion tree |
| Final recordings / replay | 21 episodes in six recordings inspected; four selected replays completed all 192 steps within 0.1 mm; fresh free/mounted continuation probes pass exactly |
| Maintained RL profile bridges | Defaults 8 free / 4 mounted: 32 steps each, action width 4, state width 15, RGB 256, finite rewards and peer reset isolation; no model/training |
| Real-patient continuation | Visible free catheter and mounted two-environment cases pass exact state/observation/trajectory restoration, selected reset/restore, action limits and timeout; fresh-process free continuation also passes exactly |
| Benchmarks / Nsight attribution | 48 shared-real-patient runs accepted; four 200-step Nsight captures complete; mixed-real cases unavailable |
| Compatible checkpoints / physical input hardware | Unavailable / unqualified |
| Local skill validation | NV-BASE passed, 0 errors and 17 warnings; all 15 eval schemas passed |
| Skill signature | 13/15 match; `i4h-workflow-validate` and `i4h-workflow-dataset-replay` need new NVSkills service signatures after their numerical-default updates; the user assigned signing to a maintainer |

The complete CPU CI result above is versioned to `778502e3`. Subsequent source changes are the GPU smoke manifest correction (47 runner tests passed) and comments; final Arena/native/bridge checks use clean `76af4a54`. This report is the only later tracked change. Required hosted checks are lint, documentation links, copyright and `blossom-ci`; signing and approval remain with maintainers.

The final physics suite's 22 skips are explicit: eleven Isaac Lab imports absent from its standalone environment, nine opt-in upstream Warp HashGrid-capture regression cases, one additional digital-twin artifact, and one opt-in render case. Native Arena integration is qualified separately; these skips are not passes. `final-physics-suite.log` and its JUnit XML retain every reason. Both final-pin Arena runtime checks (existing and fresh locked environments) also passed.

Raw logs, failed attempts, inspection JSON and baseline records are retained under `runs/endoluminal_navigation/20261214_legacy_retirement/`; mode-specific outputs use separate run directories. The mounted procedural recording and three reviewed fluoroscopy frames are under `runs/endoluminal_navigation_arm/20261214_retirement_procedural_visible_retry/`.

## Failure history and configuration fidelity

The first physics full run found two regressions from float32 reciprocal rounding in variant masses. Restoring the original float64 reciprocal-before-float32 cast fixed them; the current full solver suite passed.

The initial beam-test port accidentally used the numerical no-vessel default of one iteration. Both clean numerical baseline and candidate failed the unchanged axial-force tolerance. The original legacy elastic reference uses four Newton iterations. Matching those four iterations made all five reference cases pass without changing tolerances or production scene budgets. The one-iteration and baseline logs remain available.

The first mounted recording failed because source egg-info shadowed editable distribution metadata. Recording now resolves the checked source actually running when `direct_url.json` is absent. A fresh same-mode run completed and its HDF5 was inspected.

Transport replaces its concentration allocation during substeps. The numerical binding now rebinds restored history before advancing and copies each result back to its persistent per-environment state. A nonzero-bolus regression verifies exact restored evolution and peer isolation.

The artificial vertical mounted fixture also found a vertical access tangent canceling the 45-degree introducer reference vector. A transverse reference is used only for that degenerate direction, keeping ordinary placement unchanged. Its mount quaternion and reconstructed root pass the original physical tolerances.

The initial real-patient contrast check found that vessel rendering read raw RAS coordinates and raw mask order as canonical LPS/KJI. The migration now uses `PatientTwin.centerline()` and `vessel_mask_kji()`. Geometry/image-quality defaults are preserved.

Clean installation encountered the host's relocated UV cache across filesystems and exhausted most free root space on an initial retry. Task-owned cache/environment directories were moved to the data disk, preserving their paths. Installation then passed. Isaac Sim's namespace package bootstrap requires regular package-root files; the affected kernel distribution was installed with copy mode. Common and Arena use separate environments.

The retained tests of removed legacy manager/config APIs and dedicated legacy cleanup kernels are retired with their implementations. Shared geometry, material, policy/device/recorder assertions remain; contact and elastic physical references run against numerical. Numerical runtime/package tests cover the replacement containment, topology, inertia and reset behavior. Physical assertions and tolerances are not relaxed.

The first native replay exposed duplicate argument values leaking through the Lab/Arena unknown-argument intersection. Attaching the internal replay values to their flags fixes the launcher without changing the shared Isaac Lab checkout. Fresh replay then exposed incomplete sensor-configuration reconstruction. Schema 2 now stores and restores the actual supported fluoroscopy settings, including contrast, detector shape, DSA and attenuation settings, while retaining runtime class/device/patient wiring from the checked source. Conflicting explicit launch settings fail. Configuration/type failures are checked before mutation. The full Arena suite passed 1,718 tests after this correction.

CPU CI initially failed 37 command-construction fixtures because they unexpectedly required an installed Arena environment to resolve numerical provenance. Those unit fixtures now supply their collaborator explicitly; production provenance checks are unchanged and exercised by clean-install and native checks. The complete focused command/configuration tests passed 316 cases, including a fixture with Arena absent. Earlier failed CI logs remain available.

Main advanced during qualification to `1132100c` (phase budgets and the upstream `orjson` exclusion). That main is integrated, preserving numerical-only guidance and the existing phase-budget tooling. Locked synchronization passed, followed by another fresh Arena installation from the merged graph: legacy and `orjson` are absent, all six numerical imports resolve the final deletion revision, and runtime/native-pin checks pass. The merged configuration passed 389 focused CPU tests, the full Arena suite (1,718 passed, 8 skipped), and full-repository pre-commit checks.

The first benchmark attempt completed one legacy and one numerical sample, then the second legacy startup segfaulted while its periodic traceback timer was dumping the stack. The completed samples remain preliminary and are excluded from the final matrix aggregate. The driver no longer installs a periodic traceback timer, persists Python failures before Kit shutdown and passes an explicit failure exit code; the harness also requires a complete result file. The crash's cause remains unattributed. Subsequent baseline failures are retained and reduce available benchmark coverage; numerical non-resource failures stop qualification.

A final replay review found that native `--episode` selects a position in the HDF5 group's iteration order, while the initial reconstruction helper selected `demo_N` and sorted suffixes numerically. That selected the wrong configuration after `demo_9`, for sparse names, or for tracked-order groups. Reconstruction now follows the exact native order.
Three before-fix regressions failed and pass with the correction; the focused CPU set passes 393 cases, including a profiler guard that rejects the retired solver before simulator import unless a compatible older checkout is explicitly selected. The replay skill and its evals now cover legacy-release compatibility and `demo_10` at replay index 2. Local NV-BASE again passed with 0 errors and 17 warnings; all 15 eval schemas passed. Service signing remains with a maintainer.

Measurements retain their actual per-case source revisions. Free numerical cases use `0f9516eb`; mounted numerical cases use the concurrent commit `ea545671`, which is preserved in the final combined source `969ac814`. That commit corrects recorded iteration counts, shared-patient recording diagnostics and idempotent direction serialization. All measurements use physics `6a415bed`; the final installation pin is `f80120f`. No stepping kernel, iteration default or image setting changes between those measured Workflows revisions. One mounted numerical attempt crossed the uncommitted source update; it is excluded from primary aggregates and replaced by an identical clean attempt. Raw evidence retains both. Baseline cases use Workflows `c9d00786` and physics `1675b89`.

The final replay-index correction does not alter stepping code. Earlier native recordings below establish their stated cases on their recorded source revisions. Final-source recording/replay, including a twelve-episode selection and a shared real-patient batch, was repeated after the captures because strict common-source identity deliberately invalidates earlier development continuations.

The final GPU CI log (Blossom status for `778502e3`, uploaded in Actions run 49385775438) ends during free numerical navigation startup, after Kit initialized,
without a traceback or a recorded process exit code. Its cause is unresolved; this is a failing required check, not an inherited-failure exemption. A separate
static audit found a later GPU smoke still explicitly selecting `legacy`. The suite now covers free numerical, mounted numerical and static aorta
demonstrations; all 47 runner/recording-verification tests pass. A local invocation initially hit this host's Snap `uv` confinement wrapper; rerunning with the
installed UV binary on PATH passes, with both logs retained. The final native queue also reproduces the CI's procedural free/Vulkan launch. A passing local case
cannot by itself turn the failed hosted check green.

The existing authorized build request was rerun, but the service rejected it with `Job re-run not allowed !!!` before triggering a GPU job (Actions run 49376668898, attempt 3). A fresh `/build` request is required; the authorization log is retained. No signing request was made. The user then authorized a fresh [`/build` request](https://github.com/isaac-for-healthcare/i4h-workflows/pull/411#issuecomment-7714161659); the hosted GPU runtime job was dispatched. Read its current result on the PR head rather than inferring a pass from dispatch. The matching local procedural free/Vulkan command completed successfully with exit 0 on the final pin; that does not replace the hosted result.

## Benchmark method

The primary shared-real-patient matrix contains three sequential repetitions for each solver, scene and environment count: free catheter 1/8/16/64, mounted arm
1/4/16/64. Initial attempts use 20 warmup and 200 measured control steps. A one-second process-memory audit found late 76 MiB growth in three mounted baseline
attempts; their matched solver pairs are repeated with 100 warmup steps before their timing is accepted. Original attempts and per-run warmup counts remain
explicit. All use the same scripted action, CUDA fluoroscopy at 256 pixels with hardware sampling enabled and DSA disabled. Cameras are enabled and the
simulator is headless. Production image settings and step budgets are unchanged. The baseline uses 32 contact iterations, four vessel/pre-sweeps and two
containment passes; numerical uses its maintained free defaults (16/1/1/1) and mounted defaults (8/4/4/2). These are native-default product comparisons, not
equal-iteration solver microbenchmarks.

End-to-end samples use a completion fence at each control-step boundary, without synchronizing physics/render/fluoroscopy phase timers or enabled NVTX ranges. The matched driver retains lightweight host input/loop timestamp reads. Environment-steps/s is total completed environment steps divided by total sampled time. Summary values are medians of the three run medians, p95 values and throughputs respectively; raw samples and the range of run medians are retained. Startup, warmup and sampled memory are separate. Module build/load times are retained in stdout; shader compilation has no isolated timer and remains included in startup/warmup. A one-second `nvidia-smi` sampler can miss transient peaks; Torch allocator peaks exclude native Warp/Slang allocations.

Unrelated GPU processes are preserved, and other workstreams changed GPU load during this session. This is not an exclusive-host measurement. Co-resident PIDs, memory, GPU utilization, clocks and power are retained per attempt. CPU validation also overlapped part of the session. Variable tail latency therefore cannot be attributed solely to the solver. No rendering quality change or unrelated optimization is included.

The matrix manifest, patient artifact hashes, command lines, dependency versions, raw samples, stdout, resource samples and failures live under `runs/endoluminal_navigation/retirement_benchmark_20261214_185719/` and matching mounted run directories. The aggregate excludes the abandoned initial attempt and the dirty-source crossover. Forty-eight repeating-mixed-real-patient attempts are unavailable because only one prepared real patient bundle exists. Synthetic structural qualification does not replace them. Separate Nsight captures attribute phases; their instrumented times are not substituted for primary end-to-end results.

Final support review corrected two constructor/prepare paths: mismatched controller free-node declarations now fail before stepping, and SI rigidities validate their expanded per-environment values. The deletion branch incorporates support commit `fc4d152` in `f80120f`; 38 focused regressions pass, all six wheels/sdists build and pass artifact checks, and fresh locked Arena and wheel-import checks pass with the actual `catheter_vasculature_solver` module, distribution and source tree absent. The final-pin runtime/package suite passed 1,587 tests with 22 skips; final-pin native recording/replay passed as listed below. The measured `6a415bed` stepping kernels are unchanged by these validation corrections, but the report does not relabel those measurements as final-pin runs.

## Shared-patient benchmark results

The final aggregate contains 48 accepted runs: three per solver/scene/environment-count group, with 200 measured steps each. All workload processes completed successfully. Seven attempts are excluded: the dirty-source crossover and six original members of the three matched pairs repeated with longer warmup. All six 100-step-warmup replacements have stable sampled process memory. Accepted measured sections contain no logged module builds or loads. Raw statistics, exclusions and per-run warmup counts are in the matrix's `summary.json` and `runs.csv`; replacement manifests remain under `20261214_legacy_retirement/`.

| Scene | Environments | Legacy median / p95 (ms) | Numerical median / p95 (ms) | Legacy / numerical environment-steps/s |
| --- | ---: | ---: | ---: | ---: |
| Free | 1 | 580.476 / 669.065 (3 runs) | 36.613 / 119.385 (3 runs) | 1.68 / 19.10 |
| Free | 8 | 584.792 / 607.099 (3 runs) | 28.231 / 37.778 (3 runs) | 13.67 / 279.50 |
| Free | 16 | 606.433 / 637.635 (3 runs) | 30.285 / 42.647 (3 runs) | 26.56 / 504.70 |
| Free | 64 | 728.839 / 797.222 (3 runs) | 71.894 / 121.816 (3 runs) | 88.15 / 952.53 |
| Mounted | 1 | 519.207 / 738.488 (3 runs) | 22.428 / 27.547 (3 runs) | 1.83 / 43.97 |
| Mounted | 4 | 542.947 / 555.527 (3 runs) | 25.788 / 31.893 (3 runs) | 7.37 / 152.10 |
| Mounted | 16 | 554.679 / 577.538 (3 runs) | 31.044 / 41.795 (3 runs) | 28.78 / 509.09 |
| Mounted | 64 | 670.846 / 708.299 (3 runs) | 69.182 / 87.075 (3 runs) | 94.72 / 1092.63 |

Startup cells show median app / environment / warmup seconds. Memory cells show maximum sampled whole-process / measured Torch allocator MiB across accepted runs.

| Scene | Environments | Legacy startup (s) | Numerical startup (s) | Legacy memory (MiB) | Numerical memory (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Free | 1 | 7.26 / 108.52 / 12.41 | 6.36 / 12.25 / 1.21 | 4058 / 14.15 | 3860 / 14.11 |
| Free | 8 | 5.59 / 114.76 / 11.68 | 6.45 / 17.09 / 0.65 | 4146 / 55.75 | 3914 / 55.42 |
| Free | 16 | 5.34 / 115.89 / 11.98 | 5.32 / 12.00 / 0.72 | 4206 / 104.96 | 3974 / 104.30 |
| Free | 64 | 7.19 / 139.05 / 14.69 | 5.65 / 14.93 / 1.33 | 4548 / 375.06 | 4378 / 372.43 |
| Mounted | 1 | 5.22 / 130.71 / 15.88 | 5.10 / 22.50 / 3.02 | 4150 / 14.19 | 4102 / 14.14 |
| Mounted | 4 | 4.96 / 114.79 / 13.58 | 5.26 / 28.50 / 2.04 | 4258 / 31.38 | 4102 / 31.21 |
| Mounted | 16 | 5.33 / 121.52 / 15.64 | 5.21 / 28.54 / 1.60 | 4544 / 105.02 | 4176 / 104.35 |
| Mounted | 64 | 11.36 / 153.86 / 14.46 | 5.43 / 32.20 / 1.75 | 9238 / 375.24 | 4582 / 372.58 |

These shared-patient results favor numerical under the existing native defaults. They do not establish mixed-real-patient parity or learned-policy throughput. The benchmark includes scripted input, simulation, observations and fluoroscopy; model inference and dataset recording are outside this workload.

## Nsight attribution

Four separate reports contain 200 measured control steps each, using Nsight Systems 2026.1.1 on GPU 0, headless with cameras enabled and the same CUDA image settings. Free cases use eight environments and 20 warmup steps; mounted cases use four environments and 100 warmup steps. Report paths, relative to the worktree root:

- Free legacy: `runs/endoluminal_navigation/retirement_nsys_20261214_210410/legacy/profile.nsys-rep`.
- Free numerical: `runs/endoluminal_navigation/retirement_nsys_recovery_20261214_214338/numerical/profile.nsys-rep`.
- Mounted legacy: `runs/endoluminal_navigation_arm/retirement_nsys_recovery_20261214_214338/legacy/profile.nsys-rep`.
- Mounted numerical: `runs/endoluminal_navigation_arm/retirement_nsys_recovery_20261214_214338/numerical/profile.nsys-rep`.

The following diagnostic table is milliseconds per control step, averaged over each capture. It partitions same-thread host wall ranges without double-counting nested fluoroscopy; blocked CUDA API time remains within its host scope. Other host is unassigned work within `env.step`. Fence/loop includes pending GPU completion and Python loop overhead outside that range. These instrumented means are separate from the primary uninstrumented median/p95 results.

| Scene/backend | Capture mean | Physics | Control | Fluoro | Render | Other host | Input | Fence/loop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| endoluminal_navigation/legacy | 505.328 | 234.158 | 194.326 | 5.416 | 0.000 | 71.371 | 0.011 | 0.046 |
| endoluminal_navigation/numerical | 25.998 | 0.922 | 0.808 | 5.902 | 0.000 | 18.315 | 0.011 | 0.041 |
| endoluminal_navigation_arm/legacy | 565.184 | 274.795 | 2.015 | 4.562 | 0.000 | 283.752 | 0.011 | 0.049 |
| endoluminal_navigation_arm/numerical | 30.267 | 2.017 | 0.399 | 4.594 | 0.000 | 23.183 | 0.011 | 0.063 |

No viewport-render scope executes in these headless captures; fluoroscopy rendering is included in its own scope. The CUDA graph's GPU physics duration is unknown in the recovered standard export: graph-level tracing does not give a complete kernel-level projection. Other-host time and any asynchronous GPU work contributing to it remain unattributed; a small host physics scope does not imply a correspondingly small GPU physics cost. Inclusive GPU-projection ranges retained in the JSON are non-additive and may contain gaps.

The original free numerical node-level capture executed all 200 steps but stalled during profiler shutdown and produced no report. Only its owned profiler/target processes were terminated; the failed attempt remains explicitly excluded. Recovery replaces only the profiler start/stop hooks with a bounded NVTX capture range, traces CUDA graphs at graph level, and disables CUDA event tracing. `nvtx-range-driver.diff` records the driver-only change; production stepping and image settings are unchanged. The valid original free legacy report is reused, while the other three reports use this recovered tracing configuration. Profiler-configuration differences further limit causal comparisons.

The free legacy trace records 1,344,600 `cuLaunchKernel` calls and 36,100 `cudaMemcpyAsync` calls; numerical records 1,800 `cudaGraphLaunch` calls, 71,100 `cudaLaunchKernel` calls and 23,500 `cudaMemcpyAsync` calls. API blocking and host dispatch differ substantially, but native iteration counts, graph tracing and other-host costs prevent an algorithm-only attribution. No independent optimization is bundled with retirement. Raw reports, SQLite exports, per-phase/API/kernel tables, commands and the failed attempt are retained; `final-nsys-attribution.json` and `final-nsys-recovery-manifest.json` identify them.

## Native recordings and replay

Final-pin qualification uses clean Workflows `76af4a54` and physics `f80120f`. The six recordings below contain 21 episodes in total; every listed run and replay exited 0. Manifest and complete inspection: `combined-final-native-manifest.json` and `combined-final-native-inspection.json` under the aggregate evidence directory.

Run names below have prefix `20261214_222331_retirement_final_` under `runs/<workflow>/`. Recordings are `demos.hdf5`, commands `command.json`/`run.json`, and results `outputs/*/episode_results_rank0.jsonl`. Large HDF5 outputs are backed by the data disk through these run paths. Demos remain unscored and do not establish arrival success.

| Workflow / case suffix | Episodes | Steps / action width | Options |
| --- | ---: | --- | --- |
| `endoluminal_navigation` / `ci_procedural_free` | 1 | 192 / 4 | headless; Vulkan; seed 0; `--mode demo --record` |
| `endoluminal_navigation` / `shared_real2` | 2 | 192 / 4 | visible; CUDA; vessel contrast; `--mode demo --record` |
| `endoluminal_navigation` / `mixed12` | 12 | 192 / 4 | visible; CUDA; vessel contrast; `--mode demo --record` |
| `endoluminal_navigation_arm` / `mixed4` | 4 | 192 / 4 | visible; CUDA; vessel contrast; `--mode demo --record` |
| `endoluminal_aorta_fluoroscopy` / `static_regression` | 1 | 115 / 3 | visible; default Vulkan; `--mode demo --record` |
| `endoluminal_navigation_arm` / `procedural` | 1 | 192 / 4 | visible; default Vulkan; `--mode demo --record` |

All 21 episodes passed finite action/tip/attenuation and expected RGB shape/dtype checks. The eight-row first/middle/final contact sheet (24 frames from selected episodes) was reviewed: real-patient vessel contrast and C-arm projection changes are visible; synthetic backgrounds qualify structure only. Artifact: `combined-final-fluoroscopy-contact-sheet.png`. The visible real free scene and C-arm display were also reviewed in `final-real-free-visible.png`. One occluded desktop capture was excluded and deleted.

| Workflow / replay case | Source recording case | Native demo / replay index | Frames / action width | Maximum tip deviation (mm) |
| --- | --- | --- | --- | ---: |
| `endoluminal_navigation` / `shared_real2_replay` | `shared_real2` | `demo_1` / 1 | 192 / 4 | 0.0239 |
| `endoluminal_navigation` / `demo10_index2_replay` | `mixed12` | `demo_10` / 2 | 192 / 4 | 0.0000 |
| `endoluminal_navigation_arm` / `world2_replay` | `mixed4` | `demo_2` / 2 | 192 / 4 | 0.0000 |
| `endoluminal_navigation_arm` / `procedural_replay` | `procedural` | `demo_0` / 0 | 192 / 4 | 0.0243 |

Each replay reported `Finished replaying 1 episode.` and checked all 192 recorded steps against the unchanged 0.1 mm tolerance. The `demo_10` free replay and original-environment-2 mounted replay ran with the unrelated patient bundle unavailable. The actual HDF5 order and selected patient identity are retained in `combined-final-demo10-order.log`.

Both visible four-environment synthetic `[A,B,B,A]` continuation probes passed exact state/observation/trajectory restoration, configuration-mismatch rejection, selected reset/restore isolation, action limits, timeout behavior and scripted keyboard events. Mounted arm trajectory deviation is 0.0000 radians; its approach is not yet parked after the six-step warmup, so a settled approach is not claimed. Physical-device operation remains unqualified.

The final Arena suite passed 1,728 tests with 8 skips and 3 warnings in 127.54 seconds. Both maintained RL profile bridge checks also passed as listed below.

Both RL checks use the production `i4h_rl.sim_server`/`RemoteIsaacEnv` bridge on GPU 0 with the real s0011 patient, CUDA 256-pixel fluoroscopy, hardware sampling enabled and DSA disabled. Each performs 32 scripted control steps and a selected reset of environment 1. Both return finite rewards and states, action width 4, state width 15 and uint8 RGB `(environments,256,256,3)`; unselected peer states remain exactly unchanged. No policy model or checkpoint is loaded and no training occurs. The stored profile preset remains `physx`; each scene logs that it selects Newton instead, preserving the profile interface.

| Workflow | Environments | Server command / log and result directory |
| --- | ---: | --- |
| `endoluminal_navigation` | 8 | `runs/endoluminal_navigation/20261214_223842_retirement_rl_profile_bridge/` |
| `endoluminal_navigation_arm` | 4 | `runs/endoluminal_navigation_arm/20261214_223842_retirement_rl_profile_bridge/` |

Each directory retains `command.json`, `server.stdout.log` and `result.json`; the aggregate is `final-rl-profile-bridge-results.json`. Both simulator servers closed with exit 0. The final local queue exited 0, and all temporary patient-bundle renames were restored.

The following older development runs retain their own source-specific evidence; their strict continuations are not substituted for the final-pin runs above.
All paths below are relative to the worktree root. Runs were visible with the maintained Newton preset. The demo mode uses `CatheterSweepPolicy` for `EndoluminalNavigation` and `EndoluminalNavigationArm`; the static regression uses `AortaFluoroscopySweepPolicy` in `EndoluminalAortaFluoroscopy`. These local controllers have no policy server or checkpoint. Commands are preserved in each `command.json` and `run.json`; `./run.sh show` resolves the same local policy path. Demo completion is unscored (`success: null` in results and false in HDF5), even when a patient scene has a separate arrival termination. It does not establish navigation success.

| Workflow / run suffix | Requested/completed | Evidence |
| --- | --- | --- |
| Mounted, `20261214_retirement_procedural_schema2_sensor_config` | 1/1, 192 steps | Procedural scene without a patient; fresh schema-2 HDF5 |
| Free, `20261214_retirement_femoral_mixed_schema2_sensor_config` | 4/4, 192 steps each | Synthetic `[A,B,B,A]`, 5/8 topology nodes, unequal catheter lengths, contrast enabled |
| Mounted, `20261214_retirement_mounted_mixed_schema2_final` | 4/4, 192 steps each | Same nonrepeating assignment and unequal lengths, native mounted coupling |
| Static aorta, `20261214_retirement_static_recorded_final` | 1/1, 115 steps | Maintained static regression and recorded fluoroscopy |

Every recording has finite nonempty two-dimensional actions: navigation `(192,4)`, static `(115,3)`. Recorded RGB fluoroscopy is `(steps,256,256,3)`, attenuation `(steps,256,256,1)`. Initial navigation history retains the actual 1024-pixel renderer state; recording downsampling does not change simulation/image settings. Results live at `outputs/*/episode_results_rank0.jsonl`, recordings at `demos.hdf5`. Inspection is retained in `runs/endoluminal_navigation/20261214_legacy_retirement/final-hdf5-inspection.json`. First/middle/final fluoroscopy contact sheets were reviewed: catheter motion and C-arm projection changes are visible; synthetic backgrounds are deliberately simple and cannot establish clinical image realism.

Fresh-process selected replay ran all 192 recorded steps with the existing 0.1 mm tip tolerance:

| Replay suffix | Selected episode | Maximum tip deviation |
| --- | --- | --- |
| Free `20261214_retirement_selected_mixed_replay_sensor_config` | 0, smaller patient A with recorded larger padding | 0.0000 mm |
| Free `20261214_retirement_free_selected_world2_final` | 2, patient B, original environment 2 reconstructed as 0 | 0.0000 mm |
| Mounted `20261214_retirement_mounted_selected_world2_final` | 2, patient B, original environment 2 reconstructed as 0 | 0.0000 mm |
| Mounted `20261214_retirement_procedural_replay_sensor_config` | 0, no patient | 0.0243 mm |

The unrelated synthetic patient's entire bundle directory was unavailable during selected replay and restored in a `finally` block. This checks independent episode anatomy and padded reconstruction rather than accidentally loading batch peers. Native qualification also passed exact state/observation/trajectory restoration, selected reset/restore isolation, controller/action limits, timeout behavior and scripted keyboard events for shared real patients and feasible synthetic mixed batches. Mounted qualification reported zero arm trajectory error. Arrival behavior and physical response use their existing case-specific assertions. The short six-step native probes do not prove a settled mounted approach. Physical hardware and learned-checkpoint rollouts remain unqualified.

Replay logs include a handled C-arm SceneDataProvider mapping warning; the maintained direct-prim fallback supplies the provider and all replay processes finish. No required success criterion excludes collision; a G1-style filtered-force success rejection is therefore inapplicable. Contact, containment and reset behavior are covered by the focused numerical physical checks and full solver suite; no collision threshold was weakened.

## Resource and coverage limits

Only s0011 real patient bundles were found. Raw additional TotalSegmentator CTs exist, but no additional prepared bundles were found; synthetic fixtures establish structural coverage and cannot qualify mixed-real-patient performance.

Initial fresh/mounted/mixed rendering attempts failed with CUDA allocation errors while GPU 0 had only about 3.8 GB free. Those attempts are retained. The user freed GPU memory; matching-setting reruns now proceed. An attempted CPU-only invocation hid CUDA but entered a Vulkan renderer test and segfaulted; the normal full Arena invocation subsequently passed all 1,718 tests with 8 skips.

The artificial vertical fixture remains outside mounted qualification. A matching baseline launch exposes a NaN mount offset and produces no result; the
candidate has a valid quaternion and rejects a pose it cannot align within the existing joint/cart limits. A diagnostic bounded optimizer with eight
deterministic starts also failed the unchanged 8 micrometre / 8 microradian alignment gate, with its best remaining translation error above 0.2 m. This
establishes neither general unreachability nor a passing inherited case. The failed configurations and diagnostics remain under
`20261214_retirement_vertical_{baseline,candidate}` and `vertical-alignment-probe.json`; feasible femoral mixed fixtures pass without changing limits. Do not
claim arbitrary access-pose qualification from those passes.

GPU 0 is the local RTX PRO 6000. Existing unrelated GPU processes remain running; resource failures and co-resident use must be reported with performance results. Do not compare synchronizing phase timers directly with uninstrumented end-to-end timings.

## Follow-up qualification

- Prepare a second real patient bundle and run the 48 unavailable repeating-mixed-patient benchmark cases. Retain the same solver/image settings and report resource failures.
- Repeat tail-latency measurements on an exclusive host, particularly the variable single-environment free case. The present samples do not isolate co-resident scheduling effects.
- Recover complete CUDA graph physics attribution with a profiler configuration that closes reliably; resolve the other-host wall time before proposing an optimization. Current GPU physics projections remain unknown.
- Qualify compatible checkpoints and physical devices when those artifacts/devices become available. Scripted actions and keyboard events are insufficient substitutes.
- Investigate the artificial vertical mounted pose independently, preserving the existing alignment limits; the retained invalid baseline does not justify an inherited-pass claim.

## Workflow discovery

The clean checkout lists these maintained workflow-to-Arena mappings (`final-workflow-list.txt`).

| Workflow | Scene | Environment class |
| --- | --- | --- |
| `endoluminal_aorta_fluoroscopy` | `endoluminal_aorta_fluoroscopy` | `EndoluminalAortaFluoroscopy` |
| `endoluminal_navigation` | `endoluminal_navigation` | `EndoluminalNavigation` |
| `endoluminal_navigation_arm` | `endoluminal_navigation_arm` | `EndoluminalNavigationArm` |
| `assemble_trocar` | `g1_trocar` | `G1Trocar` |
| `locomanip_push_cart` | `g1_cart` | `G1Cart` |
| `locomanip_tray_pick_and_place` | `g1_tray` | `G1Tray` |
| `scissor_pick_and_place` | `soarm_scissors` | `SoarmScissors` |
| `spread_tablecloth_g1` | `g1_tablecloth` | `G1Tablecloth` |
| `spread_tablecloth_h2` | `h2_tablecloth` | `H2Tablecloth` |
| `liver_reach_retract` | `liver_reach_retract` | `LiverReachRetract` |
| `surgical_coupled_poke` | `coupled_poke` | `CoupledPoke` |
| `surgical_coupled_poke_chole` | `coupled_poke_chole` | `CoupledPokeChole` |
| `surgical_lift_block` | `psm_block` | `PsmBlock` |
| `surgical_lift_needle` | `psm_needle` | `PsmNeedle` |
| `surgical_lift_needle_organs` | `psm_needle_organs` | `PsmNeedleOrgans` |
| `surgical_reach_dual_psm` | `dual_psm_reach` | `DualPsmReach` |
| `surgical_reach_psm` | `psm_reach` | `PsmReach` |
| `surgical_reach_star` | `star_reach` | `StarReach` |
| `surgical_three_psm_chole` | `three_psm_chole` | `ThreePsmChole` |
| `ultrasound_liver_scan` | `panda_phantom` | `PandaPhantom` |
| `ultrasound_probe_reach` | `ultrasound_probe_reach` | `UltrasoundProbeReach` |

Workflow YAML selects the scene and mode policy. Arena owns scene construction, controls, sensors and recording; the numerical packages own solver state, `common` owns dataset compatibility, and `rl` owns vectorized policy adapters. The next checkpoint-specific skill is `i4h-workflow-validate` when a compatible checkpoint becomes available.

## Skill completion evidence

| Gate | Evidence or applicability |
| --- | --- |
| Workflow discovery and architecture | Live `./run.sh list` output is retained as `final-workflow-list.txt`. Target mappings: `endoluminal_navigation` → `EndoluminalNavigation`, `endoluminal_navigation_arm` → `EndoluminalNavigationArm`, `endoluminal_aorta_fluoroscopy` → `EndoluminalAortaFluoroscopy`. YAML modes select the Arena scene/policy; numerical packages own solver state, Arena owns navigation controls/sensors/recorders, `common` owns dataset compatibility, and `rl` owns vectorized policy adapters. |
| Skill routing | Scene-edit, profiling and rollout-validation guidance applied. No generic upstream Isaac Sim skill was needed for the custom numerical migration. The next checkpoint-specific stage is `i4h-workflow-validate`, when a compatible checkpoint exists. |
| Live authoring and persistence | The approved implementation plan explicitly authorizes persisted source changes. No bridge or live-stage edit session was started, and no stage edits were exported. Bake-only ownership, live/persisted `vlcheck`, and `verify-bake` are inapplicable to this source migration. |
| Source/static checks | Full numerical runtime/package suite, full Arena suite, CPU CI, package builds, lock/native checks, and pre-commit results are listed above. Main's phase-budget and dependency-exclusion changes are preserved. |
| Visible/camera checks | Free/mounted real and synthetic native checks, mounted procedural replay, mixed HDF5 demonstrations, and static-aorta demonstrations ran visibly. Reviewed RGB contact sheets retain first/middle/final catheter/C-arm projection frames. Synthetic backgrounds qualify structure only. |
| Dynamic/reset/negative checks | Eager/captured mixed anatomy and inactive padding, unequal lengths, physical response/containment, action limits, arrival/timeout terms, and selected reset/restore isolation use existing assertions. Navigation success has no collision-exclusion term, so a filtered-force success rejection is inapplicable. Physical-device operation remains unqualified. |
| Rollout identity and contracts | Local `CatheterSweepPolicy` demos (free/mounted) and `AortaFluoroscopySweepPolicy` (static) use the maintained Newton preset; no external server/model/checkpoint is involved. Commands/flags are retained per run and resolve through `./run.sh show`. Native navigation and static production step budgets stay at 600; completed demos contain 192 and 115 steps respectively. |
| Rollout results/HDF5/readiness | All reported demonstration episodes completed with exit 0. They are unscored (`success: null`, HDF5 false), so completion does not prove target arrival. Finite actions, episode count, RGB/attenuation fields, and selected replay trajectories were inspected. Results: `outputs/*/episode_results_rank0.jsonl`; recordings: `demos.hdf5`; detailed paths/tolerances are listed above. Only the reported cases are rollout-qualified. |
| Profiling | Sequential GPU0 RTX PRO 6000 scripted actions; headless, cameras enabled, matched RL image settings. Nsight Systems 2026.1.1. Uninstrumented matrix statistics are separate from 20-warmup free / 100-warmup mounted, 200-step captures and their per-phase tables. Startup/compilation and sampled peak memory are reported separately; any unexplained phase or failed capture remains explicit. No independent performance optimization is bundled, so optimization-specific owning-file improvement gates are inapplicable. |
| Checkpoint/server qualification | Compatible checkpoints are unavailable. Local demonstrations have no served-policy server; its command/log/model source are inapplicable. The separate RL simulator bridge check is a simulator contract check and loads no policy model. |
| Remaining limits | Mixed-real performance lacks another prepared real patient bundle. The artificial vertical mounted pose remains unqualified, with invalid baseline and bounded candidate rejection retained. Skill signing is assigned to a maintainer by explicit user instruction. No release tag or publication is changed. |
| Replay | The native replay table gives HDF5 source runs, demo names/indices, 192 frames, action width 4, summary deviation and exit status; final-pin repetitions passed as listed above. The maintained replay launcher omits the Kit camera flag; custom Slang fluoroscopy still computes observations, as its frame-count logs show. Recorded camera frames and visible geometry are reviewed separately; frame-by-frame replay-image equivalence is not claimed. |
| Shutdown | All local benchmark, profiler, numerical/Arena test, visible demo/replay and simulator-bridge processes completed. The final validation process tree is empty, no launcher PID record remains, and temporarily unavailable bundles were restored. No authoring bridge exists. Hosted CI is tracked separately. |
