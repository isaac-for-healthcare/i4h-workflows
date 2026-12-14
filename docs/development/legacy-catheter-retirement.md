# Legacy catheter retirement qualification

Status: implementation in progress; this report is updated as qualification completes.
Do not merge the deletion stage until the Workflows migration passes its correctness gates.
Performance differences are reported and do not gate retirement. No release tag is rewritten.

## Change sequence

1. Physics [PR #90](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/90), `5a7c3bcf54da7e7c1d6aa9ed51576451e5530597`: numerical anatomy variants, unequal lengths/masses, variant-aware inertia/material/control, per-world mounts and explicit padded reconstruction. Legacy remains available.
2. This Workflows migration: numerical-only navigation and RL profiles, solver-independent specifications/markers, patient-aware mounted placement, native vessel motion/contrast and schema-2 continuation. Legacy recordings require their original compatible release; offline dataset tools remain available.
3. Physics [PR #91](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/91) deletes the package. Its merge is gated on Workflows qualification and merge. Workflows pins final immutable revision `6a415bedb8c30029e07c6d2a56fdb021edd356b7`; a fresh locked installation imports numerical packages from that tree with the legacy source and distribution absent. Preserve that commit when merging, or refresh the pin to the final merged revision before release.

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
| Physics full runtime/package suite | 1,549 passed, 22 skipped; eager/captured mixed anatomy and unequal-length cases included |
| Six numerical package builds and artifact/private-access checks | Passed; physics changed-file pre-commit passed |
| Workflows CPU CI | Run 49353808125 at the main-integrated source passed: core/common 1,839 passed, 14 skipped; mimic 22, Cosmos 8, annotation 93, dataset 84, RL 283 passed and 1 skipped; 63.0% aggregate coverage |
| Final Arena suite | 1,718 passed, 8 skipped; includes the corrected fixtures and vertical-access regression |
| Physical references | All five passed with original tolerances and the original four-iteration elastic-reference configuration |
| Selected episode/configuration/continuation | 23 passed, including live material values and standalone padded reconstruction |
| Vessel contrast | 18 passed, including non-cubic RAS/metre geometry, nonzero bolus, exact transport-history continuation and peer reset isolation |
| Clean locked Arena installation | 384 packages installed, repeated against final deletion tree; legacy source/distribution/import absent |
| Mounted procedural visible demo and HDF5 | Completed 192 steps; unscored (`success: null`), finite `(192,4)` actions and `(192,256,256,3)` fluoroscopy |
| Real-patient continuation | Visible free catheter and mounted two-environment cases pass exact state/observation/trajectory restoration, selected reset/restore, action limits and timeout; fresh-process free continuation also passes exactly |
| Benchmarks / Nsight attribution | Shared-real-patient matrix running; mixed-real cases unavailable; no performance-parity claim |
| Compatible checkpoints / physical input hardware | Unavailable / unqualified |
| Local skill validation | NV-BASE passed, 0 errors and 17 warnings; all 15 eval schemas passed |
| Skill signature | 13/15 match; `i4h-workflow-validate` and `i4h-workflow-dataset-replay` need new NVSkills service signatures after their numerical-default updates; the user assigned signing to a maintainer |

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

The measurements remain frozen at `0f9516eb`; this prelaunch-selection correction does not change the measured stepping code. The native recordings below establish their stated cases on that frozen source. Final-source recording/replay, including a twelve-episode selection, is repeated after the captures because strict common-source identity deliberately invalidates earlier development continuations.

## Native recordings and replay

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

The artificial vertical fixture remains outside mounted qualification. A matching baseline launch exposes a NaN mount offset and produces no result; the candidate has a valid quaternion and rejects a pose it cannot align within the existing joint/cart limits. A diagnostic bounded optimizer with eight deterministic starts also failed the unchanged 8 micrometre / 8 microradian alignment gate, with its best remaining translation error above 0.2 m. This establishes neither general unreachability nor a passing inherited case. The failed configurations and diagnostics remain under `20261214_retirement_vertical_{baseline,candidate}` and `vertical-alignment-probe.json`; feasible femoral mixed fixtures pass without changing limits. Do not claim arbitrary access-pose qualification from those passes.

GPU 0 is the local RTX PRO 6000. Existing unrelated GPU processes remain running; resource failures and co-resident use must be reported with performance results. Do not compare synchronizing phase timers directly with uninstrumented end-to-end timings.

## Skill completion evidence

Source implementation and persistence are explicitly authorized by the approved plan. No live bridge or stage-edit session was started; no edits were applied through the live-authoring bridge. Bake, persisted `vlcheck` and `verify-bake` are inapplicable to this source migration. No generic upstream Isaac Sim skill was needed. Scene-edit, profiling and rollout-validation guidance is used for static, runtime, camera and performance checks.
Native dynamic results, camera evidence and replay are recorded above. Visible processes completed and no bridge remains. Formal live/persisted `vlcheck` and `verify-bake` are inapplicable because this is an explicitly authorized source migration, with no exported live-stage edits. Benchmark/profiling processes are separately tracked while the matrix runs. Scripted keyboard checks do not qualify physical devices. Checkpoint evaluation remains unqualified when artifacts are unavailable.
