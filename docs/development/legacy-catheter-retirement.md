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
| Workflows CPU suite | 1,939 passed, 3 skipped; three additional RL CI-plugin cases passed with the component import path |
| Final Arena suite | 1,717 passed, 8 skipped; includes the corrected fixtures and vertical-access regression |
| Physical references | All five passed with original tolerances and the original four-iteration elastic-reference configuration |
| Selected episode/configuration/continuation | 23 passed, including live material values and standalone padded reconstruction |
| Vessel contrast | 18 passed, including non-cubic RAS/metre geometry, nonzero bolus, exact transport-history continuation and peer reset isolation |
| Clean locked Arena installation | 384 packages installed, repeated against final deletion tree; legacy source/distribution/import absent |
| Mounted procedural visible demo and HDF5 | Completed 192 steps; unscored (`success: null`), finite `(192,4)` actions and `(192,256,256,3)` fluoroscopy |
| Real-patient continuation | Visible free catheter and mounted two-environment cases pass exact state/observation/trajectory restoration, selected reset/restore, action limits and timeout; fresh-process free continuation also passes exactly |
| Benchmarks / Nsight attribution | Pending; no performance-parity claim |
| Compatible checkpoints / physical input hardware | Unavailable / unqualified |
| Local skill validation | NV-BASE passed, 0 errors and 17 warnings; all 15 eval schemas passed |
| Skill signature | 14/15 match; `i4h-workflow-validate` needs a new NVSkills service signature after the numerical-default update |

Raw logs, failed attempts, inspection JSON and baseline records are retained under `runs/endoluminal_navigation/20261214_legacy_retirement/`; mode-specific outputs use separate run directories. The mounted procedural recording and three reviewed fluoroscopy frames are under `runs/endoluminal_navigation_arm/20261214_retirement_procedural_visible_retry/`.

## Failure history and configuration fidelity

The first physics full run found two regressions from float32 reciprocal rounding in variant masses. Restoring the original float64 reciprocal-before-float32 cast fixed them; the current full solver suite passed.

The initial beam-test port accidentally used the numerical no-vessel default of one iteration. Both clean numerical baseline and candidate failed the unchanged axial-force tolerance. The original legacy elastic reference uses four Newton iterations. Matching those four iterations made all five reference cases pass without changing tolerances or production scene budgets. The one-iteration and baseline logs remain available.

The first mounted recording failed because source egg-info shadowed editable distribution metadata. Recording now resolves the checked source actually running when `direct_url.json` is absent. A fresh same-mode run completed and its HDF5 was inspected.

Transport replaces its concentration allocation during substeps. The numerical binding now rebinds restored history before advancing and copies each result back to its persistent per-environment state. A nonzero-bolus regression verifies exact restored evolution and peer isolation.

The mixed mounted fixture also found a vertical access tangent canceling the 45-degree introducer reference vector. A transverse reference is used only for that degenerate direction, keeping ordinary placement unchanged. Its mount quaternion and reconstructed root pass the original physical tolerances.

The initial real-patient contrast check found that vessel rendering read raw RAS coordinates and raw mask order as canonical LPS/KJI. The migration now uses `PatientTwin.centerline()` and `vessel_mask_kji()`. Geometry/image-quality defaults are preserved.

Clean installation encountered the host's relocated UV cache across filesystems and exhausted most free root space on an initial retry. Task-owned cache/environment directories were moved to the data disk, preserving their paths. Installation then passed. Isaac Sim's namespace package bootstrap requires regular package-root files; the affected kernel distribution was installed with copy mode. Common and Arena use separate environments.

The retained tests of removed legacy manager/config APIs and dedicated legacy cleanup kernels are retired with their implementations. Shared geometry, material, policy/device/recorder assertions remain; contact and elastic physical references run against numerical. Numerical runtime/package tests cover the replacement containment, topology, inertia and reset behavior. Physical assertions and tolerances are not relaxed.

## Resource and coverage limits

Only s0011 real patient bundles were found. Raw additional TotalSegmentator CTs exist, but no additional prepared bundles were found; synthetic fixtures establish structural coverage and cannot qualify mixed-real-patient performance.

Initial fresh/mounted/mixed rendering attempts failed with CUDA allocation errors while GPU 0 had only about 3.8 GB free. Those attempts are retained. The user freed GPU memory; matching-setting reruns now proceed. An attempted CPU-only invocation hid CUDA but entered a Vulkan renderer test and segfaulted; the normal full Arena invocation subsequently passed all 1,717 tests with 8 skips.

GPU 0 is the local RTX PRO 6000. Existing unrelated GPU processes remain running; resource failures and co-resident use must be reported with performance results. Do not compare synchronizing phase timers directly with uninstrumented end-to-end timings.

## Skill completion evidence

Source implementation and persistence are explicitly authorized by the approved plan. No live bridge or stage-edit session was started; no edits were applied through the live-authoring bridge. Bake, persisted `vlcheck` and `verify-bake` are inapplicable to this source migration. No generic upstream Isaac Sim skill was needed. Scene-edit, profiling and rollout-validation guidance is used for static, runtime, camera and performance checks. Dynamic results, camera evidence, Nsight capture details and clean stop status are recorded as those checks finish. Scripted keyboard checks do not qualify physical devices. Checkpoint evaluation remains unqualified when artifacts are unavailable.
