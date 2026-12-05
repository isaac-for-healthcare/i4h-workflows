# Endoluminal rc1 release qualification

Measured on 4 December 2026. Physics PR18 and PR49 are merged at
`4b5722ed045ab3559822d7ad3c46bef1ff7b9511`. This release keeps sequential
coupling and existing backend defaults; proxy coupling remains opt-in.

## Qualified stack

| Component | Revision |
| --- | --- |
| Physics | `4b5722ed045ab3559822d7ad3c46bef1ff7b9511` |
| Newton | 1.9.0rc1, `8cb799e785406b25c800de2a55a0599695e5d3a0` |
| Warp | 1.19.0, stock distribution |
| MuJoCo Core / Warp | 4.1.0 / 4.1.0 |
| Isaac Lab | `39394453ceaac256349ad822e675a93485373667`, maintained host patches |
| IsaacLab-Arena | `67f5b19fd604859fecbe1aa91a6361b815e80f5c`, maintained host patches |

The separate Lab 3.1 / Arena 0.4 upgrade is excluded. Installed package metadata,
import origins, source hashes and frozen-lock installation were checked. Only
Newton, Warp and the two MuJoCo package versions changed in the Arena lock.
The final physics manifest verified 106 assets without fetching replacements.
All 112 original input-file hashes and the recording hash remained unchanged.

Physics runtime qualification used published source `9795317`; follow-up
`0ce1894` only corrected example installation documentation. The actual merged
physics tree matched the inspected merge preview. Workflows runtime checks used
`35ca6b5c`. Follow-up `32260d1d` updates the pin contract test and licence notice
and deletes the obsolete, unapplied physics builder patch; runtime sources are
unchanged. Follow-up `a86d8820` corrects holder rotation-error telemetry from
WXYZ to the pinned Lab's XYZW convention, using its axis-angle helper. This
reported value has no physics/control consumer. A direct action regression
checks identical poses, known rotation, quaternion sign equivalence, 2 mm / 5 mm
translation and unchanged commanded patient-route poses. The regression first
reproduced the bug. A subsequent complete Arena rerun and additional numerical
arm replay qualify the correction. The final legacy arm replay also checks the
corrected diagnostic at every physics step. The replay matrix used the actual
merged physics checkout.

## Root ownership and reset contract

Patient-routed control owns the root and guide in patient coordinates. The
authored roll seeds parallel-transport route frames; explicit axial commands
compose as `route_frame * axial_twist`. Holder displacement and rotation are
tracking errors, not extra root commands. Root moments are measured about the
actual routed root and transferred to the holder with the appropriate lever arm.

Body-owned free catheters may instead use native `drive_root_sync`; competing
root commands and patient routes are rejected. Numerical proxy coupling observes
the mount and respects the selected ownership contract. These two explicit modes
avoid making the routed root chase the arm each substep.

The 2π rad/s limiter applies to the complete requested routed orientation over
the controller's actual update duration. Orientation can temporarily lag a sharp
corner. Stored insertion is limited to the configured interval intersected with
the route, so endpoint commands do not accumulate windup. Settled restores and
selected resets include limiter history; numerical continuation also restores
coupled feedback and current joint-command buffers.

## Package and runtime checks

| Check | Result |
| --- | --- |
| Full numerical runtime/package suite | 1,335 passed, 22 skipped |
| Focused route/proxy/hosted reset | 52 passed |
| Additional CPU numerical proxy checks | 7 passed |
| Nonzero rigid contacts plus catheter wrench output | 1 passed |
| Native legacy attachment/snapshot/root ownership, CPU | 40 passed |
| Complete legacy CPU suite | 322 passed, 18 skipped, 88 GPU cases deselected |
| Legacy GPU suite | 87 passed, 1 existing optional-wrapper failure |
| Affected Arena tests | 428 passed, 1 skipped |
| Complete Arena suite after telemetry fix, normal GPU visibility | 1,392 passed, 4 skipped |
| CUDA and Vulkan fluoroscopy inside Kit, separate processes | Both passed |
| Pin contracts, setup and workflow command tests | 231 passed |
| Composition/domain fresh wheel installation and import boundaries | Passed |

Route checks include an independent geometric oracle for authored roll, a planar
90° turn, non-planar bends, commanded twist and passage near −Z. CPU eager, CUDA
eager and CUDA graph cases cover both corner directions, combined feed/twist,
endpoint reversal and selected limiter-history resets. Matched 2 mm / 5 mm
mount translations plus rotation leave routed positions and orientations
unchanged, with the expected tracking errors; first-segment stretch therefore
matches the stationary-holder case exactly.

All six two-environment reset configurations passed: numerical unarmed,
numerical arm sequential, numerical arm proxy fixed, numerical arm proxy Aitken,
legacy unarmed and legacy arm. Each restored one selected environment twice
without changing its neighbour. All four numerical configurations also passed
selected continuation restoration of physical, orientation and feedback history.

## Original recording replay

Every case executed the same original 567 four-column controls and exactly
2,268 physics steps, at physics dt 1/120 s and four steps/control. The recording
SHA-256 is `5357067f00c22004b41ed64dc50e91afa5b86494ae813834eab4f30917064300`.
The numerical case observer checked original geometry, materials and non-control
solver settings. Legacy uses its existing XPBD backend rather than claiming
numerical equivalence. The unarmed numerical product default remains 32 solver
iterations (covered by reset qualification); its matched replay explicitly uses
the original recording's 8 iterations through the diagnostic configuration.
All 17 original authored asset fields and all original simulation fields matched
exactly in every numerical replay case. No controls or arrival thresholds were
adjusted.

Stretch is segment length divided by authored rest length. Live penetration is
recomputed on committed catheter and vessel geometry using the tapered-tube
union and open inlet, distinct from solver depth before contact correction.

| Configuration | Closest arrival (mm) | Peak stretch (%) | Peak live penetration (mm) | Arrival, 8 mm / 15 controls |
| --- | ---: | ---: | ---: | --- |
| numerical-arm-sequential-unsettled | 8.805815 | 105.4022 | 0.279164 | Failed |
| numerical-arm-sequential-settled | 8.803585 | 105.4037 | 0.279302 | Failed |
| numerical-arm-proxy-unsettled | 8.805902 | 105.4025 | 0.279196 | Failed |
| numerical-arm-proxy-settled | 8.805249 | 105.4038 | 0.279340 | Failed |
| numerical-unarmed-sequential-settled | 8.804124 | 105.4031 | 0.279390 | Failed |
| legacy-unarmed-sequential-settled | 9.465555 | 100.0015 | 0.000000 | Failed |
| legacy-arm-sequential-settled | 9.463893 | 100.0014 | 0.000000 | Failed |

The additional post-review numerical arm/sequential settled replay completed
567 controls / 2,268 physics steps, with 2,268 independent live holder-error
assertions and closest arrival 8.805258 mm.
The commands, root positions and root quaternions remain bitwise-identical to
the pre-correction numerical arm replay, with an identical recorded configuration.

These are engineering reset and immutable-action replay checks, not successful
navigation policy evaluations or acceptance of the recording as expert data.
Raw per-control frames, stretch inputs, live vessel state, contact depths,
root moments, arrival distances and per-physics-step root orientations are
retained for each case. Numerical root moments retain their raw internal
mass/displacement/lever units; legacy proximal wrench moments are in N m.
Their magnitudes must not be compared as if they shared units.

At closest approach in the settled numerical arm/sequential case, orientation lag is 0.00000738 rad, lateral route error is 6.3171 mm, and projected remaining route arc is 6.1317 mm. Settling and proxy coupling do not remove the recorded trajectory's remaining geometric miss. Historical limiter-off diagnostics improved closest arrival by only about 0.005 mm; they are preserved separately and were not used to retune this release.

All seven traces satisfy the per-physics-step angular limit to float precision.
The peak measured increment is 0.052360016 rad
against the 2π/120 = 0.052359878 rad bound. Closest-approach orientation lag
in every case is below 0.00000738 rad.
For the legacy diagnostic, independent matrix transport is seeded from the
observed first frame, still on the first straight segment with zero twist.
Unarmed numerical control receives external poses from the host rail; its native
insertion-target buffer is unused. The lag diagnostic therefore recovers route
arc from the committed root position in that case.

## Matched arm observations

All four numerical arm runs produced bitwise-identical root quaternions and
identical root positions, independent of reset mode and sequential/proxy
coupling. Settling changed early catheter particle positions by up to 2.94 mm
relative to the unsettled run, while closest arrival remained about 8.80 mm.
Per-case frame angles, stretch, contact depths and raw root-moment peaks are
retained in `final-replay-measurements.json`; root-moment peaks in the four arm
cases are about 2.293e-7 in the numerical internal product units.

## Review coverage and remaining limits

| Review concern | Implementation and evidence | Status |
| --- | --- | --- |
| First-run jumps | Settle once, restore selected steady state plus history; six host reset cases | Implemented and verified |
| Unwanted roll through bends | Authored-seed parallel transport, local axial twist; independent oracle | Implemented and verified |
| Abrupt corner rotations | Complete-orientation speed limit; both directions and combined commands | Implemented and verified |
| Endpoint behaviour | Stored target clamping, immediate reversal, invalid intersections rejected | Implemented and verified |
| Mount inconsistency / root ownership | Patient-fixed routed mode versus explicit body-owned mode; disturbed-mount and native attachment tests | Implemented and verified |
| Per-environment routes and resets | Preserve routes, peer state, angular history and numerical coupled continuation | Implemented and verified |
| Original recording arrival | Unchanged controls, geometry/settings and 8 mm / 15-control criterion | Retain measured arrival failures above |
| Proxy difficult-load benefit | Existing 24-case stress diagnostic failed all candidates within two steps | Unproven; keep opt-in |
| Coupling cost and cold compile | Historical warmed proxy cost about 2×; substantial cold XPBD compilation remains | No performance fix claimed |

The four final Arena skips are one parameter outside the tip mapping's exact
range and three optional patient-twin library tests whose separate tools
environment is not installed. Actual patient-twin workflow runs are included
in the reset/replay matrix above.

The legacy GPU failure is the unchanged optional `NewtonXPBDRodSolver` wrapper's
call to removed `Model.contacts()`, also seen on the earlier b70 stack. Actual
legacy workflows use `XPBDRodSolver` and passed the host reset/replay execution
checks. The optional wrapper remains outside its declared supported Newton
range; it was not skipped or relabelled as passing.

Stock-Warp HashGrid captured-neighbour failures remain a separate known
limitation. The difficult-load/small-inertia proxy stress case remains
unqualified. Large-batch Aitken memory, hardware controls and learned policy
checkpoints are not qualified here. Other GPU jobs were present; no uncontended
performance result is claimed.

An initial local full-Arena invocation incorrectly hid CUDA while running Vulkan
GPU tests and crashed at device creation. Fresh-process probes reproduced that
environment-specific crash and passed with normal CUDA visibility. The complete
normal-visibility suite passed; the failed attempt remains in the evidence.
Two replay-observer setup failures occurred before controls (duplicate policy
registration and missing optional system IDs); both logs were preserved and
only the observer was corrected. A third pre-control settings guard caught the
unarmed default of 32 versus the recording's 8 iterations; the matched diagnostic
configuration was corrected to the recording, preserving product defaults.

Raw logs, JUnit files, commands, observers, source/input provenance and compact
measurements are retained under local `runs/coupling-rc1-release/`. Historical
results remain in the physics
[coupling report](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/4b5722ed045ab3559822d7ad3c46bef1ff7b9511/numerical_sim/endoluminal/coupling-integration-qualification.md)
and linked routed-root report; this release report supplements them.

## Review follow-up (2026-12-05)

These changes retain the dependency target and all historical results above.
They correct host readback and reset selection without changing the route,
materials, solver settings or arrival threshold.

| Review concern | Follow-up |
|---|---|
| Applied versus requested rotation | The host rail reports the applied swing-twist axial component; saturation, stopping, reversal and bidirectional corner tests use independent matrix calculations. The upstream review fix drops withheld axial twist; route-corner swing can still catch up after input stops. |
| Legacy save-list completeness | The reset test now covers track guidance on/off, mesh collisions on/off, curved guidance and three tip edges with steering. Active contact must displace the rod. Ten subsequent steps are compared against physics `RodStateSnapshot`, including all saved per-world history. No missing persistent array was exposed by these cases. |
| Finished worlds restored without action reset | Settled restoration uses only the episode IDs newly started by Arena. Tests cover no restart, partial restart and a first reset starting fewer episodes than the physical batch. |
| Stale runtime verifier | Warp 1.19.0, MuJoCo 4.1.0 and Newton rc1 now match the declared pins. A contract test compares verifier requirements against `arena/pyproject.toml`; current setup docs are updated while historical qualifications retain their original versions. |
| Solver settings hidden in environment variables | Validated `CatheterRodSpec` fields own defaults; environment variables remain diagnostic overrides. Settings are solver-wide, not independently selectable within one physical batch. |
| Silent missing fields in restoration | Joint-target aliases must resolve; required rigid-state fields fail loudly. Existing direct accesses to rod and coupler buffers already raise on a rename. |
| Conflicting wrench override | A patient-fixed route rejects an explicit mount-referenced wrench instead of silently replacing it. The field exists at the pinned physics commit, and the installed-config test now checks it explicitly. Incompatible-root guards remain reachable through `soft_contact_overrides`. |
| Feedback dictionary collisions | Continuation feedback arrays have a separate prefix. A test supplies a feedback key named `action` and verifies host actions are preserved. |
| Quaternion convention | The pinned Lab `3939445` quaternion helpers use XYZW, matching the current code. Existing independent pose-error regressions remain applicable; no arithmetic reorder was added. |
| Startup cost and logging | Settling uses the module logger. User docs distinguish simulated settling bounds from wall time and explain whole-batch startup versus selected restoration. Larger batches still require workload-specific qualification. |
| Dependency bump separation | The agreed rc1 integration target is retained; no dependency pin was changed by this follow-up. Earlier stack and matched recording results remain separately identifiable above. |

The upstream review commit `2a058e4` also removes repeated seed work using a
host-side latch and hoists/types route configuration; these changes are retained. This follow-up
does not establish navigation success or a difficult-load proxy benefit.

Follow-up validation completed locally on the retained rc1/Warp 1.19 stack:

- Arena suite: **1,412 passed, 4 skipped** (the existing tip-mapping range case
  and three optional patient-twin library tests).
- Repository suite: **769 passed, 3 skipped**. Its initial 21 launcher failures
  came from Snap's `uv` confinement; the complete suite passed using the installed
  `uv` executable directly. No product workaround was added.
- Eight live GPU configurations passed: the six two-world numerical/legacy,
  arm/unarmed, sequential/proxy/Aitken combinations, plus numerical and legacy
  arm runs with eight worlds. Sixteen selected resets and five numerical
  continuation restores passed. Eight-world cases checked all seven peers.
- The public visible runner completed three four-step demo episodes across two
  worlds, exercising an episode limit that starts fewer episodes than requested.
  The recording contains exactly three finite `(4, 4)` action arrays and nonblank
  fluoroscopy frames. All success flags are false; this is an unscored smoke,
  not a navigation success result. The viewport and fluoroscopy display rendered.
- The updated runtime verifier and pre-commit hooks pass. No dependency pins,
  material settings or success criteria changed. The original 567-control
  arrival experiment was not repeated for this follow-up; its documented miss
  remains unresolved.

Logs, JUnit XML, source patch, per-case provenance, the recording and visible
screenshot are retained under
`runs/endoluminal-review-followup/20261205_implementation/` in the local Workflows
checkout's shared run directory.

### Publication integration with concurrent review fixes

Before publication, PR #341 advanced to `42d1fd27`, including the independent
review fixes in `2a058e4` and a merge from main. This follow-up is applied on top
of that head. Its validated spec fields, loud alias resolution, episode-start
selection, host-side seed latch, route typing and twist anti-windup are retained.
The applied rotation readback is additionally measured in the previous material
frame: changing a twist target relative to a changing route tangent is not the
same as the root's applied axial turn. Independent matrix oracles check that
readback in both corner directions. The original gravity-driven legacy restore
regression is retained alongside the mesh-contact/full-snapshot comparisons.

On this combined source, the complete Arena suite passes **1,418 tests with
4 skips**, and the repository suite passes **778 tests**. The runtime verifier
and changed-file pre-commit hooks also pass. The earlier 1,412/769 counts and
recorded visible smoke above describe the pre-integration follow-up; they are
retained as historical evidence. No dependency pins or arrival criteria change.

All eight live GPU reset configurations were rerun on this combined source and
passed: the six two-world backend/arm/coupling combinations and both eight-world
arm cases. All sixteen selected resets and five numerical continuation restores
passed; eight-world checks preserved all seven neighbours. These are reset and
continuation checks, not navigation-arrival qualification. The original recording
was not replayed again; the documented arrival miss remains unresolved.

Publication evidence is retained locally under
`runs/endoluminal-review-followup/20261205_publication/`, including source hashes,
JUnit results, per-case commands and GPU reset/continuation results.
