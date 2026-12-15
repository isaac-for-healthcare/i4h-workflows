# Legacy catheter retirement refresh

The refreshed implementation incorporates Workflows main `8622eeb9` (including merged repin #425) and Physics main `2512f45`. It preserves the three existing draft PRs and their reviewed fixes through normal fast-forward updates.

## Candidates and sequence

| PR | Candidate | Responsibility |
| --- | --- | --- |
| Physics #90 | `6c4194596a5a5602bc4a2d9b9e5470953c1cdf79` | Independent rod material/mass variants, padded replay layout and per-environment mounts; legacy retained |
| Physics #91 | `dd10501bc75ae7d74db22d58f86e7a482f492ecb` | Complete legacy directory and repository cleanup; numerical package sources identical to #90 |
| Workflows #411 | See final PR head | Numerical-only navigation, RL, schema-2 recording/replay and checked import provenance; pins #91 |

Required merge order is Physics #90, Workflows #411, then Physics #91. If merges change the qualified Physics revision, refresh the Workflows pin and rerun affected integration checks. Actual merges, tags and maintainer skill signing were not performed.

## Implementation

Physics retains the merged anatomy and per-environment material validation. Default rod lengths retain #97's validated variant-0 float32 straight material, shared by translated copies. Explicit length and mass variants remain independent and propagate through inertia, material and control calculations. The capability declaration is included in wheels and source distributions. Legacy code is present in #90 and absent in #91.

Workflows retains the batched fluoroscopy renderer, patient sharding, RL guidance/render optimizations, host synchronization reduction and replay pre-launch validation. Continuation supports both the global batched renderer and patient-local vessel-contrast renderers. Each episode carries its own configuration, anatomy, material values, padded layout and solver/controller/render/RNG histories. Native `--select_episodes` and its abbreviations now select the same configuration as the native replay tool.

Recording provenance resolves the code Python imports, checks every relevant installation record and rejects mixed checkouts, stale editable metadata and dirty or untracked numerical source. Both launcher and native recorder use the shared check. An intentional conflicting source override was rejected before simulator startup, with no recording created and no exposed subprocess traceback.

## Repeated validation

| Check | Current result |
| --- | --- |
| Physics runtime/package suite | 1,595 passed, 22 skipped; 1,418.49 seconds |
| Retained current-main translated-rod regression | Passed separately; final candidate adds this test without changing package source from the full-suite run |
| Deletion-candidate focused numerical checks | 118 passed, one skipped, on the fresh Arena installation; eager/captured variants, regions, inertia, control and mounts |
| CPU insertion qualification | Four one/two-environment, ordinary/rotated guide configurations pass |
| GPU insertion qualification | Eight eager/captured configurations pass with original limits |
| Packaging | Six wheels and six source distributions build and pass artifact inspection for each Physics stage; clean numerical wheel imports pass without legacy |
| Core/common/RL CPU suite | Final source-provenance candidate: 2,067 passed, three skipped; focused provenance/launcher checks: 384 passed |
| Full Arena suite on fresh deletion installation | Initial runtime: 1,699 passed/eight skipped; provenance phase: 1,694 passed/eight skipped/five host inotify errors; review fixes: 1,700 passed/eight skipped/one host inotify error, with that case passing in a fresh-process retry |
| Retained renderer/panel fixture checks | 127 passed after adapting fixtures to merged guidance and stop-state APIs; frozen pixel comparisons and tolerances are unchanged |
| Offline tools | Mimic 22, Cosmos 8, annotation 93 and dataset conversion 84 passed |
| Full pre-commit | Physics support, deletion and Workflows passed; report files are also checked by the commit hooks |
| Skills | NV-BASE overall pass, zero errors, 17 warnings; all 15 eval schemas passed; skillspector ran |
| Pinned fluoroscopy dependencies | Fresh Kit CUDA and Vulkan workers pass all assertions, with and without DSA |
| Cryptographic skill signatures | 13 pass; replay and validation signatures differ from their changed content and require maintainer signing |

The full Physics suite ran on `2803ff9`; final support `6c41945` only adds the retained main regression. All six numerical package source trees are byte-identical between those commits and the deletion candidate. This report does not substitute historical pass counts for refreshed runs.

The final source-provenance change is `5ea16a8aa69913ef87f86500c2110a509683b46c`. Its full Arena run and isolated vessel retry could not create five Slang devices (`Failed to initialize inotify file descriptor`); the host limit is 128 instances and the user process inventory contained 141 references. A direct `inotify_init1` probe also returns errno 24 with only four open process descriptors, distinguishing the per-user inotify limit from process descriptor exhaustion. Those five cases passed in the preceding full run on the identical rendering implementation. The failure is retained, no assertion was weakened, and unrelated desktop/simulator processes were left running.

## Clean installation and dependencies

A new cache and new Arena environment were installed from the locked graph, using the physical deletion checkout as the Physics source. All six numerical module paths resolve there. The legacy directory, import and distribution are absent. Newton is 1.9.0, Warp is 1.19.0, Isaac Sim is 6.2.0.0, and Arena Torch is 2.11.0+cu130.

`uv pip check` reports 46 dependency-metadata conflicts. A separately fresh current-main installation reports exactly the same conflict set; retirement introduces none. The complete comparison and import records remain in the evidence directory. Numerical standalone qualification uses its own locked environment and Torch 2.14.0.

## Failure history

The first numerical merge attempt ignored explicit rest-length overrides after combining #97 with the older variant implementation. The retained material and new independent-variant tests exposed it; explicit overrides and the shared validated default were combined correctly before the passing full run.

The first broad CPU attempt hit the host's relocated/corrupt UV cache. Corrected isolated cache/tool paths cleared the failed cases, and a complete fresh-environment CPU run passed. Offline tool checks use their existing pinned environments with the refreshed source explicitly selected; failed attempted environment creation is preserved.

The first full Arena run failed 38 retained fixture cases: renderer objects bypassed initialization and lacked main's `_guidance` setting, and one panel environment lacked the merged simulator stop-state API. Fixtures now supply the real default and running simulator interface. Production guards, rendering behavior, assertions and tolerances were preserved. The complete Arena rerun passes.

Final-head hosted CPU run `49655832666` exposed one dataset sidecar fixture that mocked the Physics revision lookup but omitted the new Workflows source lookup. Its CPU-only runner correctly lacks Arena. The fixture now supplies both provenance lookups, preserving the original dataset assertions; production source and the qualified runtime fingerprint are unchanged. The failing log is retained, and final-head CPU CI is dispatched again.

The first fresh Kit startup took about 95 seconds before reaching the simulator loop. Its cold startup is retained separately from matched steady-state timing.

The review-fix CPU rerun passed 2,064 cases with three skips; three subprocess-plugin tests lacked an exported RL package path in the manual Arena-environment invocation. All three pass with the owning RL source path exported, with no source changes. The review-fix Arena run passed 1,700 cases with eight skips and one inotify initialization failure; that case passes immediately in a fresh-process retry. These attempts and corrections remain in `core-review-final.log`, `core-review-plugin-retry.log`, `arena-review-final.log` and `arena-review-final-retry.log`.

## Automated review follow-up

After the author marked the PR ready, the review identified two valid edge cases. A mounted episode retained authored coupling defaults instead of the configured solver's effective `coupling_solver`, `coupling_iterations` and `coupling_relaxation`; replay without the original launch overrides then rejected identity after startup. The episode configuration now captures the configured values, and a regression reconstructs them after all coupling environment overrides are removed.

The optional `I4H_CATHETER_PROBE` logger also expected a live sample count that the numerical report omitted, and treated a procedural empty report as populated. The numerical report now supplies `num_live_samples`; an empty report skips containment output. Three concrete regressions failed before the changes (lost coupling settings and both probe failures); all 21 tests in the affected recording/continuation suites pass afterward. Defaults, mechanics, control dimensions and success criteria are unchanged. The review-fix runtime source is `1264c18e`; fresh visible capture/replay evidence follows below.

## Final pre-launch source compatibility

Native numerical HDF5 now requires `workflows_source_sha256`, derived from clean tracked runtime sources and the imported Arena/common checkout. Documentation-only commits preserve compatibility. Both native recording and the launcher validate the same source; append rejects recordings missing the native field, and sidecars cannot backfill it. An actual CLI probe of a same-Physics but changed-Workflows recording exits 2 before creating a run directory or starting the simulator, as does a replay of an older numerical recording lacking this provenance. Offline inspection/conversion remains available. The final focused suite passes 384 cases, including real Git source changes, mixed origins and sidecar override attempts.

The prior full mechanical/native/RL/timing matrix below remains explicitly tied to `bbd62e09`; the final change affects provenance and launch validation, with no change to simulation stepping or rendering. Final native capture/replay evidence is recorded separately below.

## Native recording, replay and RL

Visible final-runtime checks use clean Workflows `bbd62e09` and Physics deletion `dd10501b`. Six recordings contain 21 episodes: procedural free, shared real patient, 12-environment mixed free patients, four-environment mixed mounted patients, static aorta and procedural mounted navigation. Every recorded action, tip and attenuation value checked is finite; native action and RGB shapes/dtypes match their contracts. Demonstrations are unscored and do not establish target-arrival success.

The mixed free recording exercises the new batched renderer without vessel contrast. The mixed mounted recording and shared real recording exercise per-patient vessel-contrast rendering. Both free and mounted four-environment `[A,B,B,A]` probes pass with contrast disabled and enabled: exact state/observation/trajectory restoration, configuration-mismatch rejection, selected reset/restore isolation, rate and bend limits, timeout behavior and scripted keyboard events. A separate shared-real probe restores a selected episode in a fresh one-environment process with exact state, observation and subsequent trajectory restoration.

| Replay | Selected episode / native index | Frames | Maximum tip deviation |
| --- | --- | --- | --- |
| endoluminal_navigation / shared_real2_replay | `demo_1` / 1 | 192 | 0.0239 mm |
| endoluminal_navigation / demo10_index2_replay | `demo_10` / 2 | 192 | 0.0000 mm |
| endoluminal_navigation_arm / world2_replay | `demo_2` / 2 | 192 | 0.0000 mm |
| endoluminal_navigation_arm / procedural_replay | `demo_0` / 0 | 192 | 0.0243 mm |

All replays retain the 0.1 mm tip tolerance. Mixed selections run with the unrelated copied synthetic bundle unavailable; the originals are not modified, and each temporary rename is restored. The free 12-episode recording confirms that native iteration index 2 selects `demo_10`.

The eight-row first/middle/final fluoroscopy contact sheet (24 frames) was reviewed, along with visible procedural and mounted continuation viewport captures. Real-patient contrast and C-arm projection changes are visible. Synthetic rows qualify structural behavior only and do not establish clinical image quality. Artifacts: `combined-final-fluoroscopy-contact-sheet.png` and per-probe `result.viewport.png`.

| RL bridge | Environments | Steps | Contract and result |
| --- | --- | --- | --- |
| endoluminal_navigation | 8 | 32 | Four actions, 15 state values, uint8 256x256 RGB; finite observations/rewards; selected reset preserves peers; exit 0 |
| endoluminal_navigation_arm | 4 | 32 | Four actions, 15 state values, uint8 256x256 RGB; finite observations/rewards; selected reset preserves peers; exit 0 |

These checks use the production simulator server and remote environment bridge with the maintained profiles. No model or checkpoint is loaded and no RL training is performed. Policy-server isolation and checkpoint interfaces are preserved; trained checkpoint compatibility is not inferred from matching dimensions.

## Native source-provenance qualification (`5ea16a8a`)

Final native capture runs on clean Workflows `5ea16a8aa69913ef87f86500c2110a509683b46c` with Physics deletion `dd10501bc75ae7d74db22d58f86e7a482f492ecb`. Two recordings contain 16 episodes (12 free, four mounted); native HDF5 and sidecar provenance equal the imported source fingerprint. All recorded actions, tips and attenuation samples inspected are finite; action shape is 192x4, RGB is uint8 192x256x256x3, and attenuation is 192x256x256x1.

| Workflow / environment / scene | Native HDF5 | Selection | Frames / action width | Exit |
| --- | --- | --- | --- | --- |
| `endoluminal_navigation` / `EndoluminalNavigation` / `endoluminal_navigation` | `/home/pkorzeniowsk/Projects/i4h/i4h-workflows-worktrees/retirement-refresh/runs/endoluminal_navigation/20261215_224215_retirement_final_mixed12/demos.hdf5` | `demo_10` / native index 2 | 192 / 4 | 0 |
| `endoluminal_navigation_arm` / `EndoluminalNavigationArm` / `endoluminal_navigation_arm` | `/home/pkorzeniowsk/Projects/i4h/i4h-workflows-worktrees/retirement-refresh/runs/endoluminal_navigation_arm/20261215_224215_retirement_final_mixed4/demos.hdf5` | `demo_2` / native index 2 | 192 / 4 | 0 |

Exact replay summary lines:

```text
endoluminal_navigation
[replay] demo_10: tip deviates at most 0.0000 mm from diagnostics/tip_world_m (step 0) over 192 of 192 recorded steps, within the 0.1 mm replay tolerance
Finished replaying 1 episode.
endoluminal_navigation_arm
[replay] demo_2: tip deviates at most 0.0000 mm from diagnostics/tip_world_m (step 0) over 192 of 192 recorded steps, within the 0.1 mm replay tolerance
Finished replaying 1 episode.
```

Recordings use visible Kit, numerical, CUDA 256-pixel fluoroscopy and `--record`, with 12 free environments in the declared repeated patient order and four mounted environments ordered `[A,B,B,A]`. Mounted recording enables vessel contrast; free recording uses the global batched renderer. Selected replays pass only `--replay`, `--episode 2` and their owned `--run-dir`, restoring all recorded settings. Full option arrays are retained in each run directory's `command.json` and in `source-native-manifest.json`; no headless option was used. Both replay processes finish successfully with the unrelated copied synthetic bundle unavailable, and each temporary rename is restored.

The final four-row first/middle/final fluoroscopy contact sheet is `source-fluoroscopy-contact-sheet.png`. Its recorded images were inspected; both selected replay trajectories agree within the unchanged 0.1 mm tolerance, with no numerical mismatch. This targeted rerun does not add a pixel-level replay comparison; exact observation restoration and visible viewport inspection belong to the preceding mechanical probes. Synthetic images establish structural behavior only. This targeted rerun qualifies the final provenance change; it supplements the explicitly versioned earlier 21-episode, four-replay mechanical matrix rather than relabeling it.

## Review-fix native qualification (`1264c18e`)

Three fresh visible recordings contain 17 episodes: one procedural probe, 12 mixed free patients and four mixed mounted patients. Probe logging is enabled with `I4H_CATHETER_PROBE=16` during all recordings. The procedural case completes with an empty containment report; both patient cases print live sample counts without errors. Mounted capture sets `I4H_CATHETER_COUPLING_ITERATIONS=3` and `I4H_CATHETER_COUPLING_RELAXATION=aitken`. Every mounted episode records those effective values. Both fresh replay processes explicitly remove all coupling/probe environment overrides and successfully reconstruct the saved configuration. Source, native HDF5 and sidecar provenance agree.

| Workflow / environment / scene | HDF5 | Selection | Frames / action width | Exit |
| --- | --- | --- | --- | --- |
| `endoluminal_navigation` / `EndoluminalNavigation` / `endoluminal_navigation` | `/home/pkorzeniowsk/Projects/i4h/i4h-workflows-worktrees/retirement-refresh/runs/endoluminal_navigation/20261215_232233_retirement_review_mixed12/demos.hdf5` | `demo_10` / index 2 | 192 / 4 | 0 |
| `endoluminal_navigation_arm` / `EndoluminalNavigationArm` / `endoluminal_navigation_arm` | `/home/pkorzeniowsk/Projects/i4h/i4h-workflows-worktrees/retirement-refresh/runs/endoluminal_navigation_arm/20261215_232233_retirement_review_mixed4/demos.hdf5` | `demo_2` / index 2 | 192 / 4 | 0 |

Exact final replay summary lines:

```text
endoluminal_navigation
[replay] demo_10: tip deviates at most 0.0000 mm from diagnostics/tip_world_m (step 0) over 192 of 192 recorded steps, within the 0.1 mm replay tolerance
Finished replaying 1 episode.
endoluminal_navigation_arm
[replay] demo_2: tip deviates at most 0.0000 mm from diagnostics/tip_world_m (step 0) over 192 of 192 recorded steps, within the 0.1 mm replay tolerance
Finished replaying 1 episode.
```

Both maximum tip deviations remain within the unchanged 0.1 mm tolerance. Each mixed replay runs with the unrelated copied synthetic bundle unavailable; all temporary renames are restored. Options are visible Kit, numerical, CUDA 256-pixel fluoroscopy and native recording; mounted capture additionally enables vessel contrast. Replay uses `--replay`, `--episode 2` and its owned `--run-dir`. Exact commands and environment overrides are retained in each run directory. Native shapes are 192x4 actions, uint8 192x256x256x3 RGB and 192x256x256x1 attenuation, with finite checked actions, tips and attenuation.

The five-row first/middle/final contact sheet is `review-fluoroscopy-contact-sheet.png`. Recorded images were inspected; this targeted review-fix rerun does not add a pixel-level replay comparison. Earlier mechanical probes supply exact observation restoration and visible viewport inspection. Synthetic anatomy images establish structural behavior only. The full earlier mechanical/RL/timing matrix retains its explicitly named source revisions, and no timing trial was repeated to obtain a better result.

## Matched performance against current main

Each comparison uses the same scene, s0011 patient, numerical solver settings, environment count and renderer settings on the RTX PRO 6000. Both sides use visible Kit, CUDA 256-pixel fluoroscopy, hardware sampling and DSA disabled. Free runs use eight environments and 20 warmup steps; mounted runs use four environments and 100 warmup steps. Each run measures 200 complete control steps sequentially. Every recorded workload/configuration field compared matches.

| Workload | Source | Median step (ms) | p95 step (ms) | Environment steps/s | Sampled peak process GPU (MiB) | Peak measured Torch (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| endoluminal_navigation (8 envs) | main | 39.078 | 45.471 | 222.031 | 4544 | 55.42 |
| endoluminal_navigation (8 envs) | candidate | 42.154 | 103.482 | 150.696 | 4542 | 55.42 |
| endoluminal_navigation_arm (4 envs) | main | 40.022 | 44.705 | 104.980 | 4730 | 31.21 |
| endoluminal_navigation_arm (4 envs) | candidate | 54.037 | 117.319 | 62.596 | 4514 | 31.21 |

The candidate is slower in both measured pairs, especially p95. This result is retained as a limitation; performance is report-only under the approved plan, and no tolerance or success gate was changed. These are single matched run pairs on an active workstation, so the results do not establish an isolated cause or a stable speed ratio. No trials were repeated to obtain a passing timing result.

Process GPU memory is sampled through NVML once per second across startup, warmup and measurement; Torch peak allocation is reset after warmup. Timing excludes startup/warmup and includes scripted input, environment stepping, observation/fluoroscopy work, visible rendering and synchronization. The 120 Hz physics and 30 Hz control values in metadata are configured rates, separate from measured loop throughput. Both sides select numerical to match solver settings. Historical legacy comparisons retain their own revisions in the older report. Additional mixed-real-patient timing is unavailable because only one prepared real-patient bundle is present.

Raw per-step samples, memory samples, source revisions, commands and phase logs are retained in `performance-*.json`, `performance-*.log` and `performance-manifest.json` under the aggregate evidence directory.

## Independent repair compatibility

Physics #94 and Workflows #416 remain separate. Physics support merged cleanly with #94 into local compatibility candidate `70224ff6`. Workflows integration had
three selective conflicts in documentation, qualification flags and the Physics pin; the separate compatibility branch retains both APIs and is refreshed
through the final runtime source. The complete focused eager/captured proxy, hosted-reset and catheter-mount integration set passes 124 tests on the separate
combined Physics candidate; 11 Workflows continuation checks also pass. The Workflows compatibility branch was refreshed through the final provenance change as
`93a211b8`; three renderer-continuation cases pass again after the clean merge (the prior broader continuation subset passed 11). No changes were pushed to
either repair PR, and no dependency on those PRs is introduced.

## Skill warning triage and signing

The 17 NV-BASE warnings comprise 15 optional code-coverage notices for instruction-only skill directories and two coordinate-tuple PII false positives in the unchanged scene asset reference. Evals, required metadata, links, JSON and script lint checks pass; required security tooling was installed and executed. The documented `--no-llm` local mode was used. The two drifted signatures were identified by both digest comparison and certificate verification. Signing remains assigned to a maintainer.

## Scene-edit completion gate

This approved source migration did not involve interactive layout authoring. No upstream spatial/camera authoring skill or live bridge was used. Persistence was expressly authorized by the approved implementation plan; source edits were made in isolated worktrees. Live-stage edits, bake exports, `vlcheck`, optical camera edits and `verify-bake` are not applicable. Visible dynamic checks and fluoroscopy image inspection provide the runtime evidence. Success rules were preserved, so no new collision-exclusion criterion required a forced-contact negative test. Owned simulator/server cleanup and any unresolved runtime mismatch are recorded in the final evidence.

## Hosted CI handoff

The Physics support and deletion heads passed all their hosted checks. Workflows full hosted CPU runs passed on the provenance-qualified `c07348a2`; automated review subsequently identified the two edge cases fixed in `1264c18e`, and its new automated review passes with all six review threads resolved. Fresh hosted CPU results are recorded against the pushed review-fix/report head in the PR check rollup and local evidence.

At final handoff, the user asked to skip waiting for Blossom because their manager requested proceeding with the merge. Blossom completion is therefore not an acceptance claim for this final update, and no new Blossom dispatch is requested for the final report commit. Earlier GPU evidence retains its own source revision. The author independently marked all three PRs ready for review; no PR was merged by this implementation.

## Limits and pending maintainer work

Physical keyboard, leader and XR operation were not exercised; native probes use scripted Kit events. No compatible trained checkpoint was supplied for inference qualification. Only s0011 is available as a prepared real-patient bundle, so heterogeneous tests use synthetic anatomies and mixed-real timing remains unqualified. The older artificial vertical mounted fixture is not claimed as qualified. Short continuation probes do not establish expert target arrival or a settled approach.

The full Arena suite's eight skips are explicit: one bend mapping case outside its exact reproduction range, four coupled-poke configuration checks that require starting Kit in their dedicated harness, and three optional patient-digital-twin exporter contract tests whose separate tool environment was not installed in this worktree. The 22 standalone Physics skips remain skips; the actual native Arena integration and visible rendering checks are qualified separately here.

Maintainers still own signing the two changed skills and the ordered merges. Hosted checks must correspond to the final pushed PR heads; consult the PR check rollups rather than interpreting dispatch or old source results as acceptance. If a hosted check fails, it remains a failure until investigated and corrected or explicitly handed off as blocked.

## Evidence and cleanup

Current raw logs, failed attempts, source/import/dependency records, commands, signature reports, HDF5 inspection, native manifest, RL bridge results and timing
samples are under `runs/retirement/20261215_refresh/` in `/home/pkorzeniowsk/Projects/i4h/i4h-workflows-worktrees/retirement-refresh`. Native run directories
are under `runs/<workflow>/20261215_215743_retirement_final_*` for the mechanical matrix and `runs/<workflow>/20261215_224215_retirement_final_*` for the
source-provenance rerun, and `runs/<workflow>/20261215_232233_retirement_review_*` for the final review fixes; large HDF5 files are backed by
`/media/pkorzeniowsk/DATA/Artifacts/i4h-retirement-20261215-refresh/native/` through those paths. Physics support/deletion logs are in each isolated worktree's
`runs/retirement/20261215_refresh/`.

Original PR heads are retained as local recovery branches and as ancestors of the updated heads; unrelated checkouts and dirty work are preserved. All native simulators and RL servers are stopped through their normal owned process lifecycle. No live-authoring bridge was started. No source or numerical mismatch remains in executed correctness checks; the measured timing regressions, unavailable qualification and pending signing/merges are retained above.

The maintained targets are `endoluminal_navigation` → `EndoluminalNavigation` and `endoluminal_navigation_arm` → `EndoluminalNavigationArm`; the static regression is `endoluminal_aorta_fluoroscopy` → `EndoluminalAortaFluoroscopy`. Arena owns scene/policy integration, numerical Physics owns solver mechanics, and native Isaac Lab HDF5 owns recordings. The next rollout skill is `i4h-workflow-validate`; further dataset replay uses `i4h-workflow-dataset-replay` on a compatible source/configuration.
