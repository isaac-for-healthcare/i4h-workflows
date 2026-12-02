# PR #322 review disposition

The branch merges current main (`0e12c759`) without rewriting published history. Armless navigation defaults to numerical; the mounted arm and current RL profiles retain legacy. Numerical arm runs require a shared patient twin and use eight constraint iterations. Materials, success rules and validated step budgets are unchanged.

## Review items

Comment IDs refer to [PR #322](https://github.com/isaac-for-healthcare/i4h-workflows/pull/322).

| Comment | Disposition |
|---|---|
| 4765445545: legacy anatomy diagnostics | Forward the environment index through the fallback; test two different reference anatomies, segment lengths and live vessels against every recorded containment field. |
| 4765445561: IL-to-RL solver consistency | Require legacy demonstrations and legacy baseline/exported-policy evaluation for current legacy RL profiles. Automated enforcement is the separate [provenance follow-up](pr322-provenance-follow-up.md). |
| 4765445567: profiling duplication and guidance | Extend main's shared opt-in profiler; remove the medical helper, environment toggle and redundant step range. Range actual routed/mounted command writes on both solvers. Document CUDA capture after warmup, completion without killing the run, synchronization and diagnostics retained without recording. |
| 4765445585: shared cine reset coverage | Exercise selected int32-ID and Warp-mask resets through the actual sensor and shared renderer. Inspect cached cine validity immediately, before rendering again, and preserve peers. |
| 4765445592: hand inside patient | Share legacy's 11 cm sheath and 45 degree pose calculation. Derive a full hand-to-authored-root transform, reused by native coupling and reset FK. Preserve the vessel-aligned rod. Existing schema-1 skin-clearance limitations remain documented. |
| 4765445600: no-twin numerical arm | Reject before Kit starts and in the actual embodiment constructor; point procedural users to legacy. |
| 4765445609: reset/wiring coverage | Replace copied-AST configuration/controller coverage with actual imports and embodiment construction. Exercise full-offset FK on a real CPU Newton articulation, reset ordering, cart clearance on both sides, int32 selection, cache reuse and model replacement. |
| 4765445617: numerical-arm readiness wording | Document explicit opt-in, shared-twin requirement, geometry and policy qualification limits. |
| 4765445620: older-dataset errors | Name recorded/requested solvers and provide append flag/new-directory remedies. Direct replay without native continuation names the legacy flag for the direct tool. |
| 4765445626: replay lock and UI table | Move projection labels/keys out of hashed C-arm physics; include complete native mount geometry in continuation identity. Document strict source/revision locking and the legacy alternative. Revision errors name both sides and restoration steps. |
| 4765445630: replay-specific remedy | Repeated-twin replay errors preserve the recorded backend and ask for original shared anatomy instead of suggesting a conflicting solver. |
| 4765445645: misleading direct-scene help | Generate help from the scene's actual default and state numerical-arm/per-patient constraints. |
| 4765445652: stale defaults | Update README, workflow comments, specialty documentation and changelog. |
| 4765445662: scattered defaults | Keep dependency-light shared defaults/choices, require a valid scene for all resolutions, validate RL profile applicability and display its selected solver. RL retains its own choices constant in its isolated environment. |
| 4765445671: missing regression coverage | Test identical-settings groups with distinct images, all-world display mapping, masked rows, RSL-RL flag/parser/artifact paths, direct-scene defaults and explicit legacy GPU smoke configuration. |
| Review 6145593148: stale PR description | Rewrite around final behavior, actual tests and remaining limitations. |

## Qualification

Evidence is retained locally under `runs/endoluminal_navigation_arm/20261202_review_fixes/`, with the profiler report under `runs/endoluminal_navigation/20261202_review_fixes/profile-final/`.

- Light suite: 676 passed.
- Affected Arena and RL tests: 444 passed, two skipped. Additional catheter regression suite: 450 passed, one skipped. Final changed-path checks: 273 passed. These suites overlap; counts are not additive.
- Final exact-comment audit: 116 affected tests passed, one skipped. The original validation skill example now explicitly selects legacy; the armless rollout carries the RL note. Tests also assert cine validity immediately after forgetting, the real action inheritance, cart-first reset ordering, and known scene names in selection errors.
- Dataset component environment: 51 passed. An initial run in the Arena environment lacked LeRobot; the dataset environment resolved that setup error.
- Production schema-2, two-world visible Lab check: maximum authored startup-node error 2.013 micrometres (existing tolerance 10 micrometres); numerical hand position error against legacy target 0.238 micrometres; orientation quaternion dot magnitude approximately one.
- Zero-input hold after Play: maximum arm-joint drift 2.772 microradians; root movement 3.678 micrometres. Feed moved the root 4.801 mm; rotation advanced 0.160 rad and bend 0.120 rad. Repeated reset restored the rod; selected int32 reset preserved the peer's rod, joints and coupling loads exactly. Selected continuation restore also preserved the peer exactly. Cart/table gap was 159 mm, above the 10 mm minimum.
- Production mounted sweep: 192 steps at eight iterations, finite diagnostics, zero kinked nodes, zero live vessel samples outside; chord lengths 98.89–102.59% of rest length. New recording includes complete numerical initial continuation and backend/anatomy provenance. Maintained-launcher replay completed its episode.
- Legacy visible Lab comparison: its commanded hand target differs from the numerical target by 0.211 micrometres; the legacy servo settled 2.20 mm from that command. The explicit legacy procedural GPU smoke completed 48 steps with recorded frames and finite root/tip positions; lumen-dependent diagnostics are absent/NaN without anatomy.
- Completed Nsight capture with explicit CUDA fluoroscopy: 48 total steps, 20 warmup steps, 28 captured `tick`/`env.step` ranges, 112 routed `catheter.control` ranges and 28 diagnostics ranges, all with matched ends. Sensor/DRR ranges are present. The first capture exposed a duplicate `__main__` phase state; the canonical-module entry-point fix has a regression test, and the second capture verifies the corrected path. Shared profiling tests: 23 passed. No performance speedup is claimed from these qualification captures.
- The optional upstream `replay_demos.py --validate_states` checker fails at the first state because `EpisodeData.get_state` retains a batch dimension while `compare_states` expects an unbatched row. This is separate from the successful maintained replay and selected-continuation checks; stepwise checker validation is not claimed.
- Current patient loading rejects schema-1 bundles with a rebuild hint, so visible schema-1 comparison is unavailable on the merged runtime. The historical schema-1 grip-under-skin limitation is accepted documentation, not a skin-clearance fix. No anatomy colliders or patient-specific sheath sizing are added.
- NV-BASE required validation passed, including installed local skillspector; all 15 eval schemas passed. Its 17 advisory warnings comprise two pre-existing scene-coordinate PII false positives and 15 catalog coverage advisories. No missing-tool, schema, script-lint or link failure is accepted.
- Formatting, lint and changed Markdown link checks passed.

The local simulator uses the existing runtime overlay and pinned physics `a472bc21`, sensor `ccf08431`, twin `a1670716`, Lab `3939445`, Arena `67f5b19` and Newton `b70ad54` sources. The pre-existing legacy adapter patch is preserved byte-for-byte, and is not included in this PR. Runtime recordings and overlays are not committed. The dirty standalone checkout and unrelated worktrees are unchanged.

A trained `policy_n17` checkpoint remains unavailable. Navigation-policy success is unmeasured; scripted sweep completion is not navigation success.
