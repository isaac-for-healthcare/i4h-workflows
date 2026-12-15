# NVBug 7184853: measured bake verification

PR #414's joint persistence must be qualified against the visible, measured robot,
not solely its configured defaults. A correct `default_joint_pos` does not prove
that the reopened arm or head camera retained its pose.

## Verification contract

- Save measured joint positions, root world transforms and attached-camera world
  transforms in the live snapshot. Camera aliases associate preview paths with
  registered-embodiment paths.
- At bridge startup, pause, reset into the saved initial state, refresh kinematics
  and render before announcing READY. Require an explicit successful remote
  acknowledgement; the remote client's process exit alone is insufficient.
  Preserve a failed acknowledgement in `authoring_ready.json`.
- Verification reads measured joints and configured defaults separately. It never
  resets or moves a robot to make a comparison pass. A configured match cannot
  override a measured mismatch.
- Export requires a paused timeline. Record timeline time and control-step count.
  Require those facts to remain unchanged before and after each comparison image.
- Missing or invalid world-pose evidence requires a fresh snapshot. Joint, root or
  camera-pose mismatches fail even if the vision model returns MATCH.

Joint tolerance remains 0.001 radians for hinges and 0.001 metres for sliders;
world-position tolerance is 0.005 metres and world-rotation tolerance is 1 degree.
These are verification tolerances, not physical accuracy claims.

## Release acceptance still required

Run Station and Spark measurements sequentially on the candidate commit. For each
platform retain G1 first save/reopen, G1 second save/reopen and Franka save/reopen.
Use a visibly changed valid joint pose and retain joint names, saved/configured/
measured values, root and camera world transforms, execution facts, source diff,
images, complete vision responses, and `verify_bake.json` for each cycle. Record
coding and vision model identities independently.

Negative cases must include matching configuration with a drifted measured arm,
a changed attached-camera transform with unchanged optics, missing/nonfinite
state, and a vision MATCH paired with a deterministic mismatch. Each must fail.
CPU fixtures and a local simulator smoke do not qualify Station/Spark or Nemotron.
Keep NVBug 7184853 open until platform evidence satisfies these checks.

No signed skill resources change. This source change implements the existing
live-versus-reopened comparison requirement; no re-signing is needed for this
diff. Future skill changes still require the central NVSkills evaluation,
re-signing and catalog synchronization described in `TESTING.md`.

## Local validation, 2026-12-15

The focused suite passed 211 tests. Repository pre-commit hooks and shell syntax
validation passed. The focused command is:

```bash
PYTHONPATH="$PWD/arena:$PWD/common" arena/.venv/bin/python -m pytest -q \
  tests/test_live_scene_edit_script.py tests/test_authoring_info_script.py \
  tests/test_authored_scene.py tests/test_live_session_ownership.py \
  arena/tests/test_authoring_joints.py
```

CPU coverage includes real USD joint-frame and camera-transform calculations,
two consecutive USD pose saves, mocked managed-articulation reads, matching
configuration with changed measured joints, camera/root mismatches despite a
mocked vision MATCH, nonfinite/missing evidence, paused-state requirements,
capture-time execution guards, and failed bridge preparation. Mocked vision
verdicts establish guard behavior only.

A bounded local simulator smoke used the RTX PRO 6000 Blackwell Workstation
Edition, driver 615.71.09, and `panda_phantom --live`. Fresh startup reached READY
with a paused timeline. Export and verification read seven measured joints and
configured defaults. The unchanged pose passed. Writing a 0.1 radian measured
change to `panda_joint1`, without changing defaults, then failed verification:
configured mismatches were empty and the measured joint mismatch was recorded.
The owned simulator was stopped afterwards.

This smoke used direct helper calls, not a coding or vision model. It did not
perform a G1 bake or an edited-source bake/reopen campaign, and does not qualify
Nemotron, Station or Spark. The initial local attempt exposed an unsupported
`is_paused()` API call; it was corrected to the actual timeline API and startup
was repeated in a fresh simulator process.

Raw logs, JSON snapshots and failed reports are retained locally under
`runs/pr414-verification/20261215/`; simulator logs and startup acknowledgements
are under `runs/panda_phantom/pr414*-20261215/`. The `invalid-preset-smoke/`
subdirectory preserves an early diagnostic that used an invalid preset and did
not measure joints; it is excluded from joint-validation evidence.

## Greptile P1: valid hinge angles beyond pi

The preview reader previously reduced every hinge angle to `[-pi, pi]` and then
checked limits. This rejected Franka joint 6 at 3.5 radians even though its upper
limit permits that pose. It now retains the principal angle when legal, otherwise
selects a full-turn equivalent toward the allowed interval, then performs the
same limit check. Prismatic coordinates and off-axis pose rejection are unchanged.
USD link transforms alone cannot recover winding when multiple full turns are
legal; this selection provides a deterministic legal equivalent, not a winding
measurement. Managed articulations continue to export their measured coordinates.

Fourteen added real-USD regression cases cover both angle signs, shifted and
unbounded limits, boundary rounding, save/reopen, truly invalid hinges and an
out-of-range slider. Eight valid-angle cases fail on the preceding implementation.
All 38 joint-reader cases and the expanded 225-test focused suite pass with the
correction; repository pre-commit hooks also pass. Before/after logs are retained
under `runs/pr414-verification/greptile-hinge/`. This follow-up adds no new simulator,
vision-model or Station/Spark qualification.
