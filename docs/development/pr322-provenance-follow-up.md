# Navigation solver provenance follow-up

PR #322 fixed solver selection and manual guidance. It did not enforce the complete IL-to-RL provenance chain. Its legacy demonstration/evaluation path requires that historical compatible release. Maintained navigation RL profiles now use numerical; checkpoint provenance enforcement remains follow-up work.

A separate implementation should:

1. Persist the selected backend in RLinf training, resume and export metadata, with parity to RSL-RL's existing backend fields.
2. Reject datasets mixing solvers or incompatible embodiments; preserve solver identity through HDF5-to-LeRobot conversion and merges. Define an explicit migration policy for older metadata-less data.
3. Persist solver, embodiment, anatomy contract and source provenance in IL checkpoints rather than relying on directory names or manual notes.
4. Check checkpoint/backend compatibility at RL initialization, resume, export and maintained-launcher evaluation, with actionable errors naming both sides. Do not silently switch a recording's solver or infer equivalence from action widths.

Acceptance should include a numerical demonstration → IL → RLinf → export → numerical evaluation path, compatible RSL-RL paths, and negative tests for mixed data, older metadata, mismatched checkpoints and explicit override conflicts. Historical legacy acceptance requires its compatible older release. Choose and document any supported transfer experiment separately from ordinary same-solver evaluation.
