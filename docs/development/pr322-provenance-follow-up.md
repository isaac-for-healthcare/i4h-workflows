# Navigation solver provenance follow-up

PR #322 fixes solver selection and manual guidance. It does not enforce the complete IL-to-RL provenance chain. Current navigation RL profiles require legacy demonstrations, legacy IL baseline evaluation, and legacy evaluation of RL/exported checkpoints.

A separate implementation should:

1. Persist the selected backend in RLinf training, resume and export metadata, with parity to RSL-RL's existing backend fields.
2. Reject datasets mixing solvers or incompatible embodiments; preserve solver identity through HDF5-to-LeRobot conversion and merges. Define an explicit migration policy for older metadata-less data.
3. Persist solver, embodiment, anatomy contract and source provenance in IL checkpoints rather than relying on directory names or manual notes.
4. Check checkpoint/backend compatibility at RL initialization, resume, export and maintained-launcher evaluation, with actionable errors naming both sides. Do not silently switch a recording's solver or infer equivalence from action widths.

Acceptance should include a legacy demonstration → IL → RLinf → export → legacy evaluation path, compatible RSL-RL paths, and negative tests for mixed data, older metadata, mismatched checkpoints and explicit override conflicts. Choose and document any supported transfer experiment separately from ordinary same-solver evaluation.
