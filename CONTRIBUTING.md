# Contributing to NVIDIA Isaac for Healthcare

## License Guidelines

- Make sure that you can contribute your work to open source. Verify that no license and/or patent conflict is introduced by your code. NVIDIA is not responsible for conflicts resulting from community contributions.

- We require community submissions under the Apache 2.0 permissive open source license, which is the [default for Isaac for Healthcare](./LICENSE).

- We require that members [sign](#signing-your-contribution) their contributions to certify their work.

### Coding Guidelines

- All source code contributions must strictly adhere to the Isaac for Healthcare coding style.

### Signing Your Contribution

- We require that all contributors "sign-off" on their commits. This certifies that the contribution is your original work, or you have rights to submit it under the same license, or a compatible license.

- Any contribution which contains commits that are not Signed-Off will not be accepted.

- To sign off on a commit you simply use the `--signoff` (or `-s`) option when committing your changes:

  ```bash
  git commit -s -m "Add cool feature."
  ```

  This will append the following to your commit message:

  ```text
  Signed-off-by: Your Name <your@email.com>
  ```

- Full text of the DCO:

  ```text
    Developer Certificate of Origin
    Version 1.1

    Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

    Everyone is permitted to copy and distribute verbatim copies of this license document, but changing it is not allowed.
  ```

  ```text
    Developer's Certificate of Origin 1.1

    By making a contribution to this project, I certify that:

    (a) The contribution was created in whole or in part by me and I have the right to submit it under the open source license indicated in the file; or

    (b) The contribution is based upon previous work that, to the best of my knowledge, is covered under an appropriate open source license and I have the right under that license to submit that work with modifications, whether created in whole or in part by me, under the same open source license (unless I am permitted to submit under a different license), as indicated in the file; or

    (c) The contribution was provided directly to me by some other person who certified (a), (b) or (c) and I have not modified it.

    (d) I understand and agree that this project and the contribution are public and that a record of the contribution (including all personal information I submit with it, including my sign-off) is maintained indefinitely and may be redistributed consistent with this project or the open source license(s) involved.
  ```

## Pre-commit Hooks

We use pre-commit hooks to ensure code quality. To set up pre-commit:

1. Install pre-commit:

   ```bash
   pip install pre-commit
   ```

2. To check your code before committing:

   ```bash
   pre-commit run --all-files
   ```

3. To automatically fix linting and formatting errors:

   ```bash
   pre-commit run --all-files
   ```

## Running Tests

Set up the independently locked component environments, then run the repository test dispatcher:

```bash
./setup.sh
python scripts/run_tests.py
```

For only the fastest workflow-contract subset:

```bash
python scripts/run_tests.py --suite light
```

To run the same CPU suites and coverage report used by GitHub Actions:

```bash
python scripts/run_tests.py --suite ci --coverage
```

The generated `coverage.xml` reports coverage for CPU-testable repository code. Arena and simulator integration are validated separately by the GPU smoke suite.

Suites whose project depends on a component checkout are skipped, and named at the end of the run, when `./setup.sh` has not cloned it.

On a configured GPU host, run the recorded headless workflow smokes used by Blossom through `./run.sh`: one episode of each rule-based and demo mode, and six episodes of the `assemble_trocar` GR00T N1.5 policy in one session. The checkpoint completes about three quarters of its episodes, so that smoke passes when at least one of the six succeeds:

```bash
python scripts/run_tests.py --suite gpu
```

The GPU suite also validates the real sensor inside Isaac Sim on both fluoroscopy
devices. This checks DSA on/off, consecutive frames, separate renderer
buffers, batch resizing, and distinct environment images; either device failing
fails the suite. CUDA requires the toolkit described in the README. To run only
the dependency-pin validation:

```bash
python scripts/run_tests.py --suite dependency-pins
```

### GPU checks on GitHub Actions

The [CI workflow](.github/workflows/ci.yml) runs on `pull-request/<number>` branches created by the PR copy bot. The CPU job compares the PR's merge base with the exact commit under test. It includes both sides of renames and all commits in the PR. The job summary lists the checks in execution order. Use **Actions → CI → Run workflow** for a full run.

The [planner](scripts/plan_gpu_tests.py) combines the checks affected by each path. For example, a scissors policy edit selects only the scissors rollout, a shared navigation scene edit selects both navigation demos, and a fluoroscopy renderer edit selects the CUDA and Vulkan checks plus all three endoluminal demos. Documentation, offline tools and CPU-only tests can skip the GPU job. Shared runtime, setup, CI and unknown changes select the entire suite, as does an unavailable comparison.

Before allocating a GPU, CI checks the launch arguments against the workflow declarations. If the policy smoke is selected, the CPU runner also downloads the FlashAttention wheel pinned in the GR00T N1.5 lockfile. Both runners verify its SHA-256 digest against that lockfile. This catches download failures early and avoids relying on the GPU runner's connection to the wheel host.

On the RTX runner, CI checks the graphics libraries and any required navigation source metadata, then runs the selected renderer checks and single-episode smokes. The first failure stops the job. Only a selected policy smoke installs GR00T N1.5, after the earlier checks pass.

The default runner is `linux-amd64-gpu-rtxpro6000-latest-1`. If your organization uses another runner pool, set the Actions variable `I4H_GPU_RUNNER` to an x86-64 Linux runner label with Docker GPU support and an RTX GPU meeting the [Isaac Sim requirements](README.md#requirements). The separate Blossom `/build` workflow remains available.

Preview the selection for committed changes against a base branch, or reproduce a subset on a configured GPU host:

```bash
python3 scripts/plan_gpu_tests.py --base origin/main
python3 scripts/run_tests.py --suite gpu --fail-fast --gpu-tests dependency-pins endoluminal_navigation
```

Keep [the path rules](scripts/plan_gpu_tests.py) and [their CPU tests](tests/test_plan_gpu_tests.py) in sync when adding a smoke or sharing a component between workflows. The unfiltered `--suite gpu` command runs every check and collects all failures by default.

### Black Duck on GitHub Actions

The [Black Duck workflow](.github/workflows/black-duck.yml) runs independently of GPU selection. NVIDIA's [Pulse OSS workflow](https://github.com/NVIDIA/security-workflows/blob/v0.7.0/docs/vuln-scan/README.md) scans dependencies on trusted `pull-request/<number>` branches and runs a full scan on `main`. It searches nested projects and requires the UV detector so an empty scan cannot pass just because the root has no lockfile.

The workflow needs the repository's `NSPECT_ID` for full scans, the platform's Vault configuration and Pulse access for both branch patterns. It does not update the nSpect inventory. During migration, findings produce warnings, while scanner errors and invalid reports fail the job. Keep the existing Blossom check until both scan modes have been verified.

## Releasing

Release candidates (`vX.Y.Z-rcN`) are tagged from `main` as it is, and `CHANGELOG.md` keeps their notes under `## [Unreleased]`. The final release needs one more PR, merged last before its tag, so that the tag carries its own changelog entry. The 0.8.0 and 0.9.0 tags shipped without one.

1. In `CHANGELOG.md`, rename `## [Unreleased] - <title>` to `## [X.Y.Z] - <title>` and add an empty `## [Unreleased]` heading above it.
2. Close the entry the way `[0.9.0]` does: a `Pins:` line naming the physics simulation, sensor simulation and digital twin commits from `third_party/setup.sh` and the asset build from `arena/i4h_arena/assets/constants.py`, and a link to the `vX.Y.Z` release notes.
3. Add `X.Y.Z` to the front of `RELEASED` in `tests/test_release_docs.py`. The test fails when the newest changelog heading and `RELEASED` disagree, or the newest entry lacks its `Pins:` line or release-notes link. It cannot tell that a release is being cut: a skipped release PR shows only once the tag exists, when a checkout of `vX.Y.Z` fails the test until `## [X.Y.Z]` is there.
4. Run `python3 scripts/check_skill_signatures.py --all`. A skill edited since its last signing needs a new signature first ([TESTING.md](TESTING.md#verify-skill-signatures)), or the entry must say which skills ship unsigned.
5. Run `python scripts/run_tests.py --suite light`, merge, and tag the merge commit: `gh release create vX.Y.Z --target <merge sha> --generate-notes`. A release candidate takes `--prerelease` and skips steps 1 to 4.

## Reporting issues

Please open a [Issue Request](https://github.com/isaac-for-healthcare/i4h-workflows/issues) to request an enhancement, bug fix, or other change in Isaac for Healthcare.
