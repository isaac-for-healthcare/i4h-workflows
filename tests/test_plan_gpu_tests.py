# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the GPU selection and the actual recorded launch arguments."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ci_flash_attn
import plan_gpu_tests as planner
import run_tests
import run_workflow


def test_policy_wheel_matches_runner_architecture():
    url, digest = ci_flash_attn.locked_wheel()
    assert url.endswith("_x86_64.whl")
    assert digest.startswith("sha256:")


def test_policy_wheel_is_checked_after_transfer(tmp_path, monkeypatch):
    contents = b"locked wheel"
    url = "https://example.invalid/flash_attn.whl"
    digest = "sha256:" + hashlib.sha256(contents).hexdigest()
    monkeypatch.setattr(ci_flash_attn, "locked_wheel", lambda: (url, digest))
    wheel = tmp_path / "flash_attn.whl"
    wheel.write_bytes(contents)
    assert ci_flash_attn.stage(tmp_path, download=False) == wheel
    wheel.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="does not match"):
        ci_flash_attn.stage(tmp_path, download=False)


@pytest.mark.parametrize("smoke", run_tests.GPU_SMOKES, ids=lambda smoke: smoke.workflow)
def test_recorded_launch_resolves_without_a_gpu(smoke, tmp_path):
    # Like ./run.sh show, resolve every mode before CI requests an RTX runner.
    launch = run_workflow.plan(run_tests.smoke_args(smoke, tmp_path), check_hardware=False)
    assert launch.record == tmp_path / run_tests.GPU_RECORDING
    assert launch.workflow.name == smoke.workflow
    assert launch.mode == smoke.mode
    # A scene or policy shared with a new smoke must select that consumer too.
    policy = launch.workflow.modes[smoke.mode]["policy"].rsplit(".", 1)[0].replace(".", "/")
    for path in (
        f"workflows/{launch.workflow.specialty}/{smoke.workflow}.yaml",
        f"arena/i4h_arena/scenes/{launch.workflow.scene}.py",
        f"arena/i4h_arena/scenes/manifest/{launch.workflow.scene}.yaml",
        f"arena/{policy}.py",
    ):
        assert smoke.workflow in planner.select_tests([path]), path


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        ([], ()),
        (["README.md", "docs/setup.md", "skills/demo/example.py", "tests/test_something.py"], ()),
        (["tasks/gr00t_n17/uv.lock", "tasks/openpi_pi0/pyproject.toml", "rl/tests/test_rl.py"], ()),
        (["tools/dataset/uv.lock", "local-agent/start.sh", "tasks/gr00t_n15/tests/test_serve.py"], ()),
        (["scripts/run_patient_shards.py", "rl/i4h_rl/sim_server.py"], planner.NAVIGATION),
        (["arena/tests/test_slang_fluoroscopy.py"], ("dependency-pins",)),
        (["scripts/validate_dependency_pins.py"], ("dependency-pins",)),
        (["tasks/gr00t_n15/uv.lock"], ("assemble_trocar",)),
        (["arena/i4h_arena/scenes/manifest/panda_phantom.yaml"], ("ultrasound_liver_scan",)),
        (["arena/i4h_arena/scenes/endoluminal_navigation_arm.py"], ("endoluminal_navigation_arm",)),
        (["arena/i4h_arena/scenes/endoluminal_navigation.py"], planner.NAVIGATION),
        (["arena/i4h_arena/envcfg/endoluminal_navigation/numerical.py"], planner.NAVIGATION),
        (
            ["arena/i4h_arena/medical/slang_fluoroscopy.py"],
            ("dependency-pins", "endoluminal_aorta_fluoroscopy", *planner.NAVIGATION),
        ),
        (
            [
                "arena/i4h_arena/assets/g1_trocar.py",
                "docs/design.md",
                "arena/i4h_arena/policies/scissors.py",
                "workflows/hospital-automation-robotics/scissor_pick_and_place.yaml",
            ],
            ("scissor_pick_and_place", "assemble_trocar"),
        ),
    ],
)
def test_selects_union_in_execution_order(paths, expected):
    assert planner.select_tests(paths) == expected


@pytest.mark.parametrize(
    "path",
    [
        "scripts/run_workflow.py",
        ".github/workflows/ci.yml",
        "common/i4h_common/episode.py",
        "arena/uv.lock",
        "arena/i4h_arena/scenes/base.py",
        "third_party/setup.sh",
        "rl/i4h_rl/runtime.py",
        "new-component/file.py",
    ],
)
def test_shared_or_unknown_path_overrides_narrow_selection(path):
    assert planner.select_tests(["arena/i4h_arena/policies/scan.py", path]) == run_tests.GPU_TESTS


def test_manual_and_missing_base_both_plan_every_check(monkeypatch, capsys):
    assert planner.plan("missing-revision") == run_tests.GPU_TESTS
    monkeypatch.setattr(sys, "argv", ["plan_gpu_tests.py"])
    planner.main()
    checks, policy = capsys.readouterr().out.splitlines()
    assert checks == "checks=" + " ".join(run_tests.GPU_TESTS[:-1])
    assert policy == "policy=assemble_trocar"


def test_merge_base_includes_earlier_commits_and_both_sides_of_rename(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-b", "main")
    git("config", "user.name", "GPU test")
    git("config", "user.email", "gpu-test@example.invalid")
    git("config", "commit.gpgsign", "false")
    policies = tmp_path / "arena/i4h_arena/policies"
    policies.mkdir(parents=True)
    (policies / "scan.py").write_text("example")
    git("add", ".")
    git("commit", "-m", "base")
    git("branch", "feature")
    (tmp_path / "setup.sh").touch()
    git("add", ".")
    git("commit", "-m", "unrelated shared change on main")
    git("switch", "feature")
    (policies / "scan.py").rename(policies / "scissors.py")
    git("add", "-A")
    git("commit", "-m", "move across workflows")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/file\nwith spaces").touch()
    git("add", ".")
    git("commit", "-m", "docs follow-up")
    monkeypatch.setattr(planner, "ROOT", tmp_path)
    assert planner.plan("main") == ("scissor_pick_and_place", "ultrasound_liver_scan")
