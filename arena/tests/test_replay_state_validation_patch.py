# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the pinned replay comparator with real EpisodeData frames, without Kit."""

import ast
import os
import re
import subprocess
import textwrap
from pathlib import Path

import pytest
import torch
from isaaclab.utils.datasets import EpisodeData

ROOT = Path(__file__).resolve().parents[2]
TARGET = "scripts/tools/replay_demos.py"
FIXTURE = ROOT / "tests/fixtures/replay_demos_headless/replay_demos.py.txt"
PATCHES = tuple(
    ROOT / "third_party" / name
    for name in (
        "isaaclab_replay_demos_headless.patch",
        "isaaclab_replay_demos_keyboard_window.patch",
        "isaaclab_replay_state_validation.patch",
    )
)


def _checkout(root, count):
    target = root / TARGET
    target.parent.mkdir(parents=True)
    target.write_bytes(FIXTURE.read_bytes())
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    for patch in PATCHES[:count]:
        subprocess.run(["git", "-C", str(root), "apply", str(patch)], check=True)
    return target


@pytest.mark.parametrize("count", range(4))
def test_setup_accepts_fresh_and_previously_patched_checkouts(tmp_path, count):
    target = _checkout(tmp_path / "isaaclab", count)
    setup = (ROOT / "third_party/setup.sh").read_text()
    helper = re.search(r"(?ms)^apply_patch_once\(\) \{.*?^\}$", setup)[0]
    start = setup.index("  # Isaac Lab 3.0's replay_demos.py builds a keyboard")
    end = setup.index('    "${THIRD_PARTY_DIR}/isaaclab_replay_state_validation.patch"', start)
    end = setup.index("\n", end)
    snippet = "set -euo pipefail\n" + helper + "\n" + textwrap.dedent(setup[start:end])
    for patch in PATCHES:
        (tmp_path / patch.name).write_bytes(patch.read_bytes())
    env = dict(os.environ, THIRD_PARTY_DIR=str(tmp_path), ISAACLAB_DIR="isaaclab", LOG_PREFIX="test")
    for _ in range(2):
        subprocess.run(["bash", "-c", snippet], env=env, check=True, capture_output=True, text=True)
    expected = _checkout(tmp_path / "expected", len(PATCHES))
    assert target.read_bytes() == expected.read_bytes()


def _checker(source):
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compare_states")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), TARGET, "exec"), namespace)  # noqa: S102
    return namespace["compare_states"]


@pytest.fixture(scope="module")
def compare(tmp_path_factory):
    return _checker(_checkout(tmp_path_factory.mktemp("patched-replay"), len(PATCHES)).read_text())


def _states(value=0.0, *, asset_type="articulation", width=7):
    episode = EpisodeData()
    episode.add(f"states/{asset_type}/robot/root_pose", torch.full((width,), value))
    episode.add(f"states/{'rigid_object' if asset_type == 'articulation' else 'articulation'}", {})
    episode.pre_export()
    recorded = episode.get_next_state()
    runtime = {"articulation": {}, "rigid_object": {}}
    runtime[asset_type]["robot"] = {"root_pose": torch.full((1, width), value)}
    return recorded, runtime


def test_unpatched_checker_rejects_an_identical_real_episode_frame():
    recorded, runtime = _states()
    assert recorded["articulation"]["robot"]["root_pose"].shape == (1, 7)
    with pytest.raises(ValueError, match="State shape of root_pose"):
        _checker(FIXTURE.read_text())(recorded, runtime, 0)


@pytest.mark.parametrize("asset_type", ["articulation", "rigid_object"])
def test_matching_recorded_and_runtime_states_pass(compare, asset_type):
    recorded, runtime = _states(asset_type=asset_type)
    assert compare(recorded, runtime, 0) == (True, "")


def test_comparison_uses_the_selected_runtime_environment(compare):
    recorded, runtime = _states()
    runtime["articulation"]["robot"]["root_pose"] = torch.stack((torch.ones(7), torch.zeros(7)))
    assert compare(recorded, runtime, 1) == (True, "")


@pytest.mark.parametrize("difference,matched", [(0.005, True), (0.02, False)])
def test_existing_absolute_tolerance_is_preserved(compare, difference, matched):
    recorded, runtime = _states()
    runtime["articulation"]["robot"]["root_pose"][0, 3] = difference
    result, log = compare(recorded, runtime, 0)
    assert result is matched
    assert bool(log) is not matched


def test_shape_mismatch_is_not_broadcast_away(compare):
    recorded, runtime = _states()
    runtime["articulation"]["robot"]["root_pose"] = torch.zeros(1, 6)
    with pytest.raises(ValueError, match="State shape of root_pose"):
        compare(recorded, runtime, 0)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("side", ["recorded", "runtime", "both"])
def test_non_finite_values_cannot_count_as_matching_states(compare, value, side):
    recorded, runtime = _states()
    if side in ("recorded", "both"):
        recorded["articulation"]["robot"]["root_pose"][0, 2] = value
    if side in ("runtime", "both"):
        runtime["articulation"]["robot"]["root_pose"][0, 2] = value
    matched, log = compare(recorded, runtime, 0)
    assert not matched
    assert 'root_pose"][2]' in log
