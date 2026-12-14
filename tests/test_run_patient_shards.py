# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A long patient list split into processes that each hold a few patients."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location("run_patient_shards", ROOT / "scripts" / "run_patient_shards.py")
shards_script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(shards_script)


def test_twins_split_into_consecutive_shards_with_the_rest_last():
    assert shards_script.shards(list("abcdefg"), 3) == [["a", "b", "c"], ["d", "e", "f"], ["g"]]


def test_each_environment_cycles_through_its_shard():
    assert shards_script.env_twins(["a", "b", "c"], 7) == ["a", "b", "c", "a", "b", "c", "a"]
    assert shards_script.env_twins(["a"], 64) == ["a"]
    with pytest.raises(ValueError, match="cannot hold"):
        shards_script.env_twins(["a", "b", "c"], 2)
    with pytest.raises(ValueError, match="at least 1"):
        shards_script.shards(["a"], 0)


def test_dry_run_prints_one_run_per_shard_with_the_passthrough_arguments(tmp_path, capsys):
    code = shards_script.main(
        [
            "endoluminal_navigation",
            "--patient-twin",
            "a.yaml",
            "b.yaml",
            "c.yaml",
            "--patients-per-process",
            "2",
            "--envs",
            "4",
            "--run-dir",
            str(tmp_path),
            "--dry-run",
            "--",
            "--rule-based",
            "--headless",
        ]
    )

    lines = capsys.readouterr().out.splitlines()
    assert code == 0 and len(lines) == 2
    first, second = (line.split(": ", 1)[1].split() for line in lines)
    assert first[1:4] == ["endoluminal_navigation", "--rule-based", "--headless"]
    assert first[first.index("--run-dir") + 1] == str(tmp_path / "shard_00")
    assert [first[i + 1] for i, word in enumerate(first) if word == "--patient-twin"] == ["a.yaml", "b.yaml"] * 2
    assert [second[i + 1] for i, word in enumerate(second) if word == "--patient-twin"] == ["c.yaml"]


def test_a_shard_larger_than_the_environments_is_refused_before_anything_runs(capsys):
    code = shards_script.main(
        ["endoluminal_navigation", "--patient-twin", "a", "b", "c", "--patients-per-process", "3", "--envs", "2"]
    )
    assert code == 2 and "cannot hold" in capsys.readouterr().err
