# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark provenance must describe the solver counts that produced the timings."""

import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "profile_navigation_backends", Path(__file__).parents[1] / "scripts/profile_navigation_backends.py"
)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


@pytest.mark.parametrize("contact,sweeps,pre_sweeps,passes", [(32, 4, 4, 2), (8, 4, 4, 2), (16, 1, 0, 1)])
def test_profile_records_built_counts_independently_of_current_environment(
    monkeypatch, contact, sweeps, pre_sweeps, passes
):
    monkeypatch.setenv("I4H_CATHETER_CONTACT_ITERATIONS", "99")
    monkeypatch.setenv("I4H_CATHETER_VESSEL_SWEEPS", "99")
    monkeypatch.setenv("I4H_CATHETER_VESSEL_PRE_SWEEPS", "99")
    monkeypatch.setenv("I4H_CATHETER_CONTAINMENT_PASSES", "99")
    case = {
        "sim": {"iterations": contact},
        "systems": [
            {"type": "particles", "body": "catheter"},
            {"type": "rod_pbd", "body": "lumen", "sweeps": sweeps, "pre_sweeps": pre_sweeps},
            {"type": "graph_containment", "body": "catheter", "iterations": passes},
            {"type": "rod_direct", "body": "catheter"},
        ],
    }
    saved = json.loads(json.dumps(driver.numerical_iteration_counts(case)))
    assert saved == {
        "contact_coupling_iterations": contact,
        "vessel_sweeps": sweeps,
        "vessel_pre_sweeps": pre_sweeps,
        "containment_passes": passes,
    }


def test_profile_without_a_vessel_does_not_report_unused_spec_defaults():
    case = {
        "sim": {"iterations": 1},
        "systems": [{"type": "particles", "body": "catheter"}, {"type": "rod_direct", "body": "catheter"}],
    }
    assert driver.numerical_iteration_counts(case) == {
        "contact_coupling_iterations": 1,
        "vessel_sweeps": None,
        "vessel_pre_sweeps": None,
        "containment_passes": None,
    }


def test_legacy_profile_requires_older_checkout_before_simulator_import(tmp_path):
    import os
    import subprocess
    import sys

    (tmp_path / "isaaclab").mkdir()
    marker = tmp_path / "simulator_imported"
    (tmp_path / "isaaclab/__init__.py").write_text(
        f'from pathlib import Path\nPath({str(marker)!r}).touch()\nraise RuntimeError("unexpected simulator import")\n'
    )
    result = subprocess.run(
        [sys.executable, str(Path(driver.__file__)), "--backend", "legacy", "--output", str(tmp_path / "result.json")],
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "compatible older checkout" in result.stderr
    assert not marker.exists()
