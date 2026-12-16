# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Continuation mismatches must block native qualification, including fresh resume."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "qualify_navigation_native", Path(__file__).parents[1] / "scripts/qualify_navigation_native.py"
)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


@pytest.mark.parametrize(
    "metric,value",
    [
        ("same_process_trajectory_exact", False),
        ("fresh_trajectory_exact", False),
        ("same_process_robot_max_abs_rad", 0.0002943277359008789),
        ("fresh_robot_max_abs_rad", float("nan")),
    ],
)
def test_inexact_continuation_overrides_a_snapshot_pass(metric, value):
    result = driver.finalize_result({"passed": True, "exact_state_roundtrip": True, metric: value})
    assert not result["passed"]
    assert result["continuation_failures"] == [metric]


def test_exact_continuation_preserves_pass_and_existing_failure():
    for passed in (True, False):
        result = dict(passed=passed, fresh_trajectory_exact=True, fresh_robot_max_abs_rad=0.0)
        assert driver.finalize_result(result)["passed"] is passed


@pytest.mark.parametrize("passed", [True, False])
def test_shutdown_receives_status_before_the_runtime_terminates(passed):
    statuses = []

    class FastShutdown:
        def close(self, *, exit_code):
            statuses.append(exit_code)
            raise SystemExit(exit_code)

    if passed:
        driver.close_qualification(FastShutdown(), {"passed": True})
    else:
        with pytest.raises(SystemExit) as error:
            driver.close_qualification(FastShutdown(), {"passed": False})
        assert error.value.code == 1
    assert statuses == [0 if passed else 1]


@pytest.mark.parametrize("step", [0, 2, 4])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_comparison_rejects_nonfinite_at_every_step(step, bad):
    import numpy as np

    expected = np.zeros((1, 2, 3))
    for index in range(5):
        actual = expected.copy()
        if index == step:
            actual[0, 1, 2] = bad
            with pytest.raises(ValueError, match=f"step={step}.*environment=0"):
                driver.comparison_error(expected, actual, index, "catheter")
        else:
            assert driver.comparison_error(expected, actual, index, "catheter") == 0


@pytest.mark.parametrize("shape", [(0, 1, 2), (3, 1, 2), (4, 2, 2)])
def test_incomplete_robot_reference_is_rejected(shape):
    import numpy as np

    archive = {"trajectory": np.zeros((4, 1, 8, 3)), "robot_trajectory": np.zeros(shape)}
    with pytest.raises(ValueError, match="robot_trajectory"):
        driver.validate_references(archive, 4, (1, 8, 3), (1, 2))


@pytest.mark.parametrize("operand", ["reference", "observed"])
@pytest.mark.parametrize(
    "quantity", ["catheter", "robot", "robot_velocity", "robot_position_target", "robot_velocity_target"]
)
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_every_continuation_quantity_requires_finite_operands(operand, quantity, bad):
    import numpy as np

    values = {"reference": np.zeros((1, 2), np.float32), "observed": np.zeros((1, 2), np.float32)}
    values[operand][0, 1] = bad
    with pytest.raises(ValueError, match=quantity):
        driver.comparison_error(values["reference"], values["observed"], 2, quantity)


def test_mounted_arm_requires_robot_reference_but_armless_does_not():
    import numpy as np

    archive = {"trajectory": np.zeros((4, 1, 8, 3))}
    driver.validate_references(archive, 4, (1, 8, 3))
    with pytest.raises(ValueError, match="missing robot_trajectory"):
        driver.validate_references(archive, 4, (1, 8, 3), (1, 2))


def test_reference_dtype_is_rejected_before_restoration():
    import numpy as np

    archive = {"trajectory": np.zeros((4, 1, 8, 3), np.float64)}
    with pytest.raises(ValueError, match="reference dtype"):
        driver.validate_references(archive, 4, (1, 8, 3), catheter_dtype=np.dtype("float32"))
