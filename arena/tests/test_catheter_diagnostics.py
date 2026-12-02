# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Feed measurements must remain correct when rendering slows or input stops."""

from types import SimpleNamespace

import numpy as np
import pytest

from i4h_arena.medical.catheter_diagnostics import (
    RECORDED_CONTAINMENT_FIELDS,
    CatheterEpisodeDiagnostics,
    InsertionSample,
    insertion_report,
    route_coordinate_m,
)
from i4h_arena.medical.newton_catheter_physics import containment_report


def sample(simulation_s, wall_s, feed, offset=0.0):
    points = np.array([[offset, 0.0, 0.0], [offset + 0.1, 0.0, 0.0]])
    return InsertionSample(simulation_s, wall_s, feed, points)


@pytest.mark.parametrize("wall_seconds", [0.1, 1.0, 10.0])
def test_slow_rendering_changes_real_time_factor_but_not_feed_speed(wall_seconds):
    report = insertion_report(sample(0, 0, 0), sample(1, wall_seconds, 0.009, 0.009))
    assert report["commanded_mps"] == pytest.approx(0.009)
    assert report["root_mps"] == pytest.approx(0.009)
    assert report["tip_mps"] == pytest.approx(0.009)
    assert report["real_time_factor"] == pytest.approx(1 / wall_seconds)


def test_command_integral_includes_a_stop_within_the_measurement_window():
    # 9 mm/s for half a second, followed by zero for half a second.
    report = insertion_report(sample(0, 0, 0), sample(1, 10, 0.0045, 0.0045))
    assert report["commanded_mps"] == pytest.approx(0.0045)
    assert report["root_m"] == pytest.approx(report["commanded_m"])


def test_retraction_remains_signed():
    report = insertion_report(sample(1, 1, 0.01, 0.01), sample(2, 2, 0.006, 0.006))
    assert report["commanded_mps"] == pytest.approx(-0.004)
    assert report["tip_mps"] == pytest.approx(-0.004)


def test_tip_progress_follows_a_bend_in_the_route():
    route = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=float)
    old = InsertionSample(0, 0, 0, np.array([[0, 0, 0], [0.9, 0, 0]], dtype=float))
    new = InsertionSample(1, 3, 0.3, np.array([[0, 0, 0], [1, 0.2, 0]], dtype=float))
    report = insertion_report(old, new, route)
    assert report["tip_m"] == pytest.approx(0.3)
    assert report["root_m"] == 0.0


def test_lateral_tip_movement_does_not_count_as_route_progress():
    route = np.array([[0, 0, 0], [1, 0, 0]], dtype=float)
    assert route_coordinate_m(np.array([0.4, 0.1, 0]), route) == pytest.approx(0.4)


@pytest.mark.parametrize("sim, wall", [(0, 1), (1, 0), (-1, 1)])
def test_measurements_cannot_cross_a_clock_reset(sim, wall):
    with pytest.raises(ValueError, match="time must both advance"):
        insertion_report(sample(0, 0, 0), sample(sim, wall, 0))


# --------------------------------------------------------------------------- #
# Episode recording columns
#
# A prolapsed catheter still reports plausible insertion and rotation, and the
# projection hides the fold behind the anatomy, so an episode can reach the
# target and be a demonstration of the wire coiling. These columns are what
# make that difference readable back off the recording.
# --------------------------------------------------------------------------- #
class _Catheter:
    """Stands in for the scene entity, whose data holds (num_envs, N, 3)."""

    def __init__(self, positions):
        self.data = SimpleNamespace(positions_world_m=None if positions is None else np.asarray(positions))


def _straight_rod(num_envs=1, num_points=5):
    single = np.stack([np.linspace(0.0, 0.04, num_points), np.zeros(num_points), np.zeros(num_points)], axis=1)
    return np.stack([single + index for index in range(num_envs)])


def test_the_tip_and_root_are_recorded_as_world_positions():
    provider = CatheterEpisodeDiagnostics(_Catheter(_straight_rod()))

    values = provider.diagnostics()

    np.testing.assert_allclose(values["root_world_m"], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(values["tip_world_m"], [0.04, 0.0, 0.0], atol=1e-6)


def test_the_target_distance_matches_the_operator_readout():
    """Same quantity arrival is judged on, so a recording can be checked against
    the number the operator was watching."""
    provider = CatheterEpisodeDiagnostics(_Catheter(_straight_rod()), target_world_m=(0.04, 0.03, 0.0))

    assert provider.diagnostics()["tip_target_distance_m"] == pytest.approx(0.03)


def test_only_the_first_environment_is_measured():
    """The schema is one trajectory per demo. Flattening the batch would splice
    every rod into one polyline and put the tip between two of them."""
    provider = CatheterEpisodeDiagnostics(_Catheter(_straight_rod(num_envs=3)))

    np.testing.assert_allclose(provider.diagnostics()["tip_world_m"], [0.04, 0.0, 0.0], atol=1e-6)


def test_a_scene_without_a_target_still_records_the_tip():
    """A phantom scene has no centerline and so no goal, which is not a failure."""
    values = CatheterEpisodeDiagnostics(_Catheter(_straight_rod())).diagnostics()

    assert "tip_world_m" in values
    assert "tip_target_distance_m" not in values


def test_nothing_is_recorded_before_there_are_particles():
    """Newton has no particles until the model is finalized, and a frame of
    zeros would read as a rod parked at the origin."""
    assert CatheterEpisodeDiagnostics(_Catheter(None)).diagnostics() == {}


def test_a_torch_tensor_is_brought_to_the_host():
    torch = pytest.importorskip("torch")
    provider = CatheterEpisodeDiagnostics(_Catheter(torch.as_tensor(_straight_rod(), dtype=torch.float32)))

    np.testing.assert_allclose(provider.diagnostics()["tip_world_m"], [0.04, 0.0, 0.0], atol=1e-6)


def test_the_containment_fields_are_the_ones_the_live_probe_prints():
    """Recorded names have to match the probe's, or a run's log and its
    recording describe the same rod in two vocabularies."""
    report = containment_report(
        _straight_rod()[0],
        path_world_m=np.array([[0.0, 0.0, 0.0], [0.04, 0.0, 0.0]]),
        lumen_radii_m=np.array([0.008, 0.008]),
        segment_length_m=0.01,
    )

    recorded = set(RECORDED_CONTAINMENT_FIELDS)
    # The live-vessel fields only exist once a vessel has been built.
    assert recorded - {"live_worst_penetration_mm", "live_samples_outside"} <= set(report)


def test_the_constant_fields_are_left_out():
    """Recording num_particles or rest_length_mm would repeat one number on
    every frame of every episode; they belong to the spec, not the trajectory."""
    for constant in ("num_particles", "rest_length_mm", "num_bend_nodes"):
        assert constant not in RECORDED_CONTAINMENT_FIELDS


def test_batched_episode_diagnostics_select_the_requested_world():
    points = np.array([[[0.0, 0, 0], [1.0, 0, 0]], [[0.0, 1, 0], [2.0, 1, 0]]])
    provider = CatheterEpisodeDiagnostics(SimpleNamespace(data=SimpleNamespace(positions_world_m=points)))
    np.testing.assert_array_equal(provider.diagnostics(0)["tip_world_m"], [1, 0, 0])
    np.testing.assert_array_equal(provider.diagnostics(1)["tip_world_m"], [2, 1, 0])


def test_batch_diagnostics_copy_the_positions_once_per_frame():
    """One host copy per recorded frame, not one per environment."""
    copies = []

    class Positions:
        def __init__(self, points):
            self._points = points

        def detach(self):
            return self

        def cpu(self):
            copies.append(1)
            return self

        def numpy(self):
            return self._points

    points = np.array([[[0.0, 0, 0], [1.0, 0, 0]], [[0.0, 1, 0], [2.0, 1, 0]], [[0.0, 2, 0], [3.0, 2, 0]]])
    provider = CatheterEpisodeDiagnostics(SimpleNamespace(data=SimpleNamespace(positions_world_m=Positions(points))))

    measured = provider.diagnostics_batch(3)

    assert len(copies) == 1
    assert [values["tip_world_m"].tolist() for values in measured] == [[1, 0, 0], [2, 1, 0], [3, 2, 0]]


def test_legacy_fallback_records_each_anatomys_own_handle_report(monkeypatch):
    import warp as wp

    from i4h_arena.medical import newton_catheter_physics as physics
    from i4h_arena.medical.newton_catheter_physics import CatheterEnvAnatomy, CatheterRodHandle, CatheterRodSpec

    anatomies = tuple(
        CatheterEnvAnatomy(
            patient_twin_manifest=f"patient{i}.yaml",
            origin_world_m=(0.0, float(i), 0.0),
            track_direction_world=(1.0, 0.0, 0.0),
            length_m=0.04 * (i + 1),
            initial_path_world_m=((0.0, float(i), 0.0), (0.08, float(i), 0.0)),
            lumen_radii_m=(0.008 / (i + 1),) * 2,
        )
        for i in range(2)
    )
    handle = CatheterRodHandle(CatheterRodSpec(num_envs=2, num_segments=4, env_anatomies=anatomies, device="cpu"))
    # Distinct live wall radii as well as distinct reference anatomy and segment length.
    handle._vessel = SimpleNamespace(
        nodes_per_env=2,
        edges_per_env=1,
        edge_counts=[1, 1],
        edges=wp.array([[0, 1], [2, 3]], dtype=wp.vec2i, device="cpu"),
        positions_per_env=np.array([[[0.0, 0.0, 0.0], [0.08, 0.0, 0.0]], [[0.0, 1.0, 0.0], [0.08, 1.0, 0.0]]]),
        radii=wp.array([0.007, 0.007, 0.003, 0.003], dtype=wp.float32, device="cpu"),
        open_roots=[-1, -1],
        open_root_neighbors=[-1, -1],
    )
    monkeypatch.setattr(physics, "active_handle", lambda: handle)
    points = _straight_rod(2)
    points[1] = points[0] + [0.0, 1.005, 0.0]
    provider = CatheterEpisodeDiagnostics(_Catheter(points))
    measured = provider.diagnostics_batch(2)
    for i, values in enumerate(measured):
        expected = handle.report_containment(points[i], i)
        for field in RECORDED_CONTAINMENT_FIELDS:
            assert values[field] == pytest.approx(expected[field]), (i, field)
    assert measured[0]["live_samples_outside"] != measured[1]["live_samples_outside"]
