# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import types

import numpy as np
import pytest
import yaml

from i4h_arena.medical import slang_fluoroscopy
from i4h_arena.medical.carm import (
    FOLLOW_TIP_ENV_VAR,
    PAN_LOG_ENV_VAR,
    CArmState,
    ReferenceProjectionCArmStateProvider,
    SceneCArmStateProvider,
    follow_tip_enabled,
    pan_log_seconds,
    panned_isocenter_offsets,
)
from i4h_arena.medical.catheter import CatheterState
from i4h_arena.medical.patient_twin import PatientTwin
from i4h_arena.medical.patient_volume import PatientVolume
from i4h_arena.medical.slang_fluoroscopy import SlangFluoroscopyRenderer, solve_projection_geometry

# 1100 HU maps to 0.01 /mm on the default interventional curve.
_UNIFORM_HU = 1100.0


def _patient_volume(
    tmp_path,
    *,
    with_vessel_mask: bool = False,
    coordinate_frame: str = "DICOM_LPS",
    world_from_lps_m: np.ndarray | None = None,
    hu: np.ndarray | None = None,
    vessel_mask: np.ndarray | None = None,
) -> PatientVolume:
    """A schema-2 bundle; ``hu`` and ``vessel_mask`` replace the default uniform 4x4x4 cube."""
    from xray_simulator.scan_volume import from_array

    # Spacing (1, 2, 3) mm along x, y, z with voxel corners at the origin, so the volume
    # frame matches the renderer's default axis-aligned frame.
    voxel_to_lps_mm = np.diag([1.0, 2.0, 3.0, 1.0])
    voxel_to_lps_mm[:3, 3] = (0.5, 1.0, 1.5)
    # The same patient stored in either scanner frame: RAS flips the first two axes.
    ras = coordinate_frame == "NIFTI_RAS"
    scan_from_lps = np.diag((-1.0, -1.0, 1.0, 1.0)) if ras else np.eye(4)
    world_from_lps_m = np.eye(4) if world_from_lps_m is None else world_from_lps_m
    folder = tmp_path / "bundle"
    from_array(
        np.full((4, 4, 4), _UNIFORM_HU, dtype=np.float32) if hu is None else np.asarray(hu, dtype=np.float32),
        scan_from_lps @ voxel_to_lps_mm,
        world_frame="RAS" if ras else "LPS",
    ).save(folder)
    artifacts = {"hu_volume": "volume.npy", "volume_metadata": "volume.yaml"}
    if with_vessel_mask or vessel_mask is not None:
        if vessel_mask is None:
            vessel_mask = np.zeros((4, 4, 4), dtype=np.uint8)
            vessel_mask[1:3, 1:3, :] = 1
        np.save(folder / "vessel_mask.npy", np.asarray(vessel_mask, dtype=np.uint8))
        artifacts["vessel_mask"] = "vessel_mask.npy"
    (folder / "patient_twin.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 2,
                "patient_id": "synthetic",
                "coordinate_frame": "RAS" if ras else "LPS",
                "spatial_unit": "mm",
                "meters_per_unit": 0.001,
                "transforms": {
                    "voxel_to_scan": (scan_from_lps @ voxel_to_lps_mm).tolist(),
                    # Placement hints are expressed in the scan frame.
                    "world_from_scan_m": (world_from_lps_m @ scan_from_lps).tolist(),
                },
                "artifacts": artifacts,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return PatientVolume.load(PatientTwin.load(folder / "patient_twin.yaml"))


def _carm(patient: PatientVolume) -> CArmState:
    center = patient.volume_mm_to_world(patient.center_xyz_mm)
    return CArmState(
        source_world_m=np.asarray([center + [0.0, 0.0, -0.10]]),
        detector_center_world_m=np.asarray([center + [0.0, 0.0, 0.10]]),
        detector_x_axis_world=np.asarray([[1.0, 0.0, 0.0]]),
        detector_size_m=(0.064, 0.064),
    )


def test_scene_carm_provider_reads_isaac_xyzw_quaternions() -> None:
    class FakeAsset:
        def __init__(self, position, quaternion):
            self.position = np.asarray([position], dtype=np.float32)
            self.quaternion = np.asarray([quaternion], dtype=np.float32)

        def get_world_poses(self):
            return self.position, self.quaternion

    source = FakeAsset((0.0, 0.0, -1.0), (0.0, 0.0, 0.0, 1.0))
    detector = FakeAsset((0.0, 0.0, 1.0), (0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)))

    state = SceneCArmStateProvider(source, detector, detector_size_m=(0.2, 0.2)).snapshot(1)

    np.testing.assert_allclose(state.detector_x_axis_world, [[0.0, 1.0, 0.0]], atol=1e-6)


@pytest.mark.parametrize("coordinate_frame", ["DICOM_LPS", "NIFTI_RAS"])
def test_reference_projection_provider_aims_the_named_views_at_the_patient(tmp_path, coordinate_frame) -> None:
    """AP must run anterior-posterior, and the obliques must sweep about the body.

    The frame used to be taken from the volume's storage axes. On a real twin
    those map to patient left, posterior and superior, which aimed "AP" along the
    patient's *superior* axis -- a projection down the length of the body -- and
    swept the orbit toward the left instead of around it, leaving a true AP
    unreachable at any angle.

    Asserting the beam in patient terms is what catches that. The test this
    replaced compared the projection against the volume frame and passed
    throughout, because agreeing with the volume frame was the bug.

    Both fixture conventions put patient left, posterior and superior along
    the positive world axes.
    """
    patient = _patient_volume(tmp_path, coordinate_frame=coordinate_frame)
    left = np.array([1.0, 0.0, 0.0])
    posterior = np.array([0.0, 1.0, 0.0])
    superior = np.array([0.0, 0.0, 1.0])
    anterior = -posterior

    class Orbit:
        angle_rad = np.zeros(1, dtype=np.float32)

    orbit = Orbit()
    provider = ReferenceProjectionCArmStateProvider(
        patient.twin,
        orbit,
        detector_size_m=(0.6144, 0.6144),
    )

    for angle_deg in (0.0, 45.0, 90.0, -30.0):
        orbit.angle_rad[:] = np.deg2rad(angle_deg)
        state = provider.snapshot(1)
        beam = state.detector_center_world_m[0] - state.source_world_m[0]
        beam /= np.linalg.norm(beam)
        radians = np.deg2rad(angle_deg)
        expected = np.sin(radians) * left + np.cos(radians) * anterior

        np.testing.assert_allclose(beam, expected, atol=1e-6)
        # The defining property of an LAO/RAO sweep: it turns about the body's
        # long axis, so the beam stays in the patient's transverse plane.
        assert abs(float(np.dot(beam, superior))) < 1e-6

        projection = solve_projection_geometry(patient, state, width=1024, height=1024)
        np.testing.assert_allclose(projection.translation_xyz_mm, [0.0, 0.0, 0.0], atol=1e-7)

    orbit.angle_rad[:] = 0.0
    state = provider.snapshot(1)
    # Vertical axis of the image, derived by the renderer as beam x u. Inferior
    # means the head is drawn at the top rather than upside down.
    vertical = np.cross(anterior, state.detector_x_axis_world[0])
    np.testing.assert_allclose(vertical, -superior, atol=1e-6)


@pytest.mark.parametrize("rotated", [False, True], ids=["identity", "rotated-and-translated"])
def test_lps_and_ras_produce_identical_carm_poses_and_renderer_geometry(tmp_path, rotated) -> None:
    world_from_lps_m = np.eye(4)
    if rotated:
        from scipy.spatial.transform import Rotation

        world_from_lps_m[:3, :3] = Rotation.from_euler("xyz", [23.0, -37.0, 61.0], degrees=True).as_matrix()
        world_from_lps_m[:3, 3] = [0.4, -0.2, 1.3]
    patients = []
    states = []
    angles = np.deg2rad([0.0, 45.0, 90.0, -30.0])
    for frame in ("DICOM_LPS", "NIFTI_RAS"):
        directory = tmp_path / frame
        directory.mkdir()
        patient = _patient_volume(directory, coordinate_frame=frame, world_from_lps_m=world_from_lps_m)
        original_transform = patient.twin.world_from_patient_m.copy()
        provider = ReferenceProjectionCArmStateProvider(
            patient.twin, types.SimpleNamespace(angle_rad=angles), detector_size_m=(0.6144, 0.6144)
        )
        states.append(provider.snapshot(len(angles)))
        patients.append(patient)
        np.testing.assert_array_equal(patient.twin.world_from_patient_m, original_transform)

    np.testing.assert_allclose(patients[0].twin.voxel_to_world_m, patients[1].twin.voxel_to_world_m)
    for name in ("source_world_m", "detector_center_world_m", "detector_x_axis_world"):
        np.testing.assert_allclose(getattr(states[0], name), getattr(states[1], name), atol=1e-12)
    for index in range(len(angles)):
        projections = [
            solve_projection_geometry(patient, state, width=64, height=64, env_index=index)
            for patient, state in zip(patients, states, strict=True)
        ]
        for name in (
            "rotation_zxy_rad",
            "translation_xyz_mm",
            "local_to_volume",
            "isocenter_volume_mm",
            "source_to_detector_mm",
            "source_to_isocenter_mm",
            "pixel_spacing_mm",
        ):
            np.testing.assert_allclose(getattr(projections[0], name), getattr(projections[1], name), atol=1e-9)


# --------------------------------------------------------------------------- #
# Panning the isocenter to keep the tip in frame
# --------------------------------------------------------------------------- #


def test_a_tip_inside_the_keep_zone_leaves_the_frame_alone():
    """A frame that tracked the tip continuously would shake, and would also
    pin the tip to the middle of every image -- discarding tip position within
    the frame as something a policy could read."""
    pan = panned_isocenter_offsets(
        np.array([0.05]), np.zeros(1), half_fov_m=0.15, keep_fraction=0.6, limits_m=(-1.0, 1.0)
    )

    np.testing.assert_allclose(pan, [0.0])


def test_a_tip_past_the_keep_zone_pans_it_back_to_the_boundary():
    """Exactly to the boundary, not to the centre: the smallest move that
    restores the invariant, which is also how a pan reads in a lab."""
    pan = panned_isocenter_offsets(
        np.array([0.12]), np.zeros(1), half_fov_m=0.15, keep_fraction=0.6, limits_m=(-1.0, 1.0)
    )

    # Keep zone is 0.6 * 0.15 = 0.09, so a tip at 0.12 pans by 0.03.
    np.testing.assert_allclose(pan, [0.03])


def test_the_pan_is_hysteretic_so_a_settled_tip_does_not_creep():
    """Once at the boundary the frame must stop, or every step nudges it again."""
    first = panned_isocenter_offsets(
        np.array([0.12]), np.zeros(1), half_fov_m=0.15, keep_fraction=0.6, limits_m=(-1.0, 1.0)
    )
    second = panned_isocenter_offsets(np.array([0.12]), first, half_fov_m=0.15, keep_fraction=0.6, limits_m=(-1.0, 1.0))

    np.testing.assert_allclose(second, first)


def test_the_pan_follows_a_tip_retreating_the_other_way():
    pan = panned_isocenter_offsets(
        np.array([-0.12]), np.zeros(1), half_fov_m=0.15, keep_fraction=0.6, limits_m=(-1.0, 1.0)
    )

    np.testing.assert_allclose(pan, [-0.03])


def test_the_pan_stops_at_the_edge_of_the_scanned_volume():
    """Panning past the anatomy renders a blank detector, which reads as a
    broken sensor rather than as the frame having run out of patient."""
    pan = panned_isocenter_offsets(
        np.array([5.0]), np.zeros(1), half_fov_m=0.15, keep_fraction=0.6, limits_m=(-0.2, 0.2)
    )

    np.testing.assert_allclose(pan, [0.2])


def test_a_tip_that_is_nowhere_yet_does_not_drag_the_frame_away():
    """Before Newton finalizes its model the tip reads as infinity."""
    pan = panned_isocenter_offsets(
        np.array([np.inf]), np.array([0.02]), half_fov_m=0.15, keep_fraction=0.6, limits_m=(-1.0, 1.0)
    )

    np.testing.assert_allclose(pan, [0.02])


def test_each_environment_pans_on_its_own_tip():
    pan = panned_isocenter_offsets(
        np.array([0.0, 0.12, -0.12]),
        np.zeros(3),
        half_fov_m=0.15,
        keep_fraction=0.6,
        limits_m=(-1.0, 1.0),
    )

    np.testing.assert_allclose(pan, [0.0, 0.03, -0.03])


def test_following_the_tip_is_on_but_can_be_pinned_back(monkeypatch) -> None:
    """On by default because a fixed frame loses the tip for 40% of a run, with
    an escape hatch because panning is the only thing that gives the renderer a
    non-zero pose translation."""
    monkeypatch.delenv(FOLLOW_TIP_ENV_VAR, raising=False)
    assert follow_tip_enabled() is True

    for value in ("1", "true", "yes", "on", "ON"):
        monkeypatch.setenv(FOLLOW_TIP_ENV_VAR, value)
        assert follow_tip_enabled() is True

    for value in ("0", "false", "", "off"):
        monkeypatch.setenv(FOLLOW_TIP_ENV_VAR, value)
        assert follow_tip_enabled() is False


def test_the_pan_log_is_off_until_an_interval_is_asked_for():
    assert pan_log_seconds({}) == 0.0


@pytest.mark.parametrize("value, expected", [("1", 1.0), ("0.5", 0.5), (" 5 ", 5.0)])
def test_the_pan_log_takes_an_interval_in_seconds(value, expected):
    """An interval rather than a frame budget.

    A budget of opening frames spends itself while the tip is still near the
    isocenter and the pan is legitimately zero, so it records only the case it
    was not written to explain, and whether the frame later tracked the tip has
    to be recovered by correlating screenshots.
    """
    assert pan_log_seconds({PAN_LOG_ENV_VAR: value}) == pytest.approx(expected)


@pytest.mark.parametrize("value", ["", "0", "-1", "always"])
def test_an_unusable_pan_setting_just_stays_off(value):
    assert pan_log_seconds({PAN_LOG_ENV_VAR: value}) == 0.0


class _Tip:
    """The slice of the catheter entity the provider reads the tip through."""

    def __init__(self, *positions_world_m) -> None:
        # Trailing particle is the tip, matching positions_world_m's ordering.
        self.data = types.SimpleNamespace(positions_world_m=np.asarray(positions_world_m, dtype=np.float64))


def _orbit_at_zero():
    class Orbit:
        angle_rad = np.zeros(1, dtype=np.float32)

    return Orbit()


def test_without_a_tip_source_the_isocenter_stays_on_the_volume_centre(tmp_path) -> None:
    """The projection tests were all written against a fixed isocenter."""
    patient = _patient_volume(tmp_path)
    provider = ReferenceProjectionCArmStateProvider(patient.twin, _orbit_at_zero(), detector_size_m=(0.6144, 0.6144))

    state = provider.snapshot(1)

    midpoint = 0.5 * (state.source_world_m[0] + state.detector_center_world_m[0])
    np.testing.assert_allclose(midpoint, patient.volume_mm_to_world(patient.center_xyz_mm), atol=1e-9)


def test_the_isocenter_follows_the_tip_along_the_head_foot_axis(tmp_path) -> None:
    """The route runs 510 mm head-foot through a 307 mm field, so without this
    roughly 40% of every episode pairs an action with an image that does not
    contain the tip."""
    patient = _patient_volume(tmp_path)
    centre = patient.volume_mm_to_world(patient.center_xyz_mm)
    # The fixture's world_from_patient_m is the identity, so +z is superior.
    far_superior = centre + np.array([0.0, 0.0, 0.5])
    provider = ReferenceProjectionCArmStateProvider(
        patient.twin,
        _orbit_at_zero(),
        detector_size_m=(0.6144, 0.6144),
        tip_source=_Tip([centre, far_superior]),
    )

    state = provider.snapshot(1)

    midpoint = 0.5 * (state.source_world_m[0] + state.detector_center_world_m[0])
    moved = midpoint - centre
    assert abs(float(moved[2])) > 0.0
    # A table pans along the body, not across it.
    np.testing.assert_allclose(moved[:2], [0.0, 0.0], atol=1e-9)


def test_panning_does_not_disturb_the_beam_direction(tmp_path) -> None:
    """Otherwise following the tip would quietly re-aim the named views, which
    is the bug the anatomical basis was introduced to fix."""
    patient = _patient_volume(tmp_path)
    centre = patient.volume_mm_to_world(patient.center_xyz_mm)
    fixed = ReferenceProjectionCArmStateProvider(patient.twin, _orbit_at_zero(), detector_size_m=(0.6144, 0.6144))
    following = ReferenceProjectionCArmStateProvider(
        patient.twin,
        _orbit_at_zero(),
        detector_size_m=(0.6144, 0.6144),
        tip_source=_Tip([centre, centre + np.array([0.0, 0.0, 0.5])]),
    )

    def beam(provider):
        state = provider.snapshot(1)
        axis = state.detector_center_world_m[0] - state.source_world_m[0]
        return axis / np.linalg.norm(axis)

    np.testing.assert_allclose(beam(following), beam(fixed), atol=1e-9)


def test_a_positive_orbit_angle_is_lao_and_a_negative_one_is_rao(tmp_path) -> None:
    """The presets name a side, so the sign has to put the detector on it.

    ``2 LAO-45`` passes a positive angle and ``4 RAO-30`` a negative one, so a
    flipped sign would silently swap every oblique for its mirror image.
    """
    patient = _patient_volume(tmp_path)
    left = np.array([1.0, 0.0, 0.0])

    class Orbit:
        angle_rad = np.zeros(1, dtype=np.float32)

    orbit = Orbit()
    provider = ReferenceProjectionCArmStateProvider(patient.twin, orbit, detector_size_m=(0.6, 0.6))
    isocenter = patient.volume_mm_to_world(patient.center_xyz_mm)

    orbit.angle_rad[:] = np.deg2rad(45.0)
    lao = provider.snapshot(1).detector_center_world_m[0] - isocenter
    orbit.angle_rad[:] = np.deg2rad(-30.0)
    rao = provider.snapshot(1).detector_center_world_m[0] - isocenter

    assert float(np.dot(lao, left)) > 0.0, "a positive angle must carry the detector to the patient's left"
    assert float(np.dot(rao, left)) < 0.0, "a negative angle must carry the detector to the patient's right"


def test_patient_volume_preserves_physical_coordinates(tmp_path) -> None:
    patient = _patient_volume(tmp_path)

    np.testing.assert_allclose(patient.center_xyz_mm, [2.0, 4.0, 6.0])
    np.testing.assert_allclose(patient.volume_mm_to_world([[1.0, 2.0, 3.0]]), [[0.001, 0.002, 0.003]])
    np.testing.assert_allclose(patient.world_to_volume_mm([[0.001, 0.002, 0.003]]), [[1.0, 2.0, 3.0]])


def test_projection_geometry_matches_scene_source_and_detector(tmp_path) -> None:
    patient = _patient_volume(tmp_path)
    projection = solve_projection_geometry(patient, _carm(patient), width=64, height=64)

    assert np.isclose(projection.source_to_detector_mm, 200.0)
    assert np.isclose(projection.source_to_isocenter_mm, 100.0)
    assert np.isclose(projection.pixel_spacing_mm, 1.0)
    np.testing.assert_allclose(projection.rotation_zxy_rad, [0.0, 0.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(projection.translation_xyz_mm, [0.0, 0.0, 0.0], atol=1e-7)


def test_reference_viewport_detector_geometry_matches_320_at_half_mm(tmp_path) -> None:
    patient = _patient_volume(tmp_path)
    center = patient.volume_mm_to_world(patient.center_xyz_mm)
    carm = CArmState(
        source_world_m=np.asarray([center + [0.0, 0.0, -0.510]]),
        detector_center_world_m=np.asarray([center + [0.0, 0.0, 0.510]]),
        detector_x_axis_world=np.asarray([[1.0, 0.0, 0.0]]),
        detector_size_m=(0.160, 0.160),
    )

    projection = solve_projection_geometry(patient, carm, width=320, height=320)

    assert np.isclose(projection.source_to_detector_mm, 1020.0)
    assert np.isclose(projection.source_to_isocenter_mm, 510.0)
    assert np.isclose(projection.pixel_spacing_mm, 0.5)
    np.testing.assert_allclose(projection.translation_xyz_mm, [0.0, 0.0, 0.0], atol=1e-7)


def test_requested_reference_viewport_geometry_matches_1024_at_point_six_mm(tmp_path) -> None:
    patient = _patient_volume(tmp_path)
    center = patient.volume_mm_to_world(patient.center_xyz_mm)
    carm = CArmState(
        source_world_m=np.asarray([center + [0.0, 0.0, -0.510]]),
        detector_center_world_m=np.asarray([center + [0.0, 0.0, 0.510]]),
        detector_x_axis_world=np.asarray([[1.0, 0.0, 0.0]]),
        detector_size_m=(0.6144, 0.6144),
    )

    projection = solve_projection_geometry(patient, carm, width=1024, height=1024)

    assert np.isclose(projection.source_to_detector_mm, 1020.0)
    assert np.isclose(projection.source_to_isocenter_mm, 510.0)
    assert np.isclose(projection.pixel_spacing_mm, 0.6)


def test_slang_adapter_builds_dsa_volume_and_cinematic_frame(tmp_path, monkeypatch) -> None:
    from xray_simulator.rendering import diffdrr_slang_renderer

    captured = {"volumes": [], "configs": []}

    class FakeRenderer:
        def __init__(self, volume, spacing, origin_xyz_mm=(0.0, 0.0, 0.0), cfg=None, voxel_to_world_mm=None):
            del spacing, origin_xyz_mm
            captured["volumes"].append(np.asarray(volume).copy())
            captured["configs"].append(cfg)

        def render(self, rotation, translation):
            del rotation, translation
            return np.linspace(0.05, 0.8, 64 * 64, dtype=np.float32).reshape(64, 64)

    monkeypatch.setattr(diffdrr_slang_renderer, "SlangDiffDRRRenderer", FakeRenderer)
    patient = _patient_volume(tmp_path, with_vessel_mask=True)
    carm = _carm(patient)
    renderer = SlangFluoroscopyRenderer(
        patient,
        carm,
        width=64,
        height=64,
        step_mm=1.0,
        device_type="vulkan",
        dsa=True,
        dsa_boost=6.0,
        visual_style="cinematic",
    )

    output = renderer.render(CatheterState.empty(1), carm)

    assert len(captured["configs"]) == 2
    assert all(config.normalize is False and config.invert is False for config in captured["configs"])
    assert np.isclose(captured["volumes"][1][:, 1:3, 1:3], 0.06).all()
    assert output["rgb"].shape == (1, 64, 64, 3)
    assert output["dsa"].shape == (1, 64, 64, 3)
    assert output["dsa_guidance"].shape == (1, 64, 64, 3)


def test_slang_adapter_renders_fluoro_polarity_on_a_frame_independent_window(tmp_path, monkeypatch) -> None:
    """Dense anatomy reads dark, and a dense object entering the view leaves the rest alone."""
    from xray_simulator.rendering import diffdrr_slang_renderer

    first_frame = np.full((64, 64), 0.6, dtype=np.float32)
    first_frame[:, 8:16] = 0.02
    second_frame = first_frame.copy()
    second_frame[40:48, 40:48] = 0.001
    frames = iter((first_frame, second_frame))

    class FakeRenderer:
        def __init__(self, volume, spacing, origin_xyz_mm=(0.0, 0.0, 0.0), cfg=None, voxel_to_world_mm=None):
            del volume, spacing, origin_xyz_mm, cfg

        def render(self, rotation, translation):
            del rotation, translation
            return next(frames)

    monkeypatch.setattr(diffdrr_slang_renderer, "SlangDiffDRRRenderer", FakeRenderer)
    patient = _patient_volume(tmp_path)
    carm = _carm(patient)
    renderer = SlangFluoroscopyRenderer(patient, carm, width=64, height=64, step_mm=1.0, device_type="vulkan")

    shift = np.asarray([[0.001, 0.0, 0.0]])
    moved = CArmState(
        source_world_m=carm.source_world_m + shift,
        detector_center_world_m=carm.detector_center_world_m + shift,
        detector_x_axis_world=carm.detector_x_axis_world,
        detector_size_m=carm.detector_size_m,
    )

    first_rgb = renderer.render(CatheterState.empty(1), carm)["rgb"][0]
    second_rgb = renderer.render(CatheterState.empty(1), moved)["rgb"][0]

    assert first_rgb[0, 12, 0] < first_rgb[0, 40, 0]
    assert second_rgb[32, 32, 0] == first_rgb[32, 32, 0]
    assert second_rgb[44, 44, 0] < second_rgb[32, 32, 0]


def test_switching_to_xray_inverts_the_greys_and_keeps_the_calibrated_window(tmp_path, monkeypatch) -> None:
    """The radiograph look reuses the fitted window, so only the polarity changes."""
    from xray_simulator.rendering import diffdrr_slang_renderer

    frame = np.full((64, 64), 0.6, dtype=np.float32)
    frame[:, 8:16] = 0.02

    class FakeRenderer:
        def __init__(self, volume, spacing, origin_xyz_mm=(0.0, 0.0, 0.0), cfg=None, voxel_to_world_mm=None):
            del volume, spacing, origin_xyz_mm, cfg

        def render(self, rotation, translation):
            del rotation, translation
            return frame

    monkeypatch.setattr(diffdrr_slang_renderer, "SlangDiffDRRRenderer", FakeRenderer)
    patient = _patient_volume(tmp_path)
    carm = _carm(patient)
    renderer = SlangFluoroscopyRenderer(patient, carm, width=64, height=64, step_mm=1.0, device_type="vulkan")

    fluoro_rgb = renderer.render(CatheterState.empty(1), carm)["rgb"][0]
    calibrated_window = renderer._display.log_window  # noqa: SLF001
    assert renderer.display_polarity == "fluoro"

    assert renderer.set_display_appearance("xray") == "diagnostic"
    xray_rgb = renderer.render(CatheterState.empty(1), carm)["rgb"][0]

    # A named preset carries its own generic window; taking it would have replaced this one.
    assert renderer._display.log_window == calibrated_window  # noqa: SLF001
    # Dense anatomy read dark under fluoro and reads bright as a radiograph.
    assert fluoro_rgb[0, 12, 0] < fluoro_rgb[0, 40, 0]
    assert xray_rgb[0, 12, 0] > xray_rgb[0, 40, 0]

    assert renderer.set_display_appearance("fluoro") == "fluoro"
    assert renderer.display_polarity == "fluoro"


def test_an_unknown_appearance_is_rejected(tmp_path, monkeypatch) -> None:
    from xray_simulator.rendering import diffdrr_slang_renderer

    class FakeRenderer:
        def __init__(self, volume, spacing, origin_xyz_mm=(0.0, 0.0, 0.0), cfg=None, voxel_to_world_mm=None):
            del volume, spacing, origin_xyz_mm, cfg

        def render(self, rotation, translation):
            del rotation, translation
            return np.full((64, 64), 0.5, dtype=np.float32)

    monkeypatch.setattr(diffdrr_slang_renderer, "SlangDiffDRRRenderer", FakeRenderer)
    patient = _patient_volume(tmp_path)
    carm = _carm(patient)
    renderer = SlangFluoroscopyRenderer(patient, carm, width=64, height=64, step_mm=1.0, device_type="vulkan")

    with pytest.raises(ValueError):
        renderer.set_display_appearance("ultrasound")


def _window_renderer(tmp_path, monkeypatch) -> SlangFluoroscopyRenderer:
    from xray_simulator.rendering import diffdrr_slang_renderer

    frame = np.full((64, 64), 0.6, dtype=np.float32)
    frame[:, 8:16] = 0.02

    class FakeRenderer:
        def __init__(self, volume, spacing, origin_xyz_mm=(0.0, 0.0, 0.0), cfg=None, voxel_to_world_mm=None):
            del volume, spacing, origin_xyz_mm, cfg

        def render(self, rotation, translation):
            del rotation, translation
            return frame

    monkeypatch.setattr(diffdrr_slang_renderer, "SlangDiffDRRRenderer", FakeRenderer)
    patient = _patient_volume(tmp_path)
    carm = _carm(patient)
    return SlangFluoroscopyRenderer(patient, carm, width=64, height=64, step_mm=1.0, device_type="vulkan")


def test_window_width_narrows_around_the_calibrated_centre(tmp_path, monkeypatch) -> None:
    """Halving the width keeps the midpoint and doubles contrast."""
    renderer = _window_renderer(tmp_path, monkeypatch)
    renderer.render(CatheterState.empty(1), _carm(renderer._patient))  # noqa: SLF001
    low, high = renderer.display_window
    centre = 0.5 * (low + high)

    assert renderer.set_display_control("window_width", 0.5) == 0.5
    narrow_low, narrow_high = renderer.display_window

    assert narrow_high - narrow_low == pytest.approx(0.5 * (high - low))
    assert 0.5 * (narrow_low + narrow_high) == pytest.approx(centre)


def test_window_level_shifts_without_changing_width(tmp_path, monkeypatch) -> None:
    renderer = _window_renderer(tmp_path, monkeypatch)
    renderer.render(CatheterState.empty(1), _carm(renderer._patient))  # noqa: SLF001
    low, high = renderer.display_window
    width = high - low

    renderer.set_display_control("window_level", 0.5)
    shifted_low, shifted_high = renderer.display_window

    assert shifted_high - shifted_low == pytest.approx(width)
    assert shifted_low > low


def test_window_stays_a_valid_line_integral_interval(tmp_path, monkeypatch) -> None:
    """A negative shift cannot push the window below zero, which DisplaySettings rejects."""
    renderer = _window_renderer(tmp_path, monkeypatch)
    renderer.render(CatheterState.empty(1), _carm(renderer._patient))  # noqa: SLF001
    _low, high = renderer.display_window

    renderer.set_display_control("window_level", -1.0)
    shifted_low, shifted_high = renderer.display_window

    assert shifted_low >= 0.0
    assert shifted_low < shifted_high
    # The width survives the clamp rather than collapsing against zero.
    assert shifted_high - shifted_low == pytest.approx(high - _low)


def test_display_controls_are_bounded_and_named(tmp_path, monkeypatch) -> None:
    renderer = _window_renderer(tmp_path, monkeypatch)

    assert renderer.set_display_control("window_width", 99.0) == 4.0
    assert renderer.set_display_control("window_level", -99.0) == -1.0
    with pytest.raises(ValueError, match="unknown display control"):
        renderer.set_display_control("window_depth", 1.0)


def test_recalibrating_refits_the_window_and_clears_adjustments(tmp_path, monkeypatch) -> None:
    renderer = _window_renderer(tmp_path, monkeypatch)
    carm = _carm(renderer._patient)  # noqa: SLF001
    renderer.render(CatheterState.empty(1), carm)
    fitted = renderer.display_window
    renderer.set_display_control("window_width", 0.3)
    assert renderer.display_window != fitted

    renderer.recalibrate_display()
    renderer.render(CatheterState.empty(1), carm)

    assert renderer.display_window == fitted


def _shaft_catheter(patient: PatientVolume) -> CatheterState:
    """A 20 mm shaft lying across the beam through the isocenter."""
    center = patient.volume_mm_to_world(patient.center_xyz_mm)
    return CatheterState(
        positions_world_m=np.asarray([[center + [-0.01, 0.0, 0.0], center + [0.01, 0.0, 0.0]]]),
        valid_nodes=np.asarray([2]),
    )


def _renderer_with(patient: PatientVolume, carm: CArmState, **kwargs) -> SlangFluoroscopyRenderer:
    return SlangFluoroscopyRenderer(patient, carm, width=64, height=64, step_mm=1.0, device_type="vulkan", **kwargs)


def _host(output: dict) -> dict[str, np.ndarray]:
    return {name: values.cpu().numpy() for name, values in output.items()}


def _shaft_row(attenuation: np.ndarray, column: int = 20) -> int:
    """Row carrying the most attenuation near the middle of the frame, where the shaft projects.

    Local rather than global: the synthetic backgrounds used here are ramps whose bright end would
    otherwise win.
    """
    return int(np.argmax(attenuation[0, 28:36, column, 0])) + 28


def _ramp_renderer_class(monkeypatch):
    """Patch the upstream renderer with a fixed background so the catheter is the only variable."""
    from xray_simulator.rendering import diffdrr_slang_renderer

    class FakeRenderer:
        def __init__(self, volume, spacing, origin_xyz_mm=(0.0, 0.0, 0.0), cfg=None, voxel_to_world_mm=None):
            del volume, spacing, origin_xyz_mm, cfg

        def render(self, rotation, translation):
            del rotation, translation
            return np.linspace(0.3, 0.7, 64 * 64, dtype=np.float32).reshape(64, 64)

    monkeypatch.setattr(diffdrr_slang_renderer, "SlangDiffDRRRenderer", FakeRenderer)


def test_a_composited_catheter_attenuates_the_beam_instead_of_being_painted_on(tmp_path, monkeypatch) -> None:
    """Compositing puts the instrument in the beam; painting only reached the finished picture."""
    _ramp_renderer_class(monkeypatch)
    patient = _patient_volume(tmp_path)
    carm = _carm(patient)
    catheter = _shaft_catheter(patient)

    composited = _host(_renderer_with(patient, carm).render(catheter, carm))
    annotated = _host(_renderer_with(patient, carm, catheter_attenuation=False).render(catheter, carm))

    shaft_row = _shaft_row(composited["attenuation"])
    assert shaft_row in (31, 32)
    assert composited["attenuation"][0, shaft_row, 20, 0] > composited["attenuation"][0, 35, 20, 0] + 0.1
    assert composited["rgb"][0, shaft_row, 20, 0] < composited["rgb"][0, 35, 20, 0]

    # Painting leaves a flat fill and never reaches the channel a policy reads.
    assert np.count_nonzero(np.all(annotated["rgb"][0] == 12, axis=-1)) > 0
    assert not np.any(np.all(composited["rgb"][0] == 12, axis=-1))
    assert _shaft_row(annotated["attenuation"]) not in (31, 32)


def test_a_composited_catheter_reaches_the_contrast_run_too(tmp_path, monkeypatch) -> None:
    """The instrument sits in front of both volumes, so one solve has to serve both projections."""
    _ramp_renderer_class(monkeypatch)
    patient = _patient_volume(tmp_path, with_vessel_mask=True)
    carm = _carm(patient)
    catheter = _shaft_catheter(patient)

    output = _host(_renderer_with(patient, carm, dsa=True).render(catheter, carm))

    assert output["dsa"][0, 32, 20, 0] < output["dsa"][0, 40, 20, 0]
    assert not np.any(np.all(output["dsa"][0] == 12, axis=-1))


def test_a_radiopaque_tip_reads_darker_than_the_shaft_behind_it(tmp_path, monkeypatch) -> None:
    _ramp_renderer_class(monkeypatch)
    patient = _patient_volume(tmp_path)
    carm = _carm(patient)
    center = patient.volume_mm_to_world(patient.center_xyz_mm)
    nodes = center + np.stack((np.linspace(-0.01, 0.01, 21), np.zeros(21), np.zeros(21)), axis=-1)
    catheter = CatheterState(positions_world_m=nodes[None, ...], valid_nodes=np.asarray([21]))

    attenuation = _host(_renderer_with(patient, carm).render(catheter, carm))["attenuation"][0, ..., 0]

    tip_column = int(np.argmax(attenuation[32]))
    assert attenuation[32, tip_column] > attenuation[32, 32] + 0.05


def test_slang_adapter_uses_upstream_renderer_and_composites_catheter(tmp_path, monkeypatch) -> None:
    from xray_simulator.rendering import diffdrr_slang_renderer

    calls = {}

    class FakeRenderer:
        def __init__(self, volume, spacing, origin_xyz_mm=(0.0, 0.0, 0.0), cfg=None, voxel_to_world_mm=None):
            calls["shape"] = volume.shape
            calls["spacing"] = spacing
            calls["origin"] = origin_xyz_mm
            calls["config"] = cfg

        def render(self, rotation, translation):
            calls.setdefault("poses", []).append((rotation, translation))
            offset = 0.05 * float(np.linalg.norm(rotation))
            return np.linspace(0.1 + offset, 0.8 + offset, 64 * 64, dtype=np.float32).reshape(64, 64)

    monkeypatch.setattr(diffdrr_slang_renderer, "SlangDiffDRRRenderer", FakeRenderer)
    patient = _patient_volume(tmp_path)
    carm = _carm(patient)
    center = patient.volume_mm_to_world(patient.center_xyz_mm)
    catheter = CatheterState(
        positions_world_m=np.asarray([[center + [-0.01, 0.0, 0.0], center + [0.01, 0.0, 0.0]]]),
        valid_nodes=np.asarray([2]),
    )

    renderer = SlangFluoroscopyRenderer(
        patient,
        carm,
        width=64,
        height=64,
        step_mm=1.0,
        device_type="vulkan",
    )
    output = _host(renderer.render(catheter, carm))

    angle = 0.35
    rotation_x = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(angle), -np.sin(angle)], [0.0, np.sin(angle), np.cos(angle)]])
    center = patient.volume_mm_to_world(patient.center_xyz_mm)
    orbit_carm = CArmState(
        source_world_m=np.asarray([center + rotation_x @ np.array([0.0, 0.0, -0.10])]),
        detector_center_world_m=np.asarray([center + rotation_x @ np.array([0.0, 0.0, 0.10])]),
        detector_x_axis_world=np.asarray([[1.0, 0.0, 0.0]]),
        detector_size_m=(0.064, 0.064),
    )
    orbit_output = _host(renderer.render(catheter, orbit_carm))

    assert calls["shape"] == (4, 4, 4)
    assert calls["spacing"] == (3.0, 2.0, 1.0)
    assert calls["config"].device_type == "vulkan"
    assert output["rgb"].shape == (1, 64, 64, 3)
    assert output["guidance"].shape == (1, 64, 64, 3)
    assert output["attenuation"].shape == (1, 64, 64, 1)
    assert _shaft_row(output["attenuation"]) in (31, 32)
    assert np.any(output["guidance"][0, ..., 1] > output["guidance"][0, ..., 0])
    assert not np.array_equal(output["guidance"], output["rgb"])
    assert len(calls["poses"]) == 2
    assert not np.allclose(calls["poses"][0][0], calls["poses"][1][0])
    assert not np.array_equal(output["attenuation"], orbit_output["attenuation"])


# Device-failure, shared-device and per-environment rendering checks (#278, #282;
# NVBugs 6952579, 6952597), ported onto schema-2 patient bundles.


def _renderer_raising(monkeypatch, error: Exception) -> None:
    from xray_simulator.rendering import diffdrr_slang_renderer

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(diffdrr_slang_renderer, "SlangDiffDRRRenderer", fail)


def test_a_cuda_device_failure_explains_nvrtc(tmp_path, monkeypatch) -> None:
    from i4h_arena.medical import slang_cuda

    monkeypatch.setattr(slang_cuda, "describe_cuda_nvrtc", lambda: "no libnvrtc.so was found")
    device_error = RuntimeError("Failed to create device!")
    _renderer_raising(monkeypatch, device_error)
    patient = _patient_volume(tmp_path)

    with pytest.raises(RuntimeError, match=r"CUDA device.*no libnvrtc\.so was found.*--fluoro-device vulkan") as caught:
        SlangFluoroscopyRenderer(patient, _carm(patient), width=64, height=64, step_mm=1.0, device_type="cuda")
    assert caught.value.__cause__ is device_error


@pytest.mark.parametrize(
    "device_type, message",
    [("cuda", "shader compilation failed"), ("vulkan", "Failed to create device!")],
)
def test_other_renderer_failures_pass_through_unchanged(tmp_path, monkeypatch, device_type, message) -> None:
    error = RuntimeError(message)
    _renderer_raising(monkeypatch, error)
    patient = _patient_volume(tmp_path)

    with pytest.raises(RuntimeError) as caught:
        SlangFluoroscopyRenderer(patient, _carm(patient), width=64, height=64, step_mm=1.0, device_type=device_type)
    assert caught.value is error


def test_a_working_cuda_device_is_never_refused(tmp_path, monkeypatch) -> None:
    from xray_simulator.rendering import diffdrr_slang_renderer

    from i4h_arena.medical import slang_cuda

    monkeypatch.setattr(slang_cuda, "find_cuda_nvrtc", lambda: None)
    started = []

    class FakeRenderer:
        def __init__(self, *args, **kwargs):
            started.append(kwargs["cfg"].device_type)

    monkeypatch.setattr(diffdrr_slang_renderer, "SlangDiffDRRRenderer", FakeRenderer)
    patient = _patient_volume(tmp_path)

    SlangFluoroscopyRenderer(patient, _carm(patient), width=64, height=64, step_mm=1.0, device_type="cuda")
    assert started == ["cuda"]


def _slang_like_renderer_class(monkeypatch, fail_on: int | None = None) -> list[object]:
    """Patch the upstream renderer with one built like it: ``__init__`` opens a device, then uploads.

    Returns the list of devices opened. ``fail_on`` makes that construction (1-based) raise
    slangpy's device error, as the second renderer did on the RLinf simulator GPU.
    """
    from xray_simulator.rendering import diffdrr_slang_renderer

    devices: list[object] = []
    constructed: list[int] = []

    class SlangLikeRenderer:
        def __init__(self, volume, spacing, origin_xyz_mm=(0.0, 0.0, 0.0), cfg=None, voxel_to_world_mm=None):
            constructed.append(1)
            if len(constructed) == fail_on:
                raise RuntimeError("Failed to create device!")
            self.volume = volume
            self.cfg = cfg
            self._init_slang()

        def _init_slang(self):
            self._device = object()
            devices.append(self._device)
            self._module, self._forward_fn, self._backward_fn, self._normalize_fn = (object() for _ in range(4))
            self._forward_batch_fn = object()
            self._batch_cache = None
            self._create_resources()

        def _create_resources(self):
            self.volume_texture = object()

        def render(self, rotation, translation):
            del rotation, translation
            return np.full((64, 64), 0.5, dtype=np.float32)

    monkeypatch.setattr(diffdrr_slang_renderer, "SlangDiffDRRRenderer", SlangLikeRenderer)
    return devices


def test_the_contrast_renderer_reuses_the_main_renderers_slang_device(tmp_path, monkeypatch) -> None:
    """A second Slang device failed on the RLinf simulator's GPU; one device per sensor avoids it."""
    devices = _slang_like_renderer_class(monkeypatch)
    patient = _patient_volume(tmp_path, with_vessel_mask=True)

    renderer = _renderer_with(patient, _carm(patient), dsa=True)

    main, dsa = renderer._renderer, renderer._dsa_renderer
    assert devices == [main._device]
    for name in slang_fluoroscopy._SHARED_SLANG_STATE:
        assert getattr(dsa, name) is getattr(main, name)
    assert dsa._batch_cache is None
    main._batch_cache = {"output": object()}
    assert dsa._batch_cache is None
    assert dsa.volume_texture is not main.volume_texture
    assert not np.array_equal(dsa.volume, main.volume)


@pytest.mark.parametrize("hardware_sampling", [None, False, True])
def test_hardware_sampling_reaches_both_volume_marches(tmp_path, monkeypatch, hardware_sampling) -> None:
    """The option is off unless asked for, and then the DRR and the DSA march both take it (NVBug 7202940)."""
    _slang_like_renderer_class(monkeypatch)
    patient = _patient_volume(tmp_path, with_vessel_mask=True)
    kwargs = {} if hardware_sampling is None else {"hardware_sampling": hardware_sampling}

    renderer = _renderer_with(patient, _carm(patient), dsa=True, **kwargs)

    expected = bool(hardware_sampling)
    assert renderer._renderer.cfg.hardware_sampling is expected
    assert renderer._dsa_renderer.cfg.hardware_sampling is expected


@pytest.mark.parametrize("hardware_sampling", [False, True])
def test_the_sensor_passes_hardware_sampling_to_its_renderer(monkeypatch, hardware_sampling) -> None:
    from i4h_arena.sensors import fluoroscopy

    built = []
    monkeypatch.setattr(fluoroscopy.PatientVolume, "load", staticmethod(lambda twin, hu_to_mu_preset=None: twin))
    monkeypatch.setattr(fluoroscopy, "SlangFluoroscopyRenderer", lambda patient, carm, **kwargs: built.append(kwargs))
    sensor = object.__new__(fluoroscopy.FluoroscopySensor)
    sensor._clear_callbacks = lambda: None
    sensor.cfg = fluoroscopy.FluoroscopySensorCfg(backend="slang", hardware_sampling=hardware_sampling)
    sensor._device = "cpu"

    sensor._slang_renderer(object(), None)

    assert built[0]["hardware_sampling"] is hardware_sampling
    assert fluoroscopy.FluoroscopySensorCfg().hardware_sampling is False


@pytest.mark.parametrize("name", ["endoluminal_navigation", "endoluminal_navigation_arm"])
def test_the_navigation_scenes_take_hardware_sampling_from_the_command_line(name) -> None:
    import argparse

    from i4h_arena.assets.fluoroscopy_catheter_navigation import make_assets
    from i4h_arena.scenes.base import load_scene

    parser = argparse.ArgumentParser()
    load_scene(name, types.SimpleNamespace(), register_assets=False).add_cli_args(parser)
    assert parser.parse_args(["--fluoro_hardware_sampling"]).fluoro_hardware_sampling is True
    assert parser.parse_args([]).fluoro_hardware_sampling is False

    def sensor(assets):
        return next(asset for asset in assets if asset.name == "fluoroscopy").get_object_cfg()[1]

    assert sensor(make_assets(fluoro_backend="slang")).hardware_sampling is False
    assert sensor(make_assets(fluoro_backend="slang", fluoro_hardware_sampling=True)).hardware_sampling is True
    with pytest.raises(ValueError, match="hardware sampling needs the Slang"):
        make_assets(fluoro_backend="synthetic", fluoro_hardware_sampling=True)


@pytest.mark.parametrize("name", ["endoluminal_navigation", "endoluminal_navigation_arm"])
def test_the_navigation_scenes_can_skip_the_dsa_march(name) -> None:
    import argparse

    from i4h_arena.assets.fluoroscopy_catheter_navigation import make_assets
    from i4h_arena.scenes.base import load_scene

    parser = argparse.ArgumentParser()
    load_scene(name, types.SimpleNamespace(), register_assets=False).add_cli_args(parser)
    assert parser.parse_args(["--no_fluoro_dsa"]).fluoro_dsa is False
    assert parser.parse_args([]).fluoro_dsa is True

    def sensor(assets):
        return next(asset for asset in assets if asset.name == "fluoroscopy").get_object_cfg()[1]

    assert sensor(make_assets(fluoro_backend="slang")).dsa is True
    assert sensor(make_assets(fluoro_backend="slang", fluoro_dsa=False)).dsa is False
    assert sensor(make_assets(fluoro_backend="synthetic")).dsa is False


@pytest.mark.parametrize("name", ["endoluminal_navigation", "endoluminal_navigation_arm"])
def test_the_navigation_scenes_can_skip_the_guidance_strokes(name) -> None:
    import argparse

    from i4h_arena.assets.fluoroscopy_catheter_navigation import make_assets
    from i4h_arena.scenes.base import load_scene

    parser = argparse.ArgumentParser()
    load_scene(name, types.SimpleNamespace(), register_assets=False).add_cli_args(parser)
    assert parser.parse_args(["--no_fluoro_guidance"]).fluoro_guidance is False
    assert parser.parse_args([]).fluoro_guidance is True

    def sensor(assets):
        return next(asset for asset in assets if asset.name == "fluoroscopy").get_object_cfg()[1]

    assert sensor(make_assets(fluoro_backend="slang")).guidance is True
    assert sensor(make_assets(fluoro_backend="slang", fluoro_guidance=False)).guidance is False


@pytest.mark.parametrize("annotate", [False, True])
def test_guidance_off_leaves_the_rgb_overlay_and_draws_no_guidance(annotate) -> None:
    import torch

    def layers(guidance):
        renderer = object.__new__(SlangFluoroscopyRenderer)
        renderer._guidance = guidance
        renderer._project_catheter = lambda points, projection: (
            np.repeat(np.linspace(4.0, 28.0, len(points))[:, None], 2, axis=1),
            np.ones(len(points), dtype=bool),
        )
        catheter = CatheterState(positions_world_m=np.zeros((2, 8, 3)), valid_nodes=np.asarray([8, 8]))
        return renderer._overlay_layers(
            catheter, [None, None], annotate=annotate, shape=(2, 32, 32), device=torch.device("cpu")
        )

    drawn, skipped = layers(True), layers(False)
    assert drawn is not None and bool(drawn[0].any())
    if not annotate:
        assert skipped is None
        return
    assert torch.equal(skipped[1], drawn[1])
    assert torch.equal(skipped[0], skipped[1])
    assert not torch.equal(drawn[0], drawn[1])


def test_the_shared_state_is_what_upstream_init_slang_creates() -> None:
    """Fails when an xray_simulator pin changes what the device setup creates, before rendering breaks."""
    import inspect
    import re

    from xray_simulator.rendering.diffdrr_slang_renderer import SlangDiffDRRRenderer

    source = inspect.getsource(SlangDiffDRRRenderer._init_slang)
    assigned = tuple(dict.fromkeys(re.findall(r"^\s*self\.(\w+)\s*=", source, re.MULTILINE)))
    assert set(assigned) == {*slang_fluoroscopy._SHARED_SLANG_STATE, "_batch_cache"}
    assert "self._create_resources()" in source


def test_a_contrast_renderer_device_failure_explains_nvrtc_too(tmp_path, monkeypatch) -> None:
    from i4h_arena.medical import slang_cuda

    monkeypatch.setattr(slang_cuda, "describe_cuda_nvrtc", lambda: "no libnvrtc.so was found")
    _slang_like_renderer_class(monkeypatch, fail_on=2)
    patient = _patient_volume(tmp_path, with_vessel_mask=True)

    with pytest.raises(RuntimeError, match=r"Slang could not create a CUDA device.*--fluoro-device vulkan"):
        SlangFluoroscopyRenderer(
            patient, _carm(patient), width=64, height=64, step_mm=1.0, device_type="cuda", dsa=True
        )


class _CudaContextRecorder:
    """Stands in for the simulation GPU's CUDA context: records the devices it is made current for."""

    def __init__(self) -> None:
        self.entered: list[str] = []
        self.current: str | None = None

    def __call__(self, device):
        recorder = self

        class Scope:
            def __enter__(self):
                recorder.entered.append(str(device))
                recorder.current = str(device)

            def __exit__(self, *exc):
                recorder.current = None
                return False

        return Scope()


def _context_recording_slang(monkeypatch, recorder: _CudaContextRecorder) -> dict:
    """A slangpy whose create_device records its arguments, and a renderer that calls it as upstream does."""
    import sys

    from xray_simulator.rendering import diffdrr_slang_renderer

    seen: dict = {"create_device": [], "dispatch_context": []}
    fake_slangpy = types.ModuleType("slangpy")

    def create_device(device_type, **kwargs):
        seen["create_device"].append((device_type, kwargs, recorder.current))
        return object()

    fake_slangpy.create_device = create_device
    monkeypatch.setitem(sys.modules, "slangpy", fake_slangpy)

    class UpstreamLikeRenderer:
        def __init__(self, volume, spacing, origin_xyz_mm=(0.0, 0.0, 0.0), cfg=None, voxel_to_world_mm=None):
            self._cfg = cfg
            self._init_slang()

        def _init_slang(self):
            import slangpy

            # xray_simulator's own call: the device type only (diffdrr_slang_renderer.py _init_slang).
            self._device = slangpy.create_device(self._cfg.device_type)
            self._module, self._forward_fn, self._backward_fn, self._normalize_fn = (object() for _ in range(4))
            self._forward_batch_fn = object()
            self._batch_cache = None
            self._create_resources()

        def _create_resources(self):
            pass

        def render(self, rotation, translation):
            del rotation, translation
            seen["dispatch_context"].append(recorder.current)
            return np.full((64, 64), 0.5, dtype=np.float32)

    monkeypatch.setattr(diffdrr_slang_renderer, "SlangDiffDRRRenderer", UpstreamLikeRenderer)
    monkeypatch.setattr(slang_fluoroscopy, "_simulation_cuda_context", recorder)
    monkeypatch.setattr(slang_fluoroscopy, "_cuda_context_handles", lambda device: [f"handles of {device}"])
    return seen


def test_a_cuda_renderer_is_built_on_the_simulation_gpus_context(tmp_path, monkeypatch) -> None:
    """--device cuda:1 aborted at the first CUDA frame: Slang had opened its own context (NVBug 7106509)."""
    recorder = _CudaContextRecorder()
    seen = _context_recording_slang(monkeypatch, recorder)
    patient = _patient_volume(tmp_path, with_vessel_mask=True)

    renderer = SlangFluoroscopyRenderer(
        patient,
        _carm(patient),
        width=64,
        height=64,
        step_mm=1.0,
        device_type="cuda",
        dsa=True,
        catheter_attenuation=False,
        catheter_device="cuda:1",
    )

    # One device for both renderers, created on the simulation GPU's context while it is current.
    assert seen["create_device"] == [("cuda", {"existing_device_handles": ["handles of cuda:1"]}, "cuda:1")]
    assert renderer._dsa_renderer._device is renderer._renderer._device
    # The patch is undone once the device exists.
    import slangpy

    assert slangpy.create_device.__name__ == "create_device"

    # Every dispatch runs with that context current. The frames are kept on the host here
    # because the test has no GPU; the context the renderer asks for is what is checked.
    renderer._device = __import__("torch").device("cpu")
    renderer._render_volume(renderer._renderer, [renderer._projection])
    assert seen["dispatch_context"] == ["cpu"]
    assert recorder.entered[-1] == "cpu"


@pytest.mark.parametrize(
    ("device_type", "catheter_device"),
    [("vulkan", "cuda:1"), ("cuda", None), ("cuda", "cpu")],
)
def test_the_slang_device_is_left_alone_off_a_cuda_simulation(
    tmp_path, monkeypatch, device_type, catheter_device
) -> None:
    """Vulkan, or a simulation without a CUDA device, keeps xray_simulator's own device setup."""
    recorder = _CudaContextRecorder()
    seen = _context_recording_slang(monkeypatch, recorder)
    patient = _patient_volume(tmp_path)

    renderer = SlangFluoroscopyRenderer(
        patient,
        _carm(patient),
        width=64,
        height=64,
        step_mm=1.0,
        device_type=device_type,
        catheter_attenuation=False,
        catheter_device=catheter_device,
    )
    renderer._device = __import__("torch").device("cpu")
    renderer._render_volume(renderer._renderer, [renderer._projection])

    assert seen["create_device"] == [(device_type, {}, "cpu" if device_type == "cuda" else None)]
    assert seen["dispatch_context"] == ["cpu" if device_type == "cuda" else None]


def _pose_dependent_renderer_class(monkeypatch, poses: list) -> None:
    from xray_simulator.rendering import diffdrr_slang_renderer

    class FakeRenderer:
        def __init__(self, volume, spacing, origin_xyz_mm=(0.0, 0.0, 0.0), cfg=None, voxel_to_world_mm=None):
            del volume, spacing, origin_xyz_mm, cfg

        def render(self, rotation, translation):
            poses.append(tuple(rotation))
            offset = 0.05 * float(np.linalg.norm(rotation))
            return np.linspace(0.1 + offset, 0.8 + offset, 64 * 64, dtype=np.float32).reshape(64, 64)

    monkeypatch.setattr(diffdrr_slang_renderer, "SlangDiffDRRRenderer", FakeRenderer)


def test_each_environment_is_rendered_from_its_own_carm_and_catheter(tmp_path, monkeypatch) -> None:
    """Parallel RL environments each get their own frame instead of a refusal or a copy of env 0."""
    poses: list = []
    _pose_dependent_renderer_class(monkeypatch, poses)
    patient = _patient_volume(tmp_path)
    center = patient.volume_mm_to_world(patient.center_xyz_mm)
    angle = 0.35
    rotation_x = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(angle), -np.sin(angle)], [0.0, np.sin(angle), np.cos(angle)]])
    ap = _carm(patient)
    oblique = CArmState(
        source_world_m=np.asarray([center + rotation_x @ np.array([0.0, 0.0, -0.10])]),
        detector_center_world_m=np.asarray([center + rotation_x @ np.array([0.0, 0.0, 0.10])]),
        detector_x_axis_world=np.asarray([[1.0, 0.0, 0.0]]),
        detector_size_m=(0.064, 0.064),
    )
    both = CArmState(
        source_world_m=np.concatenate((ap.source_world_m, oblique.source_world_m)),
        detector_center_world_m=np.concatenate((ap.detector_center_world_m, oblique.detector_center_world_m)),
        detector_x_axis_world=np.concatenate((ap.detector_x_axis_world, oblique.detector_x_axis_world)),
        detector_size_m=ap.detector_size_m,
    )
    shaft = _shaft_catheter(patient).positions_world_m[0]
    shifted = shaft + np.array([0.0, 0.008, 0.0], dtype=np.float32)
    catheters = CatheterState(positions_world_m=np.stack((shaft, shifted)), valid_nodes=np.asarray([2, 2]))

    output = _host(_renderer_with(patient, ap).render(catheters, both))

    for name in ("rgb", "guidance", "dsa", "dsa_guidance", "attenuation"):
        assert output[name].shape[0] == 2
    assert len(poses) == 2
    assert not np.allclose(poses[0], poses[1])
    for env_index, (carm, nodes) in enumerate(((ap, shaft), (oblique, shifted))):
        alone = _host(
            _renderer_with(patient, ap).render(
                CatheterState(positions_world_m=nodes[None, ...], valid_nodes=np.asarray([2])), carm
            )
        )
        np.testing.assert_allclose(output["attenuation"][env_index], alone["attenuation"][0])


def test_a_batching_renderer_poses_every_environment_in_one_call(tmp_path, monkeypatch) -> None:
    """With ``render_batch`` upstream the frame costs one dispatch per volume, not one per environment."""
    import torch
    from xray_simulator.rendering import diffdrr_slang_renderer

    single_poses: list = []
    batches: list = []

    class BatchingRenderer:
        def __init__(self, volume, spacing, origin_xyz_mm=(0.0, 0.0, 0.0), cfg=None, voxel_to_world_mm=None):
            del volume, spacing, origin_xyz_mm, cfg

        def render(self, rotation, translation):
            single_poses.append(tuple(rotation))
            offset = 0.05 * float(np.linalg.norm(rotation))
            return np.linspace(0.1 + offset, 0.8 + offset, 64 * 64, dtype=np.float32).reshape(64, 64)

        def render_batch(self, rotations, translations, *, as_torch=False):
            assert as_torch
            batches.append(rotations.shape)
            return torch.from_numpy(np.stack([self.render(r, t) for r, t in zip(rotations, translations, strict=True)]))

    monkeypatch.setattr(diffdrr_slang_renderer, "SlangDiffDRRRenderer", BatchingRenderer)
    patient = _patient_volume(tmp_path)
    carm = _carm(patient)
    two = CArmState(
        source_world_m=np.repeat(carm.source_world_m, 2, axis=0),
        detector_center_world_m=np.repeat(carm.detector_center_world_m, 2, axis=0),
        detector_x_axis_world=np.repeat(carm.detector_x_axis_world, 2, axis=0),
        detector_size_m=carm.detector_size_m,
    )
    shaft = _shaft_catheter(patient).positions_world_m[0]

    output = _renderer_with(patient, carm, dsa=False).render(
        CatheterState(positions_world_m=np.stack((shaft, shaft)), valid_nodes=np.asarray([2, 2])), two
    )

    assert batches == [(2, 3)]
    assert len(single_poses) == 2  # the fake's own loop, called from render_batch
    torch.testing.assert_close(output["attenuation"][0], output["attenuation"][1])


def test_a_static_carm_marches_the_anatomy_once(tmp_path, monkeypatch) -> None:
    """The volumes are fixed when the renderers are built: a frame posed like the last reuses its march."""
    import torch
    from xray_simulator.rendering import diffdrr_slang_renderer

    batches: list = []

    class BatchingRenderer:
        def __init__(self, volume, spacing, origin_xyz_mm=(0.0, 0.0, 0.0), cfg=None, voxel_to_world_mm=None):
            del volume, spacing, origin_xyz_mm, cfg

        def render(self, rotation, translation):
            offset = 0.05 * float(np.linalg.norm(rotation))
            return np.linspace(0.1 + offset, 0.8 + offset, 64 * 64, dtype=np.float32).reshape(64, 64)

        def render_batch(self, rotations, translations, *, as_torch=False):
            batches.append(rotations.copy())
            return torch.from_numpy(np.stack([self.render(r, t) for r, t in zip(rotations, translations, strict=True)]))

    monkeypatch.setattr(diffdrr_slang_renderer, "SlangDiffDRRRenderer", BatchingRenderer)
    patient = _patient_volume(tmp_path)
    ap = _carm(patient)
    center = patient.volume_mm_to_world(patient.center_xyz_mm)
    angle = 0.35
    rotation_x = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(angle), -np.sin(angle)], [0.0, np.sin(angle), np.cos(angle)]])
    oblique = CArmState(
        source_world_m=np.asarray([center + rotation_x @ np.array([0.0, 0.0, -0.10])]),
        detector_center_world_m=np.asarray([center + rotation_x @ np.array([0.0, 0.0, 0.10])]),
        detector_x_axis_world=np.asarray([[1.0, 0.0, 0.0]]),
        detector_size_m=(0.064, 0.064),
    )
    renderer = _renderer_with(patient, ap, dsa=False)
    catheter = _shaft_catheter(patient)

    first = renderer.render(catheter, ap)
    marched = len(batches)
    second = renderer.render(catheter, ap)
    assert len(batches) == marched
    torch.testing.assert_close(second["attenuation"], first["attenuation"])

    moved = renderer.render(catheter, oblique)
    assert len(batches) == marched + 1 and not np.allclose(batches[-1], batches[0])
    assert not torch.allclose(moved["attenuation"], first["attenuation"])
    renderer.render(catheter, ap)
    assert len(batches) == marched + 2


def _volume_renderer_class(monkeypatch, marches: list) -> None:
    """A fake upstream renderer whose frame depends on its volume and pose, so patients differ."""
    import torch
    from xray_simulator.rendering import diffdrr_slang_renderer

    class VolumeRenderer:
        def __init__(self, volume, spacing, origin_xyz_mm=(0.0, 0.0, 0.0), cfg=None, voxel_to_world_mm=None):
            del spacing, origin_xyz_mm, cfg, voxel_to_world_mm
            self.level = float(np.mean(volume))

        def render(self, rotation, translation):
            offset = 0.05 * float(np.linalg.norm(rotation)) + 0.001 * float(np.linalg.norm(translation)) + self.level
            return np.linspace(0.1 + offset, 0.6 + offset, 64 * 64, dtype=np.float32).reshape(64, 64)

        def render_batch(self, rotations, translations, *, as_torch=False):
            marches.append((self.level, len(rotations)))
            return torch.from_numpy(np.stack([self.render(r, t) for r, t in zip(rotations, translations, strict=True)]))

    monkeypatch.setattr(diffdrr_slang_renderer, "SlangDiffDRRRenderer", VolumeRenderer)


def _stack_carms(carms: list[CArmState]) -> CArmState:
    return CArmState(
        source_world_m=np.concatenate([carm.source_world_m for carm in carms]),
        detector_center_world_m=np.concatenate([carm.detector_center_world_m for carm in carms]),
        detector_x_axis_world=np.concatenate([carm.detector_x_axis_world for carm in carms]),
        detector_size_m=carms[0].detector_size_m,
    )


def _two_patients(tmp_path) -> list[PatientVolume]:
    """Two patients with different anatomy, placed at different points of the world."""
    shifted = np.eye(4)
    shifted[:3, 3] = (0.03, -0.02, 0.01)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    return [
        _patient_volume(tmp_path / "a", with_vessel_mask=True),
        _patient_volume(tmp_path / "b", with_vessel_mask=True, hu=np.full((4, 4, 4), 1600.0), world_from_lps_m=shifted),
    ]


@pytest.mark.parametrize("dsa", [False, True])
def test_one_batch_renders_each_environment_as_its_patient_alone(tmp_path, monkeypatch, dsa) -> None:
    """Batching patients changes how many passes a frame takes, not any environment's frame."""
    _volume_renderer_class(monkeypatch, [])
    patients = _two_patients(tmp_path)
    env_patient = np.array([1, 0, 1])
    carms = [_carm(patients[index]) for index in env_patient]
    shafts = [_shaft_catheter(patients[index]).positions_world_m[0] for index in env_patient]
    shafts[2] = shafts[2] + np.array([0.0, 0.006, 0.0], dtype=np.float32)
    catheters = CatheterState(positions_world_m=np.stack(shafts), valid_nodes=np.full(3, 2))
    renderers = [_renderer_with(patient, _carm(patient), dsa=dsa) for patient in patients]
    leader = renderers[0]
    leader.batch_patients(renderers, env_patient)

    batched = _host(leader.render(catheters, _stack_carms(carms)))

    for env_index, patient_index in enumerate(env_patient):
        alone = _host(
            _renderer_with(patients[patient_index], carms[env_index], dsa=dsa).render(
                CatheterState(positions_world_m=shafts[env_index][None], valid_nodes=np.asarray([2])), carms[env_index]
            )
        )
        for name, frames in alone.items():
            np.testing.assert_allclose(batched[name][env_index], frames[0], atol=1e-6, err_msg=name)
    assert not np.allclose(batched["attenuation"][0], batched["attenuation"][1])


def test_a_static_carm_batch_marches_each_patient_once(tmp_path, monkeypatch) -> None:
    """Each patient marches only its own environments, and a held pose reuses the stitched march."""
    marches: list = []
    _volume_renderer_class(monkeypatch, marches)
    patients = _two_patients(tmp_path)
    env_patient = np.array([0, 1, 1, 0, 1])
    carm = _stack_carms([_carm(patients[index]) for index in env_patient])
    catheters = CatheterState.empty(len(env_patient))
    renderers = [_renderer_with(patient, _carm(patient), dsa=False) for patient in patients]
    renderers[0].batch_patients(renderers, env_patient)

    first = renderers[0].render(catheters, carm)
    assert sorted(count for _, count in marches) == [2, 3]
    second = renderers[0].render(catheters, carm)
    assert len(marches) == 2
    np.testing.assert_array_equal(second["attenuation"].numpy(), first["attenuation"].numpy())


def test_only_a_moved_carm_solves_its_projection_again(tmp_path, monkeypatch) -> None:
    """A held pose keeps its projection; a moved one, or a new patient, gets a fresh solve."""
    from i4h_arena.medical import slang_fluoroscopy

    solved: list[int] = []
    solve = slang_fluoroscopy.solve_projection_geometries
    single = slang_fluoroscopy.solve_projection_geometry

    def counting_solve(patient, carm, env_indices, **kwargs):
        solved.extend(int(env_index) for env_index in env_indices)
        return solve(patient, carm, env_indices, **kwargs)

    monkeypatch.setattr(slang_fluoroscopy, "solve_projection_geometries", counting_solve)
    _volume_renderer_class(monkeypatch, [])
    patients = _two_patients(tmp_path)
    env_patient = np.array([0, 1, 1, 0])
    carm = _stack_carms([_carm(patients[index]) for index in env_patient])
    renderers = [_renderer_with(patient, _carm(patient), dsa=False) for patient in patients]
    leader = renderers[0]
    leader.batch_patients(renderers, env_patient)
    solved.clear()

    first = leader._projections_for(carm, len(env_patient))
    assert sorted(solved) == [0, 1, 2, 3]
    solved.clear()
    held = leader._projections_for(carm, len(env_patient))
    assert solved == [] and all(a is b for a, b in zip(held, first))

    source = carm.source_world_m.copy()
    source[2] += (0.0, 0.004, 0.0)
    moved_carm = CArmState(source, carm.detector_center_world_m, carm.detector_x_axis_world, carm.detector_size_m)
    moved = leader._projections_for(moved_carm, len(env_patient))
    assert solved == [2]
    assert all(moved[env] is first[env] for env in (0, 1, 3))
    fresh = single(patients[1], moved_carm, width=64, height=64, env_index=2)
    np.testing.assert_array_equal(moved[2].local_to_volume, fresh.local_to_volume)
    assert moved[2].translation_xyz_mm == fresh.translation_xyz_mm

    solved.clear()
    leader.batch_patients(renderers, np.array([0, 1, 1, 1]))
    leader._projections_for(moved_carm, len(env_patient))
    assert solved == [3]


@pytest.mark.parametrize("vessel_contrast", [False, True])
def test_the_sensor_renders_distinct_patients_in_one_batch(tmp_path, monkeypatch, vessel_contrast) -> None:
    """One render for the batch, unless each patient composites its own lumen."""
    import torch

    from i4h_arena.sensors.fluoroscopy import FluoroscopySensor

    _volume_renderer_class(monkeypatch, [])
    patients = _two_patients(tmp_path)
    groups = (np.array([0, 2]), np.array([1]))
    env_patient = np.array([0, 1, 0])
    carm = _stack_carms([_carm(patients[index]) for index in env_patient])
    sensor = _sensor_with_patient_groups([list(group) for group in groups])
    sensor.cfg = types.SimpleNamespace(backend="slang", vessel_contrast=vessel_contrast, slang_device_type="vulkan")
    sensor._patient_renderers = []
    sensor._renderer = None
    sensor._data.output = {
        name: torch.zeros((3, 64, 64, channels), dtype=dtype)
        for name, channels, dtype in (
            ("rgb", 3, torch.uint8),
            ("guidance", 3, torch.uint8),
            ("dsa", 3, torch.uint8),
            ("dsa_guidance", 3, torch.uint8),
            ("attenuation", 1, torch.float32),
        )
    }
    built = iter(patients)
    monkeypatch.setattr(
        sensor, "_slang_renderer", lambda twin, carm, shared=None, *, label=None: _renderer_with(next(built), carm)
    )
    calls = []
    original = SlangFluoroscopyRenderer.render

    def counted(self, *args, **kwargs):
        calls.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SlangFluoroscopyRenderer, "render", counted)
    shafts = [_shaft_catheter(patients[index]).positions_world_m[0] for index in env_patient]
    catheter = CatheterState(positions_world_m=np.stack(shafts), valid_nodes=np.full(3, 2))

    FluoroscopySensor._render_each_patient(sensor, catheter, carm, np.ones(3, dtype=bool), None)

    assert sensor._batches_patients() is not vessel_contrast
    assert len(calls) == (2 if vessel_contrast else 1)
    assert sensor._slang_renderers() == (sensor._patient_renderers if vessel_contrast else [sensor._renderer])
    for env_index, patient_index in enumerate(env_patient):
        alone = _renderer_with(patients[patient_index], carm.take([env_index])).render(
            CatheterState(positions_world_m=shafts[env_index][None], valid_nodes=np.asarray([2])),
            carm.take([env_index]),
        )
        np.testing.assert_allclose(sensor._data.output["attenuation"][env_index], alone["attenuation"][0], atol=1e-6)


def test_a_batch_refuses_a_renderer_that_carves_its_lumen(tmp_path, monkeypatch) -> None:
    _volume_renderer_class(monkeypatch, [])
    patients = _two_patients(tmp_path)
    renderers = [_renderer_with(patient, _carm(patient)) for patient in patients]
    renderers[1]._vessel = object()

    with pytest.raises(ValueError, match="vessel_contrast"):
        renderers[0].batch_patients(renderers, np.array([0, 1]))
    with pytest.raises(ValueError, match="index"):
        _renderer_with(patients[0], _carm(patients[0])).batch_patients(renderers[:1], np.array([0, 1]))


def test_frames_stay_on_the_device_the_catheter_is_composited_on(tmp_path, monkeypatch) -> None:
    import torch

    _ramp_renderer_class(monkeypatch)
    patient = _patient_volume(tmp_path)
    carm = _carm(patient)

    output = _renderer_with(patient, carm, catheter_device="cpu", visual_style="cinematic").render(
        _shaft_catheter(patient), carm
    )

    for name in ("rgb", "guidance", "dsa", "dsa_guidance"):
        assert output[name].dtype == torch.uint8 and output[name].device.type == "cpu"
    assert output["attenuation"].dtype == torch.float32


def test_a_carm_with_a_different_environment_count_is_refused(tmp_path, monkeypatch) -> None:
    _pose_dependent_renderer_class(monkeypatch, [])
    patient = _patient_volume(tmp_path)
    carm = _carm(patient)
    catheters = CatheterState.empty(2)

    with pytest.raises(ValueError, match="C-arm state has 1 environments; catheter has 2"):
        _renderer_with(patient, carm).render(catheters, carm)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_renderer_continuation_reproduces_next_frame_and_preserves_peers(tmp_path, monkeypatch, device):
    """Next RGB/DSA frames survive selected restore and an 8-to-1 reconstruction."""
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    _ramp_renderer_class(monkeypatch)
    patient = _patient_volume(tmp_path, with_vessel_mask=True)

    def make():
        return _renderer_with(patient, _carm(patient), dsa=True, visual_style="cinematic", catheter_device=device)

    renderer = make()
    empty = CatheterState.empty(8)

    def snapshot(renderer, count):
        return {
            k: (v.cpu().numpy() if isinstance(v, torch.Tensor) else v).copy()
            for k, v in renderer.continuation_arrays(count).items()
        }

    def restore(renderer, count, saved, source, destination):
        for key, value in renderer.continuation_arrays(count).items():
            if isinstance(value, torch.Tensor):
                value[destination] = torch.as_tensor(saved[key][source].copy())
            else:
                value[destination] = saved[key][source]
        renderer.sync_display_state()

    # An initial snapshot must not draw a frame or consume noise.
    initial = snapshot(renderer, 8)
    first = _host(renderer.render(empty))
    restore(renderer, 8, initial, slice(None), slice(None))
    for key, value in _host(renderer.render(empty)).items():
        np.testing.assert_array_equal(value, first[key])
    renderer.render(empty)
    saved = snapshot(renderer, 8)
    expected = _host(renderer.render(empty))
    renderer.set_display_control("window_width", 0.5)
    renderer.set_dsa_gamma(0.7)
    for _ in range(3):
        renderer.render(empty)
    peers = snapshot(renderer, 8)
    restore(renderer, 8, saved, 5, 5)
    peer_ids = [i for i in range(8) if i != 5]
    for key, value in snapshot(renderer, 8).items():
        np.testing.assert_array_equal(value[peer_ids], peers[key][peer_ids])
    mask = torch.arange(8, device=device) == 5
    resumed = _host(renderer.render(empty, env_mask=mask))
    for key in expected:
        np.testing.assert_array_equal(resumed[key][5], expected[key][5])
    for key, value in snapshot(renderer, 8).items():
        np.testing.assert_array_equal(value[peer_ids], peers[key][peer_ids])

    fresh = make()
    restore(fresh, 1, saved, 5, 0)
    for key, value in _host(fresh.render(CatheterState.empty(1))).items():
        np.testing.assert_array_equal(value[0], expected[key][5])


def test_display_mapping_matches_each_worlds_own_settings(tmp_path, monkeypatch):
    import torch

    from i4h_arena.medical.fluoroscopy_display import display_frames

    _ramp_renderer_class(monkeypatch)
    patient = _patient_volume(tmp_path)
    renderer = _renderer_with(patient, _carm(patient))
    transmission = torch.stack(
        (
            torch.linspace(0.15, 0.45, 4096).reshape(64, 64),
            torch.linspace(0.15, 0.45, 4096).reshape(64, 64).flip([0, 1]),
            torch.linspace(0.3, 0.7, 4096).reshape(64, 64),
        )
    )
    boosted = 0.9 * transmission

    renderer._map_display(transmission, boosted, torch.tensor([True, True, False]))
    states = [renderer._decode_display(row) for row in renderer.continuation_arrays(3)["display"]]
    assert [state["calibrated"] for state in states] == [True, True, False]
    assert states[0]["display"] == states[1]["display"]

    plain, contrast, gamma = renderer._map_display(transmission, boosted, torch.tensor([True, True, False]))
    for world, state in enumerate(states):
        torch.testing.assert_close(
            plain[world : world + 1], display_frames(transmission[world : world + 1], state["display"])
        )
        torch.testing.assert_close(
            contrast[world : world + 1], display_frames(boosted[world : world + 1], state["display"])
        )
        assert float(gamma[world]) == pytest.approx(state["gamma"])


def test_display_controls_preserve_each_worlds_fitted_window(tmp_path, monkeypatch):
    import torch

    _ramp_renderer_class(monkeypatch)
    patient = _patient_volume(tmp_path)
    renderer = _renderer_with(patient, _carm(patient))
    transmission = torch.stack(
        (torch.linspace(0.15, 0.45, 4096).reshape(64, 64), torch.linspace(0.6, 0.9, 4096).reshape(64, 64))
    )
    renderer._map_display(transmission, transmission, None)

    def states():
        return [renderer._decode_display(row) for row in renderer.continuation_arrays(2)["display"]]

    initial = states()
    assert initial[0]["base"] != initial[1]["base"]
    renderer.set_dsa_gamma(1.8)
    renderer.adjust_dsa_gamma(-0.2)
    renderer.set_display_appearance("xray")
    for world, state in enumerate(states()):
        assert state["gamma"] == pytest.approx(1.6)
        assert state["display"].polarity == "diagnostic"
        assert state["base"] == initial[world]["base"]
        assert state["display"].log_window == initial[world]["display"].log_window
        assert state["calibrated"]
    renderer.set_display_control("window_level", 0.2)
    renderer.set_display_control("window_width", 0.5)
    for world, state in enumerate(states()):
        low, high = initial[world]["base"]
        assert state["base"] == initial[world]["base"]
        assert state["display"].log_window == pytest.approx((low + 0.45 * (high - low), low + 0.95 * (high - low)))
    renderer.recalibrate_display()
    assert all(not state["calibrated"] and state["base"] is None for state in states())
    renderer._map_display(transmission, transmission, None)
    for world, state in enumerate(states()):
        assert state["calibrated"]
        assert state["base"] == initial[world]["base"]


@pytest.mark.parametrize("selection", ["ids", "mask"])
def test_sensor_selected_reset_forgets_real_shared_renderer_history(tmp_path, monkeypatch, selection):
    import torch
    import warp as wp

    from i4h_arena.sensors.fluoroscopy import FluoroscopySensor

    _ramp_renderer_class(monkeypatch)
    patient = _patient_volume(tmp_path)
    renderer = _renderer_with(patient, _carm(patient), visual_style="cinematic", catheter_device="cpu")
    renderer.render(CatheterState.empty(3))
    arrays = renderer.continuation_arrays(3)
    before = {k: (v.cpu().numpy() if isinstance(v, torch.Tensor) else v).copy() for k, v in arrays.items()}
    sensor = object.__new__(FluoroscopySensor)
    sensor._num_envs = 3
    sensor._device = "cpu"
    sensor._renderer = renderer
    sensor._patient_renderers = []
    sensor.display_revision = np.array([2, 4, 6])
    sensor._ALL_ENV_MASK = wp.array([True] * 3, dtype=wp.bool, device="cpu")
    sensor._reset_mask = wp.zeros(3, dtype=wp.bool, device="cpu")
    sensor._reset_mask_torch = wp.to_torch(sensor._reset_mask)
    sensor._is_outdated = wp.zeros(3, dtype=wp.bool, device="cpu")
    sensor._create_timing_buffers()
    sensor._initialize_handle = None
    sensor._invalidate_initialize_handle = None
    sensor._prim_deletion_handle = None
    sensor._debug_vis_handle = None
    if selection == "ids":
        sensor.reset(torch.tensor([1], dtype=torch.int32))
    else:
        sensor.reset(env_mask=wp.array([False, True, False], dtype=wp.bool, device="cpu"))
    # Inspect before another frame: history is invalid only for the selected world.
    after = renderer.continuation_arrays(3)
    # Streams that ran: without a DSA march the contrast stream is the plain one and keeps no history.
    flags = [k for k in after if "valid" in k and before[k].any()]
    assert flags
    for k in flags:
        assert bool(after[k][0]) and not bool(after[k][1]) and bool(after[k][2])
    for k, v in after.items():
        value = v.cpu().numpy() if isinstance(v, torch.Tensor) else v
        np.testing.assert_array_equal(value[[0, 2]], before[k][[0, 2]])
    assert sensor.display_revision.tolist() == [2, 5, 6]


def test_display_group_all_worlds_fast_path_keeps_distinct_frames(tmp_path, monkeypatch):
    import torch

    from i4h_arena.medical.fluoroscopy_display import display_frames

    _ramp_renderer_class(monkeypatch)
    patient = _patient_volume(tmp_path)
    renderer = _renderer_with(patient, _carm(patient))
    ramp = torch.linspace(0.2, 0.8, 4096).reshape(64, 64)
    transmission = torch.stack((ramp, torch.flip(ramp, [0, 1]), torch.flip(ramp, [0])))
    plain, boosted, _ = renderer._map_display(transmission, 0.9 * transmission, None)
    states = [renderer._decode_display(row) for row in renderer.continuation_arrays(3)["display"]]
    assert states[0]["display"] == states[1]["display"] == states[2]["display"]
    for i, state in enumerate(states):
        torch.testing.assert_close(plain[i : i + 1], display_frames(transmission[i : i + 1], state["display"]))
        torch.testing.assert_close(boosted[i : i + 1], display_frames(0.9 * transmission[i : i + 1], state["display"]))
    assert not torch.equal(plain[0], plain[1])


def test_a_host_env_mask_renders_what_a_device_one_does(tmp_path, monkeypatch):
    """The sensor passes its mask as numpy so a frame never waits on reading it (NVBug 7202940)."""
    import torch

    _ramp_renderer_class(monkeypatch)
    patient = _patient_volume(tmp_path, with_vessel_mask=True)
    renderers = [
        _renderer_with(patient, _carm(patient), dsa=True, visual_style="cinematic", catheter_device="cpu")
        for _ in range(2)
    ]
    catheter = CatheterState(np.repeat(_shaft_catheter(patient).positions_world_m, 3, axis=0), np.asarray([2, 2, 2]))
    for selection in ([True, True, True], [False, True, False], [True, False, True]):
        device_frames = _host(renderers[0].render(catheter, env_mask=torch.tensor(selection)))
        host_frames = _host(renderers[1].render(catheter, env_mask=np.asarray(selection)))
        for key, value in device_frames.items():
            np.testing.assert_array_equal(host_frames[key], value)
    for key, value in renderers[0].continuation_arrays(3).items():
        other = renderers[1].continuation_arrays(3)[key]
        np.testing.assert_array_equal(np.asarray(other), np.asarray(value))


def test_the_overlays_are_rasterized_after_the_drr_dispatch_and_the_cuda_wait_has_its_own_range(tmp_path, monkeypatch):
    """The strokes are drawn right after the DRR dispatch and composited last; on CUDA the frame's
    GPU time shows in ``fluoroscopy.wait``, not in whichever range first reads a frame (NVBug 7202940)."""
    import contextlib

    import torch

    _ramp_renderer_class(monkeypatch)
    patient = _patient_volume(tmp_path, with_vessel_mask=True)
    carm = _carm(patient)
    renderer = _renderer_with(patient, carm, dsa=True, catheter_attenuation=False, visual_style="cinematic")
    opened = []

    @contextlib.contextmanager
    def record(name):
        opened.append(name)
        yield
        opened.remove(name)

    started = []
    monkeypatch.setattr(slang_fluoroscopy, "nvtx_range", lambda name: (started.append(name), record(name))[1])
    renderer.render(_shaft_catheter(patient), carm)
    assert started[:2] == ["fluoroscopy.drr", "fluoroscopy.overlays"]
    assert started.index("fluoroscopy.overlays") < started.index("fluoroscopy.dsa")
    assert started[-1] == "fluoroscopy.composite"
    assert "fluoroscopy.wait" not in started

    synchronized = []
    monkeypatch.setattr(renderer, "_render", lambda *args, **kwargs: {})
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: synchronized.append(list(opened)))
    renderer._device = torch.device("cuda")
    renderer.render(CatheterState.empty(1), carm)
    assert synchronized == [["fluoroscopy.wait"]]


def test_the_dsa_gamma_is_uploaded_only_when_it_changes(tmp_path, monkeypatch):
    import torch

    _ramp_renderer_class(monkeypatch)
    patient = _patient_volume(tmp_path)
    renderer = _renderer_with(patient, _carm(patient))
    transmission = torch.linspace(0.2, 0.8, 2 * 4096).reshape(2, 64, 64)
    first = renderer._map_display(transmission, transmission, None)[2]
    assert renderer._map_display(transmission, transmission, None)[2] is first
    renderer.set_dsa_gamma(0.5)
    changed = renderer._map_display(transmission, transmission, None)[2]
    assert changed.shape == (2, 1, 1)
    assert changed.flatten().tolist() == pytest.approx([0.5, 0.5])


class _GroupRenderer:
    """Stands in for one patient's renderer: frames that name the environment and the call."""

    def __init__(self, env_ids):
        self.env_ids = np.asarray(env_ids)
        self.masks = []

    def render(self, catheter, carm, vessel=None, *, env_mask=None):
        import torch

        self.masks.append(env_mask)
        values = torch.as_tensor(100 + self.env_ids + 10 * len(self.masks), dtype=torch.float32)
        frame = values[:, None, None, None].expand(-1, 3, 4, 3)
        return {
            "rgb": frame.to(torch.uint8),
            "guidance": frame.to(torch.uint8),
            "dsa": frame.to(torch.uint8),
            "dsa_guidance": frame.to(torch.uint8),
            "attenuation": frame[..., :1] / 1000.0,
        }


def _sensor_with_patient_groups(groups, device="cpu"):
    import torch

    from i4h_arena.sensors.fluoroscopy import FluoroscopySensor, FluoroscopySensorData

    num_envs = sum(len(group) for group in groups)
    sensor = object.__new__(FluoroscopySensor)
    sensor._clear_callbacks = lambda: None
    sensor.cfg = types.SimpleNamespace(backend="slang", vessel_contrast=False)
    sensor._num_envs = num_envs
    sensor._device = device
    sensor.display_revision = np.zeros(num_envs, dtype=np.int64)
    sensor._group_twins = tuple(object() for _ in groups)
    sensor._group_env_ids = tuple(np.asarray(group) for group in groups)
    sensor._patient_renderers = [_GroupRenderer(group) for group in groups]
    sensor._renderer = sensor._patient_renderers[0]
    sensor._catheter_provider = None
    sensor._vessel_provider = None
    carm = types.SimpleNamespace(take=lambda env_ids: None)
    sensor._carm_provider = types.SimpleNamespace(snapshot=lambda count: carm)
    sensor._data = FluoroscopySensorData(
        output={
            name: torch.zeros((num_envs, 3, 4, channels), dtype=dtype, device=device)
            for name, channels, dtype in (
                ("rgb", 3, torch.uint8),
                ("guidance", 3, torch.uint8),
                ("dsa", 3, torch.uint8),
                ("dsa_guidance", 3, torch.uint8),
                ("attenuation", 1, torch.float32),
            )
        },
        frame_id=torch.zeros(num_envs, dtype=torch.int64, device=device),
    )
    return sensor


def _sensor_device(device: str) -> str:
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return device


def _assert_on(sensor, device: str) -> None:
    for tensor in (*sensor._data.output.values(), sensor._data.frame_id):
        assert tensor.device.type == device


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_the_sensor_writes_and_counts_only_the_environments_its_mask_selects(device):
    """One host read of the mask drives the renderers, the writes and the counters (NVBug 7202940)."""
    import warp as wp

    sensor = _sensor_with_patient_groups([[0, 2], [1, 3]], _sensor_device(device))
    sensor._update_frames(wp.array([True] * 4, dtype=wp.bool, device=device))
    assert sensor._data.output["rgb"][:, 0, 0, 0].tolist() == [110, 111, 112, 113]
    sensor._update_frames(wp.array([False, True, True, False], dtype=wp.bool, device=device))
    sensor._update_frames(wp.array([False] * 4, dtype=wp.bool, device=device))

    first, second = sensor._patient_renderers
    assert all(isinstance(mask, np.ndarray) for mask in first.masks + second.masks)
    assert [mask.tolist() for mask in first.masks] == [[True, True], [False, True]]
    assert [mask.tolist() for mask in second.masks] == [[True, True], [True, False]]
    # Environment 2 is the second row of the first group, 1 the first of the second.
    assert sensor._data.output["rgb"][:, 0, 0, 0].tolist() == [110, 121, 122, 113]
    assert sensor._data.output["attenuation"][:, 0, 0, 0].tolist() == pytest.approx([0.11, 0.121, 0.122, 0.113])
    assert sensor._data.frame_id.tolist() == [1, 2, 2, 1]
    assert sensor.display_revision.tolist() == [1, 2, 2, 1]
    _assert_on(sensor, device)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_patient_group_the_mask_leaves_out_keeps_its_frames(device):
    """One group wholly selected and the other not at all: only the first group's rows change."""
    import warp as wp

    sensor = _sensor_with_patient_groups([[0, 2], [1, 3]], _sensor_device(device))
    sensor._update_frames(wp.array([True, False, True, False], dtype=wp.bool, device=device))

    first, second = sensor._patient_renderers
    assert [mask.tolist() for mask in first.masks] == [[True, True]]
    assert [mask.tolist() for mask in second.masks] == [[False, False]]
    assert sensor._data.output["rgb"][:, 0, 0, 0].tolist() == [110, 0, 112, 0]
    assert sensor._data.output["attenuation"][:, 0, 0, 0].tolist() == pytest.approx([0.11, 0.0, 0.112, 0.0])
    assert sensor._data.frame_id.tolist() == [1, 0, 1, 0]
    assert sensor.display_revision.tolist() == [1, 0, 1, 0]
    _assert_on(sensor, device)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_single_renderer_sensor_writes_only_the_masked_rows(device):
    import warp as wp

    sensor = _sensor_with_patient_groups([[0, 1, 2]], _sensor_device(device))
    sensor._group_twins = ()
    sensor._update_frames(wp.array([True, True, True], dtype=wp.bool, device=device))
    sensor._update_frames(wp.array([True, False, True], dtype=wp.bool, device=device))
    assert sensor._data.output["dsa_guidance"][:, 0, 0, 0].tolist() == [120, 111, 122]
    assert sensor._data.frame_id.tolist() == [2, 1, 2]
    _assert_on(sensor, device)


class _DeviceGroupRenderer(_GroupRenderer):
    """A :class:`_GroupRenderer` whose frames are made on the device beforehand, as a renderer on
    the simulation GPU returns them, so returning one queues no host copy."""

    def __init__(self, env_ids, device, calls):
        super().__init__(env_ids)
        self.frames = [super(_DeviceGroupRenderer, self).render(None, None) for _ in range(calls)]
        self.frames = [{name: value.to(device) for name, value in frame.items()} for frame in self.frames]
        self.masks = []

    def render(self, catheter, carm, vessel=None, *, env_mask=None):
        self.masks.append(env_mask)
        return self.frames[len(self.masks) - 1]


def test_the_sensor_update_does_not_wait_for_the_gpu_after_reading_its_mask():
    """Past the one mask read, the renderer calls, output writes and counters queue no sync (NVBug 7202940).

    The mask is a host warp array here, so its own read is free and any other sync is an error.
    """
    import torch
    import warp as wp

    _sensor_device("cuda")
    sensor = _sensor_with_patient_groups([[0, 2], [1, 3]], "cuda")
    sensor._patient_renderers = [_DeviceGroupRenderer(group, "cuda", 3) for group in ([0, 2], [1, 3])]
    sensor._renderer = sensor._patient_renderers[0]
    single = _sensor_with_patient_groups([[0, 1, 2]], "cuda")
    single._group_twins = ()
    single._patient_renderers = [_DeviceGroupRenderer([0, 1, 2], "cuda", 2)]
    single._renderer = single._patient_renderers[0]
    masks = [[True] * 4, [False, True, True, False], [True, False, True, False]]
    single_masks = [[True, True, True], [True, False, True]]
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for mask in masks:
            sensor._update_frames(wp.array(mask, dtype=wp.bool, device="cpu"))
        for mask in single_masks:
            single._update_frames(wp.array(mask, dtype=wp.bool, device="cpu"))
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    assert sensor._data.output["rgb"][:, 0, 0, 0].tolist() == [130, 121, 132, 113]
    assert sensor._data.frame_id.tolist() == [2, 2, 3, 1]
    assert single._data.output["rgb"][:, 0, 0, 0].tolist() == [120, 111, 122]
    _assert_on(sensor, "cuda")


@pytest.mark.parametrize("catheter_attenuation", [False, True])
def test_the_cuda_frame_does_not_wait_for_the_gpu_after_its_first_frame(tmp_path, monkeypatch, catheter_attenuation):
    """Display, DSA tint, cine, overlays and composite queue no sync on CUDA (NVBug 7202940).

    The patient march is replaced by transmissions already on the device, as Slang's CUDA device
    returns them; Slang's own calls and the warp catheter upload are outside torch's check.
    """
    import torch

    _sensor_device("cuda")
    _ramp_renderer_class(monkeypatch)
    patient = _patient_volume(tmp_path, with_vessel_mask=True)
    renderer = _renderer_with(
        patient,
        _carm(patient),
        dsa=True,
        visual_style="cinematic",
        catheter_device="cuda",
        catheter_attenuation=catheter_attenuation,
    )
    shaft = _shaft_catheter(patient)
    catheter = CatheterState(positions_world_m=np.repeat(shaft.positions_world_m, 3, axis=0), valid_nodes=np.full(3, 2))
    ramp = torch.linspace(0.3, 0.7, 64 * 64, device="cuda").reshape(64, 64)
    marched = {
        id(renderer._renderer): ramp.expand(3, -1, -1).contiguous(),
        id(renderer._dsa_renderer): (ramp * 0.9).expand(3, -1, -1).contiguous(),
    }
    renderer._render_volume = lambda volume, projections: marched[id(volume)]
    first = renderer._render(catheter, None, None, env_mask=None)
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for mask in (None, np.array([True, False, True]), None):
            frames = renderer._render(catheter, None, None, env_mask=mask)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    for name, value in frames.items():
        assert value.device.type == "cuda" and value.shape == first[name].shape
    # The overlays reached the guidance frames.
    assert not torch.equal(frames["guidance"], frames["rgb"])


# Per-frame render time in the run's log (NVBug 7048557).


def test_frame_time_log_skips_warm_up_and_summarises_every_n_frames() -> None:
    from i4h_arena.medical.slang_fluoroscopy import FrameTimeLog

    lines = []
    timer = FrameTimeLog("cuda", warmup=2, every=3, log=lines.append)
    # Two slow warm-up frames, then 5 ms, 7 ms and 9 ms.
    for seconds in (1.0, 0.5, 0.005, 0.007, 0.009):
        timer.add(seconds, num_envs=1)

    assert lines == [
        "frame time on cuda: 7.00 ms per frame (max 9.00 ms) over 3 frames of 1 env, after 2 warm-up frames"
    ]
    assert timer.mean_ms == pytest.approx(7.0)


def test_frame_time_log_closes_once_per_stretch_of_frames() -> None:
    from i4h_arena.medical.slang_fluoroscopy import FrameTimeLog

    lines = []
    timer = FrameTimeLog("vulkan", warmup=1, every=0, log=lines.append)
    timer.close()
    assert lines == []

    timer.add(0.2, num_envs=4)
    timer.add(0.02, num_envs=4)
    timer.close()
    timer.close()
    assert lines == [
        "frame time on vulkan at close: 20.00 ms per frame (max 20.00 ms) over 1 frames of 4 envs, after 1 warm-up frames"
    ]

    timer.add(0.04, num_envs=4)
    timer.close()
    assert lines[-1].startswith("frame time on vulkan at close: 30.00 ms per frame (max 40.00 ms) over 2 frames")


def test_frame_time_log_says_when_every_frame_was_warm_up() -> None:
    from i4h_arena.medical.slang_fluoroscopy import FrameTimeLog

    lines = []
    timer = FrameTimeLog("cuda", warmup=10, log=lines.append)
    timer.add(0.1, num_envs=1)
    timer.close()
    assert lines == ["frame time on cuda at close: no frame timed; 1 frames rendered, all within the 10 warm-up frames"]


def test_each_render_is_timed_and_summarised_in_the_output(tmp_path, monkeypatch, capsys) -> None:
    _ramp_renderer_class(monkeypatch)
    patient = _patient_volume(tmp_path)
    carm = _carm(patient)
    renderer = _renderer_with(patient, carm, label="patient 1 of 2")
    renderer.frame_time.warmup = 1
    renderer.frame_time.every = 2
    # Each render reads the clock twice; every frame takes 25 ms.
    ticks = iter(np.arange(0.0, 100.0, 0.025))
    monkeypatch.setattr(slang_fluoroscopy.time, "perf_counter", lambda: float(next(ticks)))
    capsys.readouterr()

    for _ in range(3):
        renderer.render(CatheterState.empty(1), carm)
    renderer.frame_time.close()

    lines = [line for line in capsys.readouterr().out.splitlines() if "frame time" in line]
    assert lines == [
        "[fluoroscopy] frame time on vulkan (patient 1 of 2): 25.00 ms per frame (max 25.00 ms) "
        "over 2 frames of 1 env, after 1 warm-up frames",
        "[fluoroscopy] frame time on vulkan (patient 1 of 2) at close: 25.00 ms per frame (max 25.00 ms) "
        "over 2 frames of 1 env, after 1 warm-up frames",
    ]


def test_stopping_the_simulation_logs_each_renderers_frame_time(tmp_path, monkeypatch) -> None:
    from i4h_arena.sensors.fluoroscopy import FluoroscopySensor

    _ramp_renderer_class(monkeypatch)
    patient = _patient_volume(tmp_path)
    renderers = [_renderer_with(patient, _carm(patient)) for _ in range(2)]
    closed = []
    for renderer in renderers:
        monkeypatch.setattr(renderer.frame_time, "close", lambda renderer=renderer: closed.append(renderer))
    sensor = object.__new__(FluoroscopySensor)
    sensor._renderer = renderers[0]
    sensor._patient_renderers = renderers
    sensor._is_initialized = True
    sensor._initialize_handle = None
    sensor._invalidate_initialize_handle = None
    sensor._prim_deletion_handle = None
    sensor._debug_vis_handle = None

    sensor._invalidate_initialize_callback(None)

    assert closed == renderers
    assert sensor._is_initialized is False


def test_endoluminal_guide_quotes_the_frame_time_line_the_renderer_prints(capsys) -> None:
    """The guide's example is the printed line with its own numbers (NVBug 7048557)."""
    import re
    from pathlib import Path

    log = slang_fluoroscopy.FrameTimeLog("cuda", warmup=1, every=0)
    log.add(0.5, 1)
    log.add(0.04195, 1)
    log.close()
    printed = capsys.readouterr().out.strip()
    assert printed.startswith("[fluoroscopy] frame time on cuda at close: ")
    # The printed line with each number free: the doc's figures come from a real run.
    pattern = r"\d+(?:\.\d+)?".join(re.escape(part) for part in re.split(r"\d+(?:\.\d+)?", printed))
    guide = Path(__file__).resolve().parents[2] / "docs" / "workflows" / "endoluminal-robotics.md"
    quoted = [line for line in guide.read_text().splitlines() if line.startswith("[fluoroscopy] frame time on ")]
    assert quoted, "the guide quotes no frame time line"
    for line in quoted:
        assert re.fullmatch(pattern, line), (line, printed)


def test_selected_carm_pan_does_not_change_an_unrendered_environment(tmp_path):
    patient = _patient_volume(tmp_path)
    centre = patient.volume_mm_to_world(patient.center_xyz_mm)
    provider = ReferenceProjectionCArmStateProvider(
        patient.twin,
        types.SimpleNamespace(angle_rad=np.zeros(2)),
        detector_size_m=(0.6144, 0.6144),
        tip_source=_Tip([centre, centre + [0.0, 0.0, 0.5]]),
    )
    provider._pan_m = np.array([0.01, 0.02])
    provider.snapshot_selected(2, np.array([True, False]))
    assert provider._pan_m[1] == 0.02
