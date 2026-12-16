# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The patient-twin side of vessel contrast, and the renderer that composites it.

The carve, the transport and the chord integrator are tested in xray_simulator, which owns them.
"""

from __future__ import annotations

import numpy as np
import pytest
from xray_simulator import HuToMuMapping
from xray_simulator.geometry import project_point_to_detector
from xray_simulator.vessel import ContrastAgent, HuToMu, VesselState

from i4h_arena.medical.carm import CArmState
from i4h_arena.medical.catheter import CatheterState
from i4h_arena.medical.patient_twin import PatientTwin
from i4h_arena.medical.patient_volume import DEFAULT_HU_TO_MU_PRESET, PatientVolume
from i4h_arena.medical.slang_fluoroscopy import SlangFluoroscopyRenderer, solve_projection_geometry
from i4h_arena.medical.vessel_motion import VesselMotion
from i4h_arena.medical.vessel_twin import hu_to_mu, ijk_to_volume_mm, vessel_tree, volume_scale

SHAPE_IJK = (24, 24, 24)
SPACING_MM = 1.0
#: A scan origin away from zero, so a carve that assumed voxel ``i`` sits at ``i * spacing`` lands
#: off the centerline.
ORIGIN_MM = (-11.0, 7.0, 3.0)
LUMEN_HU = 375.0
TISSUE_HU = 120.0
_CURVE = HuToMu.from_mapping(HuToMuMapping.preset(DEFAULT_HU_TO_MU_PRESET))
LUMEN_MU = float(_CURVE.mu_of(LUMEN_HU))
TISSUE_MU = float(_CURVE.mu_of(TISSUE_HU))


def _voxel_to_lps_mm() -> np.ndarray:
    affine = np.diag((SPACING_MM, SPACING_MM, SPACING_MM, 1.0))
    affine[:3, 3] = ORIGIN_MM
    return affine


@pytest.fixture
def tube_patient(write_patient_bundle):
    """Build a straight contrast-filled tube along i through a block of soft tissue."""

    def build(
        *, radius_mm: float = 3.0, with_mask: bool = True, with_centerline: bool = True, preset: str | None = None
    ) -> PatientVolume:
        i, j, k = np.indices(SHAPE_IJK)
        centre = (SHAPE_IJK[0] - 1) / 2.0
        inside = ((j - centre) ** 2 + (k - centre) ** 2) <= radius_mm**2
        hu = np.full(SHAPE_IJK, TISSUE_HU, dtype=np.float32)
        hu[inside] = LUMEN_HU
        nodes = SHAPE_IJK[0]
        index = np.zeros((nodes, 4))
        index[:, 0] = np.arange(nodes)
        index[:, 1:3] = centre
        index[:, 3] = 1.0
        points = (index @ _voxel_to_lps_mm().T)[:, :3].astype(np.float32)
        centerline = (
            points,
            np.stack([np.arange(nodes - 1), np.arange(1, nodes)], axis=-1),
            np.full(nodes, radius_mm, dtype=np.float32),
        )
        manifest = write_patient_bundle(
            hu,
            _voxel_to_lps_mm(),
            name="tube",
            vessel_mask_ijk=inside if with_mask else None,
            centerline_scan=centerline if with_centerline else None,
            world_from_scan_m=np.eye(4),
        )
        return PatientVolume.load(PatientTwin.load(manifest), hu_to_mu_preset=preset)

    return build


# ---------------------------------------------------------------- twin adapter


def test_volume_scale_is_measured_through_the_public_transform_chain(tube_patient) -> None:
    # A millimetre of patient is a millimetre of volume here, and would be a thousand times
    # larger if the metre-scaled placement were composed with the millimetre-scaled one.
    assert volume_scale(tube_patient()) == pytest.approx(1.0)


def test_the_tree_is_read_in_volume_millimetres_and_smoothed(tube_patient) -> None:
    patient = tube_patient()
    tree = vessel_tree(patient)
    stored = np.load(patient.twin.artifacts["centerline_points"])
    # A straight run only moves at its ends under smoothing; the interior stays on the axis.
    np.testing.assert_allclose(tree.points_mm[2:-2], stored[2:-2], atol=1e-5)
    np.testing.assert_allclose(tree.radii_mm, 3.0)


def test_the_carve_grid_is_the_scan_affine(tube_patient) -> None:
    patient = tube_patient()
    np.testing.assert_allclose(ijk_to_volume_mm(patient), _voxel_to_lps_mm())


def test_the_tree_requires_one_radius_per_node(tube_patient) -> None:
    patient = tube_patient()
    np.save(patient.twin.artifacts["centerline_radii"], np.ones(3, dtype=np.float32))
    with pytest.raises(ValueError, match="one radius per node"):
        vessel_tree(patient)


@pytest.mark.parametrize("preset", [None, "linear"])
def test_the_curve_is_the_preset_the_volume_was_built_with(tube_patient, preset) -> None:
    patient = tube_patient(preset=preset)
    expected = HuToMu.from_mapping(HuToMuMapping.preset(preset or DEFAULT_HU_TO_MU_PRESET))
    curve = hu_to_mu(patient)
    np.testing.assert_array_equal(curve.hu, expected.hu)
    np.testing.assert_array_equal(curve.mu, expected.mu)


# ---------------------------------------------------------------- renderer


def _carm(patient: PatientVolume) -> CArmState:
    centre = patient.volume_mm_to_world(patient.center_xyz_mm)
    return CArmState(
        source_world_m=np.asarray([centre + [0.0, 0.0, -0.10]]),
        detector_center_world_m=np.asarray([centre + [0.0, 0.0, 0.10]]),
        detector_x_axis_world=np.asarray([[1.0, 0.0, 0.0]]),
        detector_size_m=(0.064, 0.064),
    )


def _renderer(patient: PatientVolume, **kwargs) -> SlangFluoroscopyRenderer:
    return SlangFluoroscopyRenderer(
        patient,
        _carm(patient),
        width=64,
        height=64,
        step_mm=1.0,
        device_type="vulkan",
        catheter_attenuation=False,
        **kwargs,
    )


def _catheter(patient: PatientVolume) -> CatheterState:
    centre = patient.volume_mm_to_world(patient.center_xyz_mm)
    return CatheterState(
        positions_world_m=np.asarray([[centre + [-0.005, 0.0, 0.0], centre + [0.005, 0.0, 0.0]]]),
        valid_nodes=np.asarray([2]),
    )


def test_composited_geometry_uses_the_rays_the_volume_is_marched_along(tube_patient) -> None:
    """Rays built from the projection's axes end on the pixel the shader's pose projects onto.

    The renderer is handed Euler angles and a translation; absorbers are handed the axes those
    were solved from. Disagreeing by a pixel would register every composited vessel and
    catheter a pixel off the anatomy.
    """
    patient = tube_patient()
    carm = CArmState(
        source_world_m=np.asarray([[0.31, -0.42, 0.05]]),
        detector_center_world_m=np.asarray([[-0.30, 0.25, 0.11]]),
        detector_x_axis_world=np.asarray([[0.2, 0.3, 0.9]]),
        detector_size_m=(0.064, 0.048),
    )
    projection = solve_projection_geometry(patient, carm, width=64, height=48)
    rays = projection.rays(width=64, height=48)
    centers = rays.pixel_centers_mm()
    for row, column in ((0, 0), (20, 50), (47, 63)):
        point = rays.source_mm + 0.5 * (centers[row, column] - rays.source_mm)
        projected = project_point_to_detector(
            point,
            projection.rotation_zxy_rad,
            projection.translation_xyz_mm,
            projection.source_to_detector_mm,
            projection.source_to_isocenter_mm,
            64,
            48,
            projection.pixel_spacing_mm,
            patient.center_xyz_mm,
        )
        assert projected == pytest.approx((column, row), abs=1e-4)


def test_the_carve_leaves_the_rendered_volume_without_its_lumen(tube_patient) -> None:
    patient = tube_patient()
    vessel = _renderer(patient, vessel_contrast=True)._vessel
    assert vessel is not None
    assert vessel.carve.carved_voxels > 0
    assert vessel.carve.contrast_mu_per_mm == pytest.approx(LUMEN_MU - TISSUE_MU, rel=0.15)
    np.testing.assert_allclose(vessel.rest_state.mu_per_mm, LUMEN_MU - TISSUE_MU, rtol=0.15)


def test_rendering_without_a_vessel_state_falls_back_to_the_scan_itself(tube_patient) -> None:
    patient = tube_patient()
    frames = _renderer(patient, vessel_contrast=True).render(_catheter(patient))
    for key in ("rgb", "guidance", "dsa", "dsa_guidance"):
        assert frames[key].shape == (1, 64, 64, 3)
    assert not bool(frames["attenuation"].isnan().any())


def test_the_subtracted_channel_keeps_its_fixed_window(tube_patient) -> None:
    """The window decided from the reference injection must survive construction.

    Fitting it to the first frame instead would land it on an empty, pre-injection image.
    """
    patient = tube_patient()
    renderer = _renderer(patient, vessel_contrast=True, dsa=True, dsa_reference_mg_per_ml=4.0)
    assert renderer._dsa_display is not None
    assert renderer._dsa_display.scaling == "log"
    assert renderer._dsa_display.log_window[1] > 0.0


def test_moving_the_vessel_shows_up_far_more_in_the_subtracted_channel(tube_patient) -> None:
    """The reason DSA is a subtraction and not a brightness boost.

    The carve leaves a static residual, because a centerline tube cannot describe a real lumen
    exactly. That residual is in the mask and in the live frame identically, so it divides out of
    the subtraction and survives in the plain view.
    """
    patient = tube_patient()
    # Saturate the subtracted channel at the tube's own iodine rather than a clinical injection,
    # which on the interventional curve would leave this small phantom near the bottom of the window.
    tube_mg_per_ml = ContrastAgent().concentration_matching(LUMEN_MU - TISSUE_MU, baseline_mu=TISSUE_MU, curve=_CURVE)
    renderer = _renderer(patient, vessel_contrast=True, dsa=True, dsa_reference_mg_per_ml=tube_mg_per_ml)
    rest = renderer._vessel.rest_state
    moved = VesselState(
        rest.points_mm + np.array([0.0, 1.5, 0.0], dtype=np.float32),
        rest.edges,
        rest.radii_mm,
        rest.mu_per_mm,
    )
    before = renderer.render(_catheter(patient))
    after = renderer.render(_catheter(patient), vessel=moved)
    plain = (after["rgb"].float() - before["rgb"].float()).abs().mean()
    subtracted = (after["dsa"].float() - before["dsa"].float()).abs().mean()
    assert subtracted > plain


def test_solver_motion_arrives_in_volume_millimetres(tube_patient) -> None:
    patient = tube_patient()
    renderer = _renderer(patient, vessel_contrast=True)
    rest = renderer._vessel.rest_state
    displacement = np.zeros((1, rest.points_mm.shape[1], 3))
    displacement[..., 1] = 0.002
    state = renderer.vessel_state(VesselMotion(displacement_world_m=displacement))
    np.testing.assert_allclose(
        state.points_mm - rest.points_mm, np.broadcast_to([0.0, 2.0, 0.0], state.points_mm.shape), atol=1e-4
    )


def test_solver_motion_on_the_device_composites_like_host_motion(tube_patient) -> None:
    """A torch displacement stays on its device and lands where the numpy one does (NVBug 7187506)."""
    torch = pytest.importorskip("torch")
    patient = tube_patient()
    renderer = _renderer(patient, vessel_contrast=True)
    rest = renderer._vessel.rest_state
    displacement = np.zeros((2, rest.points_mm.shape[1], 3))
    displacement[0, ..., 1] = 0.002
    displacement[1, ..., 0] = -0.0015
    on_host = renderer.vessel_state(VesselMotion(displacement_world_m=displacement))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    state = renderer.vessel_state(VesselMotion(displacement_world_m=torch.as_tensor(displacement, device=device)))

    assert state.on_device and state.points_mm.device == torch.device(device)
    np.testing.assert_allclose(state.points_mm.cpu().numpy(), on_host.points_mm, atol=1e-4)


@pytest.mark.parametrize("default_device", ["cpu", "cuda:0"])
def test_injected_contrast_on_the_device_renders_like_host_contrast(tube_patient, default_device) -> None:
    """A device displacement with a running injection reaches the integrator and the frame (NVBug 7187506).

    The injection arrives as numpy (ContrastRun's transport is on the host) while the wall comes
    from the solver as a tensor, so both have to meet on the device and render what the numpy
    path renders.
    """
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("the device integrator needs CUDA")
    import warp as wp

    patient = tube_patient()
    with wp.ScopedDevice(default_device):
        renderer = _renderer(patient, vessel_contrast=True, catheter_device="cuda:0")
    nodes = renderer._vessel.rest_state.points_mm.shape[1]
    displacement = np.zeros((1, nodes, 3))
    displacement[..., 1] = 0.0015
    # A bolus front: no iodine at the first node, a clinical injection at the last.
    concentration = np.linspace(0.0, 8.0, nodes)

    on_host = renderer.vessel_state(VesselMotion(displacement, concentration))
    on_device = renderer.vessel_state(VesselMotion(torch.as_tensor(displacement, device="cuda:0"), concentration))
    no_injection = renderer.vessel_state(VesselMotion(displacement))

    assert on_device.on_device
    np.testing.assert_allclose(on_device.mu_per_mm.cpu().numpy(), on_host.mu_per_mm, rtol=1e-5, atol=1e-7)
    rays = renderer._projection_for(None, 0).rays(width=renderer.width, height=renderer.height)
    host_integral = renderer._vessel.line_integral(on_host, rays, as_torch=True)
    device_integral = renderer._vessel.line_integral(on_device, rays, as_torch=True)
    plain_integral = renderer._vessel.line_integral(no_injection, rays, as_torch=True)
    torch.testing.assert_close(device_integral.cpu(), host_integral.cpu(), rtol=1e-4, atol=1e-5)
    assert (host_integral.cpu() - plain_integral.cpu()).abs().max() > 1e-3  # the injection is in the image

    catheter = _catheter(patient)
    torch.testing.assert_close(
        renderer.render(catheter, vessel=on_device)["attenuation"].cpu(),
        renderer.render(catheter, vessel=on_host)["attenuation"].cpu(),
        rtol=1e-4,
        atol=1e-5,
    )


def test_contrast_rendering_needs_a_centerline(tube_patient) -> None:
    patient = tube_patient(with_centerline=False)
    with pytest.raises(ValueError, match="centerline"):
        _renderer(patient, vessel_contrast=True)


def test_a_vessel_state_for_the_wrong_batch_is_refused(tube_patient) -> None:
    patient = tube_patient()
    renderer = _renderer(patient, vessel_contrast=True)
    rest = renderer._vessel.rest_state
    three = VesselState(
        np.repeat(rest.points_mm, 3, axis=0),
        rest.edges,
        np.repeat(rest.radii_mm, 3, axis=0),
        np.repeat(rest.mu_per_mm, 3, axis=0),
    )
    with pytest.raises(ValueError, match="covers 3 environments"):
        renderer.render(_catheter(patient), vessel=three)


def test_numerical_wall_contrast_keeps_independent_selected_history(tube_patient):
    from types import SimpleNamespace

    import torch

    from i4h_arena.medical.catheter_spec import CatheterRodSpec
    from i4h_arena.medical.numerical_vessel_motion import NumericalVesselMotion

    patient = tube_patient()
    line = patient.twin.centerline()
    rest = patient.twin.patient_mm_to_world(line.points_mm).astype(np.float32)
    body = SimpleNamespace(
        variant_of_env=np.array([0, 0]), tree=SimpleNamespace(positions=rest[None], edges=line.edges[None])
    )
    live = torch.tensor(np.repeat(rest[None], 2, axis=0))
    tips = rest[[0, -1]][:, None]
    component = SimpleNamespace(
        scene=SimpleNamespace(body=lambda name: body), sync_views=lambda: None, positions=lambda name: live
    )
    sensor = SimpleNamespace(
        patient_groups=(), patient_twin=patient.twin, cfg=SimpleNamespace(hu_to_mu_preset=DEFAULT_HU_TO_MU_PRESET)
    )
    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        i4h=component,
        cfg=SimpleNamespace(navigation_rod_spec=CatheterRodSpec(num_envs=2)),
        scene={"catheter": SimpleNamespace(snapshot=lambda n: SimpleNamespace(positions_world_m=tips))},
    )
    motion = NumericalVesselMotion(env, sensor, 0.1)
    live[0, :, 1] += 0.002
    frame = motion.snapshot_selected(2, np.array([True, False]))
    np.testing.assert_allclose(frame.displacement_world_m[0, :, 1], 0.002, atol=1e-8)
    np.testing.assert_array_equal(frame.displacement_world_m[1], 0.0)
    np.testing.assert_allclose(motion.times[:, 0], [0.1, 0.0])
    assert np.any(motion.concentration[0] > 0), "the injected bolus must reach the renderer's saved state"
    np.testing.assert_array_equal(motion.concentration[1], 0.0)
    saved = motion.concentration[0].copy(), motion.times[0].copy()
    motion.snapshot_selected(2, np.array([True, False]))
    expected = motion.concentration[0].copy()
    motion.concentration[0], motion.times[0] = saved
    motion.snapshot_selected(2, np.array([True, False]))
    np.testing.assert_array_equal(motion.concentration[0], expected)
    motion.snapshot_selected(2, np.array([False, True]))
    peer_concentration = motion.concentration[1].copy()
    peer_time = motion.times[1].copy()
    motion.reset([0])
    np.testing.assert_array_equal(motion.concentration[0], 0.0)
    np.testing.assert_array_equal(motion.concentration[1], peer_concentration)
    np.testing.assert_array_equal(motion.times[1], peer_time)


def test_native_ras_metre_bundle_keeps_contrast_on_its_voxel_grid(write_patient_bundle):
    from i4h_arena.medical.vessel_twin import vessel_contrast

    shape = (8, 10, 12)
    i, j, k = np.indices(shape)
    inside = (j - 5) ** 2 + (k - 6) ** 2 <= 4
    hu = np.where(inside, LUMEN_HU, TISSUE_HU).astype(np.float32)
    points_m = np.column_stack((np.arange(8), np.full(8, 5), np.full(8, 6))) * 0.001
    manifest = write_patient_bundle(
        hu,
        np.diag([0.001, 0.001, 0.001, 1]),
        frame="RAS",
        unit="m",
        array_axes="ijk",
        vessel_mask_ijk=inside,
        centerline_scan=(points_m, np.column_stack((np.arange(7), np.arange(1, 8))), np.full(8, 0.002)),
        world_from_scan_m=np.eye(4),
    )
    patient = PatientVolume.load(PatientTwin.load(manifest))
    tree = vessel_tree(patient)
    np.testing.assert_allclose(tree.points_mm[2:-2], patient.twin.centerline().points_mm[2:-2], atol=1e-6)
    np.testing.assert_allclose(tree.radii_mm, 2.0)
    np.testing.assert_array_equal(patient.twin.vessel_mask_kji(), inside.transpose(2, 1, 0))
    assert vessel_contrast(patient).carve.carved_voxels > 0
