# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU recording checks with the numerical asset's production containment method."""

from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from i4h_arena.medical.catheter_recording import CatheterDiagnosticsRecorder, CatheterDiagnosticsRecorderCfg
from i4h_arena.medical.catheter_spec import CatheterEnvAnatomy, CatheterRodSpec
from i4h_arena.medical.numerical_catheter import NumericalCatheterAsset


def probe(spec, points, component=None):
    from i4h_arena.medical.catheter_asset import CatheterAsset

    asset = SimpleNamespace(
        cfg=SimpleNamespace(rod_spec=spec),
        _data=SimpleNamespace(positions_world_m=points),
        _num_envs=len(points),
        _component=component,
        _probe_every=1,
        _probe_step=1,
        _last_probe_step=-1,
        _simulation_s=0.01,
        _refresh_positions=lambda: None,
    )
    asset.report_containment = MethodType(NumericalCatheterAsset.report_containment, asset)
    CatheterAsset._log_probe(asset)


def test_procedural_probe_without_anatomy_does_not_stop_navigation(capsys):
    import torch

    probe(CatheterRodSpec(vessel_enabled=False), torch.zeros((1, 121, 3)))
    assert capsys.readouterr().out == ""


def record(spec, points, component=None):
    asset = SimpleNamespace(
        cfg=SimpleNamespace(rod_spec=spec),
        data=SimpleNamespace(positions_world_m=points),
        _num_envs=len(points),
        _component=component,
    )
    asset.report_containment = MethodType(NumericalCatheterAsset.report_containment, asset)
    env = SimpleNamespace(num_envs=len(points), device="cpu", scene={"catheter": asset})
    recorder = CatheterDiagnosticsRecorder(CatheterDiagnosticsRecorderCfg(), env)
    key, values = recorder.record_pre_step()
    assert key == "diagnostics"
    return values


@pytest.mark.parametrize("patient", [False, True])
def test_record_two_environments_with_one_shared_sensor_spec(patient):
    # tune_env_cfg retains this one-row sensor spec while the scene runs two worlds.
    path = ((0.0, 0.0, 0.0), (0.4, 0.0, 0.0)) if patient else None
    radii = (0.01, 0.01) if patient else None
    spec = CatheterRodSpec(
        num_envs=1, num_segments=100, length_m=0.4, vessel_enabled=False, initial_path_world_m=path, lumen_radii_m=radii
    )
    points = np.zeros((2, 101, 3))
    points[:, :, 0] = np.linspace(0, 0.4, 101)
    values = record(spec, points)
    np.testing.assert_allclose(values["tip_world_m"], [[0.4, 0, 0]] * 2)
    if patient:
        np.testing.assert_allclose(values["chord_min_pct"], 100)
        np.testing.assert_allclose(values["chord_max_pct"], 100)
        np.testing.assert_allclose(values["arc_excess_mm"], 0, atol=1e-10)
    else:
        assert np.isnan(values["chord_min_pct"]).all()


def test_record_two_environments_with_one_native_shared_patient(write_patient_bundle, capsys):
    from dataclasses import replace

    import torch
    from i4h_host.composition import load_case

    from i4h_arena.envcfg.endoluminal_navigation.numerical import (
        NumericalCatheterEmbodiment,
        component_configuration,
    )

    points = np.float32([[0, 0, 0], [0, 0, 100], [0, 0, 200], [0, 0, 300]])
    manifest = write_patient_bundle(
        np.zeros((3, 3, 3)), np.eye(4), centerline_scan=(points, np.int32([[0, 1], [1, 2], [2, 3]]), np.full(4, 5.0))
    )
    sensor_spec = NumericalCatheterEmbodiment(patient_twin_manifest=str(manifest)).scene_config.catheter.rod_spec
    assert sensor_spec.num_envs == 1 and sensor_spec.env_anatomies is None
    cfg = component_configuration(replace(sensor_spec, device="cpu", num_envs=2))
    sim = load_case(
        dict(sim=dict(device="cpu", envs=2, **cfg.sim), assets=cfg.assets, systems=cfg.systems),
        loaders=cfg.loaders,
        systems=cfg.systems_registry,
    )
    sim.step()
    component = SimpleNamespace(
        scene=sim.scene, positions=lambda name: torch.from_numpy(sim.scene.field("q", sim.scene.body(name)).numpy())
    )
    measured = record(sensor_spec, sim.scene.field("q", sim.scene.body("catheter")).numpy(), component)
    for name in ("chord_min_pct", "chord_max_pct", "arc_excess_mm", "live_worst_penetration_mm"):
        assert measured[name].shape == (2,)
        assert np.isfinite(measured[name]).all()
        np.testing.assert_array_equal(measured[name][0], measured[name][1])
    capsys.readouterr()
    probe(sensor_spec, torch.from_numpy(sim.scene.field("q", sim.scene.body("catheter")).numpy()), component)
    assert "live surface gap" in capsys.readouterr().out


def test_mixed_length_recording_matches_each_patient_alone():
    anatomies = tuple(
        CatheterEnvAnatomy(
            patient_twin_manifest="unused.yaml",
            origin_world_m=(0.0, y, 0.0),
            track_direction_world=(1.0, 0.0, 0.0),
            length_m=length,
            initial_path_world_m=((0.0, y, 0.0), (length, y, 0.0)),
            lumen_radii_m=(0.01, 0.01),
        )
        for length, y in ((0.4, 0.0), (0.5, 0.1))
    )
    spec = CatheterRodSpec(num_envs=2, num_segments=100, length_m=0.4, env_anatomies=anatomies, vessel_enabled=False)
    points = np.stack(
        [
            np.column_stack((np.linspace(0, a.length_m, 101), np.full(101, a.origin_world_m[1]), np.zeros(101)))
            for a in anatomies
        ]
    )
    mixed = record(spec, points)
    for world, anatomy in enumerate(anatomies):
        own = CatheterRodSpec(
            num_segments=100,
            length_m=anatomy.length_m,
            vessel_enabled=False,
            initial_path_world_m=anatomy.initial_path_world_m,
            lumen_radii_m=anatomy.lumen_radii_m,
        )
        alone = record(own, points[world : world + 1])
        for name in mixed:
            np.testing.assert_allclose(mixed[name][world : world + 1], alone[name], equal_nan=True)
    np.testing.assert_allclose(mixed["chord_min_pct"], 100)
    np.testing.assert_allclose(mixed["chord_max_pct"], 100)
    np.testing.assert_allclose(mixed["arc_excess_mm"], 0, atol=1e-10)


def test_oblique_direction_is_bitwise_stable_when_selected_anatomy_becomes_a_spec():
    import json
    from dataclasses import asdict

    anatomy = CatheterEnvAnatomy(
        patient_twin_manifest="unused.yaml",
        origin_world_m=(0.0, 0.0, 0.0),
        track_direction_world=(0.001, 0.002, 0.004),
        length_m=0.4,
        initial_path_world_m=((0.0, 0.0, 0.0), (0.001, 0.002, 0.004)),
    )
    values = asdict(anatomy)
    for _ in range(3):
        spec = CatheterRodSpec(**json.loads(json.dumps(values)))
        assert spec.track_direction_world == anatomy.track_direction_world
        values = asdict(spec)


@pytest.mark.parametrize(
    "name,variable,recorded",
    [
        ("contact_coupling_iterations", "I4H_CATHETER_CONTACT_ITERATIONS", 32),
        ("vessel_sweeps", "I4H_CATHETER_VESSEL_SWEEPS", 2),
        ("vessel_pre_sweeps", "I4H_CATHETER_VESSEL_PRE_SWEEPS", 0),
        ("containment_passes", "I4H_CATHETER_CONTAINMENT_PASSES", 3),
    ],
)
def test_replay_rejects_conflicting_iterations_before_changing_embodiment(monkeypatch, name, variable, recorded):
    from dataclasses import asdict

    from i4h_arena.scenes.endoluminal_navigation import EndoluminalNavigationScene
    from i4h_common import navigation_replay

    original = CatheterRodSpec()
    sensor_spec = CatheterRodSpec()
    embodiment = SimpleNamespace(
        rod_spec=original, scene_config=SimpleNamespace(catheter=SimpleNamespace(rod_spec=sensor_spec))
    )
    scene = SimpleNamespace(args=SimpleNamespace(navigation_replay_file="recording.hdf5"))
    recorded_spec = CatheterRodSpec(**{name: recorded})
    monkeypatch.setattr(navigation_replay, "episode_configuration", lambda *args: asdict(recorded_spec))
    monkeypatch.setenv(variable, str(recorded + 1))
    with pytest.raises(ValueError, match=f"{variable} conflicts with recorded"):
        EndoluminalNavigationScene._configure_replay_embodiment(scene, embodiment)
    assert embodiment.rod_spec is original
    assert embodiment.scene_config.catheter.rod_spec is sensor_spec
    # Matching overrides and an unset override both retain the recorded counts.
    for override in (str(recorded), None):
        if override is None:
            monkeypatch.delenv(variable)
        else:
            monkeypatch.setenv(variable, override)
        EndoluminalNavigationScene._configure_replay_embodiment(scene, embodiment)
        assert getattr(embodiment.rod_spec, name) == recorded
        assert getattr(embodiment.scene_config.catheter.rod_spec, name) == recorded
