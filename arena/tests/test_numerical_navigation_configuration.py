# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Navigation's rigid configuration without loading Kit on the CPU."""

import json

import pytest


def native_configuration():
    from i4h_arena.envcfg.endoluminal_navigation.numerical import component_configuration

    return component_configuration


def test_native_free_and_mounted_cases_build_with_upstream_apis():
    import numpy as np

    configure = native_configuration()
    from i4h_host.composition import load_case

    from i4h_arena.medical.catheter_spec import CatheterRodSpec

    for mounted in (False, True):
        spec = CatheterRodSpec(device="cpu", num_envs=2, vessel_enabled=False, rigid_bodies_enabled=mounted)
        cfg = configure(spec)
        sim = load_case(
            dict(sim=dict(device="cpu", envs=2, **cfg.sim), assets=cfg.assets, systems=cfg.systems),
            loaders=cfg.loaders,
            systems=cfg.systems_registry,
        )
        control = next(item for item in sim.systems if item.id == "catheter_control")
        assert control.root_mode == ("track" if mounted else "external_pose")
        assert control.target_mode == "absolute"
        assert np.allclose(control.rod.rest_len.numpy(), spec.segment_length_m)
        for _ in range(3):
            sim.step()
        assert np.isfinite(sim.scene.q.numpy()).all()


def test_native_patient_case_preserves_transform_radii_and_pins(write_patient_bundle):
    import numpy as np

    configure = native_configuration()
    from i4h_host.composition import load_case

    from i4h_arena.medical.catheter_spec import CatheterRodSpec

    points = np.float32([[0, 0, 0], [20, 0, 0], [40, 10, 0], [60, 10, 0]])
    edges = np.int32([[0, 1], [1, 2], [2, 3]])
    affine = np.array([[0.0, -1.0, 0.0, 0.1], [1.0, 0.0, 0.0, 0.2], [0.0, 0.0, 1.0, 0.3], [0.0, 0.0, 0.0, 1.0]])
    affine[:3, 3] = [0.1, 0.2, 0.3]
    manifest = write_patient_bundle(
        np.zeros((3, 3, 3)), np.eye(4), centerline_scan=(points, edges, np.full(4, 5.0)), world_from_scan_m=affine
    )
    spec = CatheterRodSpec(device="cpu", num_envs=2, patient_twin_manifest=str(manifest))
    cfg = configure(spec)
    sim = load_case(
        dict(sim=dict(device="cpu", envs=2, **cfg.sim), assets=cfg.assets, systems=cfg.systems),
        loaders=cfg.loaders,
        systems=cfg.systems_registry,
    )
    wall = sim.scene.body("lumen")
    np.testing.assert_allclose(wall.tree.positions[0], points @ affine[:3, :3].T * 0.001 + affine[:3, 3], atol=1e-7)
    np.testing.assert_allclose(wall.tree.radii, 0.005)
    np.testing.assert_array_equal(sim.scene.field("inv_mass", wall).numpy()[:, [0, -1]], 0)
    before = sim.scene.field("q", wall).numpy().copy()
    for _ in range(3):
        sim.step()
    np.testing.assert_array_equal(sim.scene.field("q", wall).numpy()[:, [0, -1]], before[:, [0, -1]])
    assert np.isfinite(sim.scene.q.numpy()).all()


def test_a_twin_in_pieces_walls_only_the_route_piece(write_patient_bundle, caplog):
    # NVBug 7198901: a twin built with --allow-disconnected-centerline keeps a piece the route cannot
    # reach. The loader seeded it on its own, with no arc length from the root; like the legacy
    # solver, the wall is now built from the route's piece, rooted at the route's start.
    import logging

    import numpy as np

    configure = native_configuration()
    from i4h_host.composition import load_case

    from i4h_arena.medical.catheter_spec import CatheterRodSpec
    from i4h_arena.medical.patient_twin import PatientTwin

    off_route = [[0, 0, 200], [0, 0, 215], [0, 0, 230]]
    route = [[0, 0, 0], [0, 0, 20], [10, 0, 40], [10, 0, 60]]
    points = np.float32(off_route + route)
    edges = np.int32([[0, 1], [1, 2], [3, 4], [4, 5], [5, 6]])
    radii = np.float32([4, 4, 4, 5, 6, 7, 8])
    manifest = write_patient_bundle(np.zeros((3, 3, 3)), np.eye(4), centerline_scan=(points, edges, radii))
    spec = CatheterRodSpec(device="cpu", num_envs=1, patient_twin_manifest=str(manifest))
    with caplog.at_level(logging.WARNING):
        cfg = configure(spec)
    assert "leaves out 3 nodes the route cannot reach, 140.4 mm away at the nearest" in caplog.text
    sim = load_case(
        dict(sim=dict(device="cpu", envs=1, **cfg.sim), assets=cfg.assets, systems=cfg.systems),
        loaders=cfg.loaders,
        systems=cfg.systems_registry,
    )
    tree = sim.scene.body("lumen").tree
    world = np.asarray(cfg.assets["lumen"]["points"])
    np.testing.assert_allclose(tree.positions[0], world, atol=1e-7)
    assert len(world) == 4 and tree.root.tolist() == [0]
    np.testing.assert_allclose(tree.radii[0], np.float32([5, 6, 7, 8]) * 0.001)
    assert np.isfinite(tree.root_arc).all()
    twin = PatientTwin.load(manifest)
    np.testing.assert_allclose(world, twin.patient_mm_to_world(twin.centerline().points_mm[3:]), atol=1e-6)


def test_the_route_piece_starts_its_edges_at_the_root():
    # add_lumen pins segment 0, so segment 0 must touch the root even when the route's start is not
    # the piece's lowest node index (here node 2, the lowest end).
    import numpy as np

    from i4h_arena.envcfg.endoluminal_navigation.numerical import route_piece

    points = np.float32([[0, 0, 50], [0, 0, 40], [0, 0, 0], [0, 0, 99], [0, 0, 120]])
    edges = np.int64([[0, 1], [1, 2], [3, 4]])
    kept_points, kept_edges, kept_radii, dropped, _ = route_piece(points, edges, np.float32([1, 2, 3, 4, 5]))
    assert dropped == 2
    np.testing.assert_array_equal(kept_points[:, 2], [0, 50, 40])
    np.testing.assert_array_equal(kept_radii, [3, 1, 2])
    np.testing.assert_array_equal(kept_edges, [[0, 2], [2, 1]])


def test_the_route_piece_root_is_the_route_start_despite_a_zero_length_edge():
    # The route's start (node 0) also has a zero-length edge to its duplicate (node 3). The route
    # does not count that edge, so node 0 is its lowest endpoint; the lumen root must be node 0 too,
    # not the piece's other end (node 2).
    import numpy as np

    from i4h_arena.envcfg.endoluminal_navigation.numerical import route_piece

    points = np.float32([[0, 0, 0], [0, 0, 10], [0, 0, 20], [0, 0, 0], [0, 0, 100], [0, 0, 110]])
    edges = np.int64([[0, 1], [1, 2], [0, 3], [3, 1], [4, 5]])
    kept_points, kept_edges, kept_radii, dropped, gap_mm = route_piece(points, edges, np.float32([1, 2, 3, 4, 5, 6]))
    assert dropped == 2
    assert gap_mm == 80.0
    assert kept_points[0, 2] == 0
    np.testing.assert_array_equal(kept_radii, [1, 2, 3, 4])
    assert 0 in kept_edges[0]


def test_a_duplicated_node_on_the_route_piece_does_not_cut_it():
    # The chain A-B=B'-C-D has a duplicated node and a separate piece far above; the route's piece
    # is the whole chain, not the part below the duplicate.
    import numpy as np

    from i4h_arena.envcfg.endoluminal_navigation.numerical import route_piece

    z = [0, 10, 10, 20, 30, 130, 140]
    points = np.float32([[0, 0, value] for value in z])
    edges = np.int64([[0, 1], [1, 2], [2, 3], [3, 4], [5, 6]])
    kept_points, _, _, dropped, gap_mm = route_piece(points, edges, np.ones(7, np.float32))
    assert dropped == 2
    assert len(kept_points) == 5
    assert gap_mm == 100.0


def test_a_zero_length_edge_does_not_split_a_connected_centerline():
    # A duplicated node (zero-length edge) is a connection, not a gap: the twin is not cut there.
    import numpy as np

    from i4h_arena.envcfg.endoluminal_navigation.numerical import route_piece

    points = np.float32([[0, 0, 0], [0, 0, 10], [0, 0, 10], [0, 0, 20], [0, 0, 30]])
    edges = np.int64([[0, 1], [1, 2], [2, 3], [3, 4]])
    kept_points, kept_edges, _, dropped, _ = route_piece(points, edges, np.ones(5, np.float32))
    assert dropped == 0
    np.testing.assert_array_equal(kept_points, points)
    np.testing.assert_array_equal(kept_edges, edges)


def test_a_connected_centerline_reaches_the_lumen_unchanged():
    import numpy as np

    from i4h_arena.envcfg.endoluminal_navigation.numerical import route_piece

    points = np.float32([[0, 0, 30], [0, 0, 0], [0, 0, 60], [10, 0, 40]])
    edges = np.int64([[1, 0], [0, 2], [0, 3]])
    radii = np.float32([1, 2, 3, 4])
    kept_points, kept_edges, kept_radii, dropped, _ = route_piece(points, edges, radii)
    assert dropped == 0
    np.testing.assert_array_equal(kept_points, points)
    np.testing.assert_array_equal(kept_edges, edges)
    np.testing.assert_array_equal(kept_radii, radii)


def test_a_repeating_patient_list_loads_each_patient_once():
    from i4h_arena.envcfg.endoluminal_navigation.numerical import anatomy_period

    assert anatomy_period(["a"] * 4) == 1
    assert anatomy_period(["a", "b", "a", "b"]) == 2
    assert anatomy_period(["a", "b", "c", "a", "b", "c"]) == 3
    assert anatomy_period(["a", "b", "b", "a"]) == 4


@pytest.mark.parametrize("oblique", [False, True])
def test_a_patient_per_environment_reaches_the_numerical_solver(write_patient_bundle, monkeypatch, oblique):
    import numpy as np
    from i4h_host.composition import load_case

    from i4h_arena.envcfg.endoluminal_navigation.numerical import NumericalCatheterEmbodiment, component_configuration

    straight = np.float32([[0, 0, 0], [0, 0, 100], [0, 0, 200], [0, 0, 300]])
    bent = np.float32([[0, 0, 0], [0, 0, 80], [0, 0, 160], [20, 0, 240], [40, 0, 330]])
    if oblique:
        bent = np.float32([[0, 0, 0], [1, 2, 4], [40, 80, 160], [60, 120, 240], [80, 160, 320]])
    shift = np.eye(4)
    shift[:3, 3] = [0.05, 0.0, 0.0]
    manifests = [
        str(
            write_patient_bundle(
                np.zeros((3, 3, 3)),
                np.eye(4),
                name="straight",
                centerline_scan=(straight, np.int32([[0, 1], [1, 2], [2, 3]]), np.full(4, 5.0)),
            )
        ),
        str(
            write_patient_bundle(
                np.zeros((3, 3, 3)),
                np.eye(4),
                name="bent",
                world_from_scan_m=shift,
                centerline_scan=(bent, np.int32([[0, 1], [1, 2], [2, 3], [3, 4]]), np.full(5, 6.0)),
            )
        ),
    ]
    embodiment = NumericalCatheterEmbodiment(patient_twin_manifest=manifests * 2)
    spec = embodiment.rod_spec
    spec.device = "cpu"
    assert len({anatomy.length_m for anatomy in spec.env_anatomies}) == 2
    overrides = {
        "I4H_CATHETER_CONTACT_ITERATIONS": "3",
        "I4H_CATHETER_VESSEL_SWEEPS": "2",
        "I4H_CATHETER_VESSEL_PRE_SWEEPS": "0",
        "I4H_CATHETER_CONTAINMENT_PASSES": "3",
    }
    for name, value in overrides.items():
        monkeypatch.setenv(name, value)
    cfg = component_configuration(spec)
    assert len(cfg.assets["catheter"]["variants"]) == 2 and len(cfg.assets["lumen"]["variants"]) == 2
    sim = load_case(
        dict(sim=dict(device="cpu", envs=4, **cfg.sim), assets=cfg.assets, systems=cfg.systems),
        loaders=cfg.loaders,
        systems=cfg.systems_registry,
    )
    catheter, wall = sim.scene.body("catheter"), sim.scene.body("lumen")
    assert wall.variant_of_env.tolist() == [0, 1, 0, 1] and wall.tree.positions.shape[1] == 6
    roots = sim.scene.field("q", catheter).numpy()[:, 0]
    np.testing.assert_allclose(roots, spec.env_origins_world_m(), atol=1e-6)
    assert not np.allclose(roots[0], roots[1])
    control = next(item for item in sim.systems if item.id == "catheter_control")
    assert np.allclose(control.rod.rest_len.numpy(), spec.env_segment_lengths_m()[:2, None])
    for _ in range(3):
        sim.step()
    assert np.isfinite(sim.scene.q.numpy()).all()
    # Recording reads the active solver even after launch overrides are removed.
    for name in overrides:
        monkeypatch.delenv(name)
    next(system for system in sim.systems if system.id == "rod").young.assign(np.float32([1e9, 2e9, 1e9, 2e9]))
    # Reconstruct a selected mixed-patient episode alone, keeping its padded
    # state layout and identity independent of the other batch patients.
    from types import SimpleNamespace

    from i4h_arena.medical import navigation_continuation as continuation
    from i4h_arena.medical.catheter_spec import CatheterRodSpec

    def host(own_spec, own_sim):
        sensor = SimpleNamespace(cfg=SimpleNamespace(to_dict=lambda: {"backend": "synthetic"}))
        return SimpleNamespace(
            num_envs=own_spec.num_envs,
            i4h=SimpleNamespace(scene=own_sim.scene, physics=own_sim.physics, systems=own_sim.systems),
            scene={"fluoroscopy": sensor},
            cfg=SimpleNamespace(
                navigation_rod_spec=own_spec,
                sim=SimpleNamespace(physics=SimpleNamespace(solver_cfg=SimpleNamespace(mounts=None))),
            ),
        )

    monkeypatch.setattr(continuation, "_source_identity", lambda env: np.array([1, 2, 3], np.uint8))
    mixed_host = host(spec, sim)
    values = continuation.episode_configuration(mixed_host, 1)
    assert values["contact_coupling_iterations"] == 3
    assert values["vessel_sweeps"] == 2
    assert values["vessel_pre_sweeps"] == 0
    assert values["containment_passes"] == 3
    values.pop("patient_twin_sha256")
    selected_spec = CatheterRodSpec(device="cpu", **json.loads(json.dumps(values)))
    own = component_configuration(selected_spec)
    selected = load_case(
        dict(sim=dict(device="cpu", envs=1, **own.sim), assets=own.assets, systems=own.systems),
        loaders=own.loaders,
        systems=own.systems_registry,
    )
    from i4h_arena.medical.navigation_parameters import restore as restore_parameters

    restore_parameters(selected.scene, selected_spec.model_parameters)
    selected.prepare()
    original_config = json.loads(json.dumps(continuation.episode_configuration(mixed_host, 1)))
    replay_config = json.loads(json.dumps(continuation.episode_configuration(host(selected_spec, selected), 0)))
    assert {
        key: (value, replay_config[key]) for key, value in original_config.items() if value != replay_config[key]
    } == {}
    np.testing.assert_array_equal(
        continuation.configuration_identity(mixed_host)[1],
        continuation.configuration_identity(host(selected_spec, selected))[0],
    )
    bundle = sim.solver.continuation.export_worlds([1])
    selected.solver.continuation.import_worlds(bundle, [0])
    for name in ("catheter", "lumen"):
        np.testing.assert_array_equal(
            selected.scene.field("q", selected.scene.body(name)).numpy()[0],
            sim.scene.field("q", sim.scene.body(name)).numpy()[1],
        )


def test_free_numerical_default_reaches_the_solver_and_asset(write_patient_bundle, monkeypatch):
    import numpy as np

    from i4h_arena.envcfg.endoluminal_navigation.numerical import (
        NumericalCatheterEmbodiment,
        NumericalFrankaCatheterEmbodiment,
        component_configuration,
    )
    from i4h_arena.medical.catheter_spec import CatheterRodSpec

    points = np.float32([[0, 0, 0], [0, 0, 100], [0, 0, 200], [0, 0, 300]])
    manifest = write_patient_bundle(
        np.zeros((3, 3, 3)),
        np.eye(4),
        centerline_scan=(points, np.int32([[0, 1], [1, 2], [2, 3]]), np.full(4, 5.0)),
    )
    monkeypatch.delenv("I4H_CATHETER_CONTACT_ITERATIONS", raising=False)
    assert CatheterRodSpec().contact_coupling_iterations == 32
    for embodiment_type, expected in (
        (NumericalCatheterEmbodiment, 16),
        (NumericalFrankaCatheterEmbodiment, 8),
    ):
        embodiment = embodiment_type(patient_twin_manifest=str(manifest))
        assert component_configuration(embodiment.rod_spec).sim["iterations"] == expected
        assert embodiment.scene_config.catheter.rod_spec.contact_coupling_iterations == expected
        monkeypatch.setenv("I4H_CATHETER_CONTACT_ITERATIONS", "32")
        assert component_configuration(embodiment.rod_spec).sim["iterations"] == 32
        monkeypatch.delenv("I4H_CATHETER_CONTACT_ITERATIONS")


def test_selected_patient_keeps_recorded_rest_shape_under_different_launch_override(monkeypatch):
    from dataclasses import replace

    import numpy as np

    from i4h_arena.envcfg.endoluminal_navigation.numerical import component_configuration, resolved_geometry_spec
    from i4h_arena.medical.catheter_spec import CatheterRodSpec

    spec = CatheterRodSpec(
        num_segments=12,
        length_m=0.3,
        vessel_enabled=False,
        initial_path_world_m=((0.0, 0.0, 0.0), (0.15, 0.0, 0.0), (0.15, 0.2, 0.0)),
    )
    monkeypatch.setenv("I4H_CATHETER_REST_CURVATURE", "0.5")
    expected = component_configuration(spec).assets["catheter"]["rest_curvature"]
    assert np.any(expected)
    recorded = replace(resolved_geometry_spec(spec), model_parameters={})
    monkeypatch.setenv("I4H_CATHETER_REST_CURVATURE", "0")
    np.testing.assert_array_equal(component_configuration(recorded).assets["catheter"]["rest_curvature"], expected)
