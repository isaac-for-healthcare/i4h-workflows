# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Navigation's rigid configuration without loading Kit on the CPU."""


def native_configuration():
    from i4h_arena.envcfg.endoluminal_navigation.numerical import component_configuration

    return component_configuration


def test_native_free_and_mounted_cases_build_with_upstream_apis():
    import numpy as np

    configure = native_configuration()
    from i4h_host.composition import load_case

    from i4h_arena.medical.newton_catheter_physics import CatheterRodSpec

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

    from i4h_arena.medical.newton_catheter_physics import CatheterRodSpec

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

    from i4h_arena.medical.newton_catheter_physics import CatheterRodSpec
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
    assert len(world) == 4 and tree.root == 0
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


def test_free_numerical_default_reaches_the_solver_and_asset(write_patient_bundle, monkeypatch):
    import numpy as np

    from i4h_arena.envcfg.endoluminal_navigation.numerical import (
        NumericalCatheterEmbodiment,
        NumericalFrankaCatheterEmbodiment,
        component_configuration,
    )
    from i4h_arena.medical.newton_catheter_physics import CatheterRodSpec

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
