# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mounted reset alignment and the controller target that must preserve it."""

import numpy as np
import pytest

from i4h_arena.medical.mounted_catheter import aligned_home, pose_error


def test_pose_error_uses_shortest_rotation_and_ignores_quaternion_sign():
    pose = np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.6, 0.8])
    opposite = pose.copy()
    opposite[3:] *= -1
    np.testing.assert_allclose(pose_error(pose, opposite), 0.0, atol=1e-14)
    actual = np.r_[pose[:3], 0.0, 0.0, np.sin(0.1), np.cos(0.1)]
    desired = np.r_[pose[:3], 0.0, 0.0, 0.0, 1.0]
    np.testing.assert_allclose(pose_error(actual, desired), [0.0, 0.0, 0.0, 0.0, 0.0, 0.2], atol=1e-14)


def test_alignment_solves_joints_and_horizontal_cart_shift():
    # A rotary mount with a vertical joint: cart translation supplies x/y while
    # the joints must supply height and orientation. FK rounds to production float32.
    def forward(q):
        angle = np.linalg.norm(q[1:])
        quat = np.r_[q[1:] * (np.sin(angle / 2) / angle) if angle else q[1:], np.cos(angle / 2)]
        return np.float32(np.r_[0.4, -0.3, q[0], quat])

    desired = forward(np.array([0.9, 0.2, -0.3, 0.4])).astype(float)
    desired[:2] += [0.08, -0.12]
    home = np.array([0.8, 0.01, -0.01, 0.01])
    before = home.copy()
    q, shift = aligned_home(forward, home, np.full(4, -2.0), np.full(4, 2.0), desired)
    mounted = forward(q).astype(float)
    mounted[:2] += shift
    assert np.linalg.norm(pose_error(mounted, desired)) < 1e-5
    np.testing.assert_array_equal(home, before)
    assert shift.shape == (2,)


def test_alignment_uses_joints_when_cart_clearance_limit_is_active():
    def forward(q):
        return np.r_[0.0, q[1], q[0], 0.0, 0.0, 0.0, 1.0]

    desired = [0.0, 0.12, 0.9, 0.0, 0.0, 0.0, 1.0]
    q, shift = aligned_home(forward, [0.8, 0.0], [0.0, -0.5], [1.0, 0.5], desired, shift_upper=(0.5, 0.03))
    mounted = forward(q)
    mounted[:2] += shift
    assert shift[1] <= 0.03
    assert q[1] >= 0.089
    assert np.linalg.norm(pose_error(mounted, desired)) < 1e-5


def test_unreachable_alignment_fails_instead_of_starting_with_a_misplaced_rod():
    def forward(q):
        return np.r_[0.0, 0.0, q[0], 0.0, 0.0, 0.0, 1.0]

    with pytest.raises(ValueError, match="Cannot align catheter mount"):
        aligned_home(forward, [0.5], [0.0], [1.0], [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0])


def test_numerical_controller_holds_aligned_flange_instead_of_legacy_approach():
    import torch

    from i4h_arena.envcfg.endoluminal_navigation.numerical import NumericalArmDrivenCatheterAction
    from i4h_arena.medical.catheter_drive import HolderApproach

    action = object.__new__(NumericalArmDrivenCatheterAction)
    action._approach = HolderApproach(1.0, 2, device="cpu")
    position = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    orientation = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    action._aim_at_the_introducer(position, orientation, torch.zeros_like(position), torch.ones_like(position))
    action._approach.advance(1.0)
    torch.testing.assert_close(action._approach.command_pos, position)
    torch.testing.assert_close(action._approach.command_quat, orientation)
    action._approach.reset([1])
    moved = position + 1
    action._aim_at_the_introducer(moved, orientation, position, position)
    action._approach.advance(1.0)
    torch.testing.assert_close(action._approach.command_pos[0], position[0])
    torch.testing.assert_close(action._approach.command_pos[1], moved[1])


def test_real_numerical_embodiment_and_reset_hook(write_patient_bundle, monkeypatch):
    from types import SimpleNamespace

    import torch
    import warp as wp

    from i4h_arena.embodiments.franka_catheter import introducer_hand_pose
    from i4h_arena.envcfg.endoluminal_navigation.numerical import (
        NumericalArmDrivenCatheterAction,
        NumericalFrankaCatheterEmbodiment,
        NumericalNavigationEnv,
        component_configuration,
        introducer_mount_offset,
    )
    from i4h_arena.medical import mounted_catheter

    twin = write_patient_bundle(
        np.zeros((4, 4, 4)),
        np.eye(4),
        centerline_scan=(
            np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 100.0], [0.0, 20.0, 200.0], [0.0, 25.0, 300.0]]),
            np.array([[0, 1], [1, 2], [2, 3]]),
            np.full(4, 10.0),
        ),
    )
    from i4h_arena.embodiments.franka_catheter import ArmDrivenCatheterAction

    assert issubclass(NumericalArmDrivenCatheterAction, ArmDrivenCatheterAction)
    embodiment = NumericalFrankaCatheterEmbodiment(patient_twin_manifest=str(twin))
    assert embodiment.action_config.catheter.class_type is NumericalArmDrivenCatheterAction
    assert embodiment.rod_spec.contact_coupling_iterations == 8
    for name in ("I4H_CATHETER_COUPLING", "I4H_CATHETER_COUPLING_ITERATIONS", "I4H_CATHETER_COUPLING_RELAXATION"):
        monkeypatch.delenv(name, raising=False)
    env_cfg = SimpleNamespace(sim=SimpleNamespace(), scene=SimpleNamespace(), events=SimpleNamespace())
    embodiment.tune_env_cfg(env_cfg)
    solver = env_cfg.sim.physics.solver_cfg
    assert solver.rigid_solver_cfg.integrator == "implicitfast"
    assert solver.coupling_mode == "two_way"
    # Coupling comes from the spec; the documented variables override it and
    # a malformed one fails here, naming itself, before the solver sees it.
    assert (solver.coupling_solver, solver.coupling_iterations, solver.coupling_relaxation) == (
        "sequential",
        2,
        "fixed",
    )
    embodiment.rod_spec.coupling_iterations = 3
    monkeypatch.setenv("I4H_CATHETER_COUPLING_RELAXATION", "aitken")
    tuned = SimpleNamespace(sim=SimpleNamespace(), scene=SimpleNamespace(), events=SimpleNamespace())
    embodiment.tune_env_cfg(tuned)
    tuned = tuned.sim.physics.solver_cfg
    assert (tuned.coupling_solver, tuned.coupling_iterations, tuned.coupling_relaxation) == ("sequential", 3, "aitken")
    monkeypatch.setenv("I4H_CATHETER_COUPLING_ITERATIONS", "2x")
    with pytest.raises(ValueError, match="I4H_CATHETER_COUPLING_ITERATIONS"):
        embodiment.tune_env_cfg(
            SimpleNamespace(sim=SimpleNamespace(), scene=SimpleNamespace(), events=SimpleNamespace())
        )
    monkeypatch.delenv("I4H_CATHETER_COUPLING_ITERATIONS")
    monkeypatch.delenv("I4H_CATHETER_COUPLING_RELAXATION")
    embodiment.rod_spec.coupling_iterations = 2
    assert solver.mounts["catheter"]["body"] == "panda_hand"
    assert env_cfg.events.reset_arm_to_home.mode == "reset"
    assert env_cfg.sim.dt == 1 / 120 and env_cfg.decimation == 4
    cfg = component_configuration(embodiment.rod_spec)
    assert cfg.sim["iterations"] == 8
    rod = cfg.assets["catheter"]
    offset = introducer_mount_offset(rod)
    points = torch.tensor(rod["startup_positions"])
    pos, quat = introducer_hand_pose(points[:1], points[1:2] - points[:1])
    mounted = wp.transform(wp.vec3(*pos[0].tolist()), wp.quat(*quat[0].tolist())) * wp.transform(*offset)
    np.testing.assert_allclose(mounted.p, points[0], atol=1e-6)
    np.testing.assert_allclose(np.abs(np.dot(mounted.q, rod["startup_frames"][0])), 1.0, atol=1e-6)
    calls = []
    monkeypatch.setattr(mounted_catheter, "align_mounted_arm", lambda env, ids: calls.append(ids))
    ids = torch.tensor([1], dtype=torch.int32)
    env = SimpleNamespace(cfg=SimpleNamespace(navigation_rod_spec=embodiment.rod_spec))
    NumericalNavigationEnv.i4h_after_reset(env, ids)
    assert calls == [ids]
    embodiment.rod_spec.rigid_bodies_enabled = False
    NumericalNavigationEnv.i4h_after_reset(env, ids)
    assert len(calls) == 1


def test_numerical_arm_supports_procedural_scene():
    from i4h_arena.envcfg.endoluminal_navigation.numerical import NumericalFrankaCatheterEmbodiment

    embodiment = NumericalFrankaCatheterEmbodiment()
    assert embodiment.rod_spec.rigid_bodies_enabled
    assert embodiment.rod_spec.patient_twin_manifest is None


@pytest.mark.parametrize("side", [-1, 1])
def test_reset_uses_real_newton_fk_full_mount_and_preserves_peer(monkeypatch, side):
    """Native CPU articulation, stubbed Lab writes; no copied production methods."""
    from types import SimpleNamespace as NS

    import newton
    import torch
    import warp as wp

    from i4h_arena.embodiments import franka_catheter
    from i4h_arena.medical.mounted_catheter import align_mounted_arm

    builder = newton.ModelBuilder()
    joints = []
    for i, axis in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0))):
        body = builder.add_link(label="test/panda_hand" if i == 6 else f"link{i}")
        add = builder.add_joint_prismatic if i < 3 else builder.add_joint_revolute
        joints.append(
            add(
                parent=i - 1,
                child=body,
                axis=axis,
                label=f"test/panda_joint{i+1}",
                parent_xform=wp.transform((0.0, side * 0.8, 1.0), wp.quat_identity())
                if i == 0
                else wp.transform_identity(),
                limit_lower=-2.0,
                limit_upper=2.0,
            )
        )
    builder.add_articulation(joints)
    template, builder = builder, newton.ModelBuilder()
    for _ in range(2):
        builder.add_world(template)
    model = builder.finalize(device="cpu")
    state = model.state()
    offset = ((0.03, -0.02, 0.2134), tuple(wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.65)))
    target = model.state()
    target.joint_q.assign(np.tile(np.float32([0.05, -side * 0.04, 0.07, 0.2, -0.1, 0.15, 0.1]), 2))
    newton.eval_fk(model, target.joint_q, target.joint_qd, target)
    p = target.body_q.numpy()[-1]
    desired = wp.transform(p[:3], p[3:]) * wp.transform(*offset)
    desired = np.r_[desired.p, desired.q]
    desired[:2] += [0.02, side * 0.02]
    root = torch.tensor([[0.0, side * 0.8, 1.0, 0.0, 0.0, 0.0, 1.0]] * 2)
    positions = torch.zeros((2, 7))
    positions[0] = 0.4
    calls = []
    carts = []

    def write(name, dest, key):
        def apply(**kwargs):
            assert kwargs["env_ids"].dtype == torch.int32
            calls.append(name)
            dest[kwargs["env_ids"]] = kwargs[key]

        return apply

    robot = NS(
        device="cpu",
        find_joints=lambda names, preserve_order: (list(range(7)), names),
        data=NS(default_joint_pos=NS(torch=torch.zeros((2, 7))), root_link_pose_w=NS(torch=root)),
    )
    robot.write_root_link_pose_to_sim_index = write("root", root, "root_pose")
    robot.write_joint_position_to_sim_index = write("joints", positions, "position")
    robot.write_joint_velocity_to_sim_index = lambda **kwargs: calls.append("velocity")
    robot.set_joint_position_target_index = lambda **kwargs: calls.append("targets")

    def placed(env, ids, values):
        calls.append("carts")
        carts.append(values)

    monkeypatch.setattr(franka_catheter, "place_arm_carts", placed)
    control = NS(
        id="catheter_control",
        rod=NS(body=NS(variant_of_env=np.zeros(2, np.int32))),
        track_start=wp.array([desired[:3]], dtype=wp.vec3, device="cpu"),
        base_orientation=wp.array([desired[3:]], dtype=wp.quat, device="cpu"),
    )
    env = NS(
        num_envs=2,
        scene={
            "robot": robot,
            "patient_table": NS(cfg=NS(init_state=NS(pos=(0, 0, 0)), spawn=NS(size=(2.0, 1.0, 0.1)))),
            "arm_cart": NS(cfg=NS(init_state=NS(pos=(0, side * 0.8, 0.5)), spawn=NS(size=(0.4, 0.4, 1.0)))),
        },
        cfg=NS(sim=NS(physics=NS(solver_cfg=NS(mounts={"catheter": {"offset": offset}})))),
        i4h=NS(
            physics=NS(model=model, state=state),
            systems=[control],
            reset=lambda ids: calls.append("rod"),
            initialize_particle_history=lambda ids: calls.append("history"),
        ),
        sim=NS(forward=lambda: calls.append("forward")),
    )
    ids = torch.tensor([1], dtype=torch.int32)
    peer = positions[0].clone()
    peer_root = root[0].clone()
    align_mounted_arm(env, ids)
    assert calls == ["carts", "root", "joints", "velocity", "targets", "forward", "rod", "history"]
    torch.testing.assert_close(positions[0], peer)
    torch.testing.assert_close(root[0], peer_root)
    assert abs(float(root[1, 1])) >= 0.71 - 1e-6
    assert float(root[1, 2]) == 1.0
    torch.testing.assert_close(root[1, 3:], torch.tensor([0.0, 0.0, 0.0, 1.0]))
    target.joint_q.assign(positions.numpy().reshape(-1))
    newton.eval_fk(model, target.joint_q, target.joint_qd, target)
    p = target.body_q.numpy()[-1]
    actual = wp.transform(p[:3], p[3:]) * wp.transform(*offset)
    actual = np.r_[actual.p, actual.q]
    actual[:2] += root[1, :2].numpy() - [0, side * 0.8]
    assert np.linalg.norm(pose_error(actual, desired)) < 1e-5
    cache = env._mounted_arm_alignment
    align_mounted_arm(env, ids)
    assert env._mounted_arm_alignment is cache and len(carts) == 1
    env.i4h.physics.model = builder.finalize(device="cpu")
    env.i4h.physics.state = env.i4h.physics.model.state()
    root[:, :3] = torch.tensor([0.0, side * 0.8, 1.0])
    align_mounted_arm(env, ids)
    assert env._mounted_arm_alignment[0] is env.i4h.physics.model and len(carts) == 2


def test_direct_older_dataset_replay_names_legacy_remedy():
    from i4h_arena.envcfg.endoluminal_navigation.numerical import NumericalNavigationEnv

    with pytest.raises(ValueError, match="requested numerical.*original compatible release"):
        NumericalNavigationEnv.reset_to(object(), {})


def test_vertical_access_has_a_valid_introducer_mount():
    import torch
    import warp as wp

    from i4h_arena.embodiments.franka_catheter import introducer_hand_pose
    from i4h_arena.envcfg.endoluminal_navigation.numerical import introducer_mount_offset

    points = torch.tensor([[0.0, 0.0, 0.7], [0.0, 0.0, 0.8]])
    position, quaternion = introducer_hand_pose(points[:1], points[1:] - points[:1])
    torch.testing.assert_close(quaternion.norm(dim=-1), torch.ones(1))
    assert torch.isfinite(position).all() and torch.isfinite(quaternion).all()
    rod = {"startup_positions": points.tolist(), "startup_frames": [[0.0, 0.0, 0.0, 1.0]] * 2}
    offset = introducer_mount_offset(rod)
    mounted = wp.transform(wp.vec3(*position[0].tolist()), wp.quat(*quaternion[0].tolist())) * wp.transform(*offset)
    np.testing.assert_allclose(mounted.p, points[0], atol=1e-6)
    np.testing.assert_allclose(np.abs(np.dot(mounted.q, rod["startup_frames"][0])), 1.0, atol=1e-6)
