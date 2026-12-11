# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Physical action contract exercised through the shared drive implementation, without Isaac."""

import ast
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from i4h_arena.embodiments._action_guard import refuse_non_finite_action  # noqa: E402
from i4h_arena.medical.catheter_drive import RouteRailedIntroducer  # noqa: E402

EMBODIMENTS = Path(__file__).parents[1] / "i4h_arena/embodiments"


def _term_methods(module: str, class_name: str, names: tuple[str, ...]) -> type:
    """``class_name``'s ``names`` methods from ``module``, as a plain class that needs no Isaac."""
    source = EMBODIMENTS / module
    tree = ast.parse(source.read_text())
    original = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    methods = [node for node in original.body if isinstance(node, ast.FunctionDef) and node.name in names]
    defaults = [
        ast.Assign(targets=[node.target], value=node.value)
        for node in original.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.value, ast.Constant)
    ]
    cls = ast.ClassDef(name=class_name, bases=[], keywords=[], body=defaults + methods, decorator_list=[])
    namespace = {"torch": torch, "refuse_non_finite_action": refuse_non_finite_action, "Sequence": Sequence}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(source), "exec"), namespace)
    return namespace[class_name]


def test_decimated_actions_integrate_once_per_physics_tick_and_hold_limits():
    drive = _term_methods("catheter.py", "CatheterVelocityAction", ("apply_actions", "process_actions", "_feed"))()
    drive._env = SimpleNamespace(physics_dt=1 / 120, step_dt=1 / 30)
    drive.cfg = SimpleNamespace(
        max_insertion_velocity_mps=0.06, max_rotation_rate_radps=1.5, max_tip_bend_rate_radps=1.5, max_tip_bend_rad=1.5
    )
    drive._raw_actions = torch.zeros(2, 3)
    drive._processed_actions = torch.zeros_like(drive._raw_actions)
    drive._tip_bend_angle = torch.zeros(2)
    drive._rail = RouteRailedIntroducer(torch.tensor([[0.0, 0, 0], [0.1, 0, 0]]), 2)
    poses = []
    drive._asset = SimpleNamespace(
        place_proximal=lambda position, quat, spent, dt: poses.append(position.clone()), set_tip_bend=lambda angle: None
    )
    for _ in range(30):
        drive.process_actions(torch.tensor([[10.0, 10.0, 10.0], [-10.0, -10.0, -10.0]]))
        for _ in range(4):
            drive.apply_actions()
    torch.testing.assert_close(poses[-1][:, 0], torch.tensor([0.06, 0.0]))
    torch.testing.assert_close(drive._tip_bend_angle, torch.tensor([1.5, -1.5]))
    for _ in range(120):
        drive.apply_actions()
    torch.testing.assert_close(poses[-1][:, 0], torch.tensor([0.1, 0.0]))
    torch.testing.assert_close(drive._tip_bend_angle, torch.tensor([1.5, -1.5]))


@pytest.mark.parametrize(("render_interval", "written_at"), [(4, [4, 8]), (2, [2, 4, 6, 8])])
def test_the_carm_integrates_every_substep_but_writes_its_pose_only_when_read(render_interval, written_at):
    carm = _term_methods("catheter.py", "CArmOrbitAction", ("apply_actions", "_pose_is_read_after_this_substep"))()
    carm._env = SimpleNamespace(
        physics_dt=0.25,
        _sim_step_counter=0,
        cfg=SimpleNamespace(decimation=4, sim=SimpleNamespace(render_interval=render_interval)),
    )
    carm.cfg = SimpleNamespace(min_orbit_angle_rad=-10.0, max_orbit_angle_rad=10.0)
    carm._angle_rad = torch.zeros(1)
    carm._processed_actions = torch.ones(1, 1)
    written = []
    carm._write_pose = lambda: written.append((carm._env._sim_step_counter, float(carm._angle_rad)))
    for _ in range(8):
        carm._env._sim_step_counter += 1
        carm.apply_actions()
    assert written == [(step, step * 0.25) for step in written_at]


_LIMITS = SimpleNamespace(
    max_insertion_velocity_mps=0.06,
    max_rotation_rate_radps=1.5,
    max_tip_bend_rate_radps=1.5,
    max_orbit_rate_radps=0.6,
)


@pytest.mark.parametrize(
    ("module", "class_name", "width", "term"),
    [
        ("catheter.py", "CatheterVelocityAction", 3, "catheter"),
        ("franka_catheter.py", "ArmDrivenCatheterAction", 3, "arm-driven catheter"),
        ("catheter.py", "CArmOrbitAction", 1, "C-arm orbit"),
    ],
)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_a_non_finite_action_is_refused_at_its_step(module, class_name, width, term, bad):
    term_cls = _term_methods(module, class_name, ("process_actions",))
    action = term_cls()
    action.cfg = _LIMITS
    action._env = SimpleNamespace(episode_length_buf=torch.tensor([4, 10]))
    action._raw_actions = torch.zeros(2, width)
    action._processed_actions = torch.zeros(2, width)

    finite = torch.full((2, width), 0.01)
    action.process_actions(finite)
    torch.testing.assert_close(action._processed_actions, finite)

    commands = finite.clone()
    commands[1, 0] = bad
    with pytest.raises(RuntimeError, match=rf"^step 10 \(env 1\): non-finite {term} action \[{bad}"):
        action.process_actions(commands)
    # Nothing of the refused action reaches the buffers the physics step reads.
    torch.testing.assert_close(action._processed_actions, finite)
    torch.testing.assert_close(action._raw_actions, finite)


def _carm(writes: list) -> object:
    carm = _term_methods(
        "catheter.py",
        "CArmOrbitAction",
        ("process_actions", "apply_actions", "_pose_is_read_after_this_substep", "reset"),
    )()
    carm.cfg = SimpleNamespace(
        max_orbit_rate_radps=0.6, min_orbit_angle_rad=-0.5, max_orbit_angle_rad=1.5, initial_orbit_angle_rad=0.7
    )
    carm._env = SimpleNamespace(physics_dt=0.25)
    carm._raw_actions = torch.zeros(2, 1)
    carm._processed_actions = torch.zeros(2, 1)
    carm._angle_rad = torch.full((2,), 0.7)
    carm._write_pose = lambda: writes.append(carm._angle_rad.clone())
    return carm


def test_a_still_carm_writes_its_pose_once_and_an_orbiting_one_every_substep():
    writes = []
    carm = _carm(writes)

    carm.process_actions(torch.zeros(2, 1))
    for _ in range(4):
        carm.apply_actions()
    carm.process_actions(torch.zeros(2, 1))
    carm.apply_actions()
    # The first still step still writes once: the pose before it may not be on the stage.
    assert len(writes) == 1

    carm.process_actions(torch.tensor([[0.0], [0.4]]))
    for _ in range(4):
        carm.apply_actions()
    assert len(writes) == 5
    torch.testing.assert_close(writes[-1], torch.tensor([0.7, 1.1]))

    carm.process_actions(torch.zeros(2, 1))
    for _ in range(4):
        carm.apply_actions()
    assert len(writes) == 5


def test_a_carm_writes_only_a_stale_pose_and_only_on_a_substep_that_reads_it():
    writes = []
    carm = _carm(writes)
    carm._env = SimpleNamespace(
        physics_dt=0.25, _sim_step_counter=0, cfg=SimpleNamespace(decimation=4, sim=SimpleNamespace(render_interval=4))
    )

    def control_step(rate: float) -> list[int]:
        carm.process_actions(torch.full((2, 1), rate))
        written_at = []
        for _ in range(4):
            carm._env._sim_step_counter += 1
            before = len(writes)
            carm.apply_actions()
            if len(writes) > before:
                written_at.append(carm._env._sim_step_counter)
        return written_at

    # The first still step writes the initial pose once, on the substep that reads it.
    assert control_step(0.0) == [4]
    assert control_step(0.0) == []
    assert control_step(0.4) == [12]
    torch.testing.assert_close(writes[-1], torch.full((2,), 1.1))
    assert control_step(0.0) == []


def test_a_reset_carm_writes_again_on_its_next_substep():
    writes = []
    carm = _carm(writes)
    carm.cfg.initial_orbit_angle_rad = 2.0
    carm.process_actions(torch.zeros(2, 1))
    carm.apply_actions()
    carm.reset()
    carm.process_actions(torch.zeros(2, 1))
    carm.apply_actions()
    carm.apply_actions()
    # The reset writes the unclamped angle; the substep after it writes the clamped one.
    torch.testing.assert_close(writes[-2], torch.full((2,), 2.0))
    torch.testing.assert_close(writes[-1], torch.full((2,), 1.5))
    assert len(writes) == 3


@pytest.mark.parametrize(("actions", "nonzero"), [([[0.0], [0.0]], False), ([[0.0], [-0.1]], True)])
def test_the_guard_reports_whether_any_action_is_nonzero(actions, nonzero):
    actions = torch.tensor(actions)
    assert refuse_non_finite_action(SimpleNamespace(), "C-arm orbit", actions, report_nonzero=True) is nonzero
    assert refuse_non_finite_action(SimpleNamespace(), "C-arm orbit", actions) is True


def test_the_refusal_still_names_the_action_without_an_episode_counter():
    with pytest.raises(RuntimeError, match=r"^step \? \(env 0\): non-finite catheter action \[nan, 0.0, 0.0\]"):
        refuse_non_finite_action(SimpleNamespace(), "catheter", torch.tensor([[float("nan"), 0.0, 0.0]]))
