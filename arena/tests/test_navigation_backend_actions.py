# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Physical action contract exercised through the shared drive implementation, without Isaac."""

import ast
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
    cls = ast.ClassDef(name=class_name, bases=[], keywords=[], body=methods, decorator_list=[])
    namespace = {"torch": torch, "refuse_non_finite_action": refuse_non_finite_action}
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


def test_the_refusal_still_names_the_action_without_an_episode_counter():
    with pytest.raises(RuntimeError, match=r"^step \? \(env 0\): non-finite catheter action \[nan, 0.0, 0.0\]"):
        refuse_non_finite_action(SimpleNamespace(), "catheter", torch.tensor([[float("nan"), 0.0, 0.0]]))
