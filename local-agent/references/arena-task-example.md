# A rule-based Arena Task, complete

Use this when a scene needs a Task, a success condition or a rule-based mode. The example makes a Unitree G1 walk to a table and stop beside it, in a scene `clinic_walk` whose table and G1 were baked by `scripts/apply_authored_snapshot.py`. Copy the four parts, rename them after your scene, and change the numbers to what the user asked for. `./run.sh clinic_walk --rule-based --episodes 1` then prints `1/1 episodes succeeded`.

Rules the parts follow:

- `TaskBase` has four abstract methods: `get_scene_cfg`, `get_termination_cfg`, `get_events_cfg` and `get_mimic_env_cfg`. Return `None` from the ones the Task does not need. Do not borrow the event or viewer configuration of another scene: its objects are not in yours.
- A condition is a function `(env, ...) -> torch.Tensor` of one boolean per environment, wrapped in `TerminationTermCfg`. `success` is a list of `CompletionCriteria`; `failures` is a dictionary of `TerminationTermCfg`. `timeout_s` ends the episode.
- The scene passes what the Task needs from `AUTHORED_ITEMS` to it, as `table_box(AUTHORED_ITEMS)` in part 3. The Task module never imports the scene: both importing each other ends in a circular import. If that happens, remove the import from the Task module, not the Task from the scene; without a Task the run measures no success.
- Positions in `env.scene[...].data` are world positions. Subtract `env.scene.env_origins` before comparing them with the scene's own values.
- G1's action is 43 joint targets, then forward, sideways and turning speed (3), base height (1) and torso roll, pitch and yaw (3). `HoldPolicy` fills all of them for standing still, so a walking policy changes only the three speeds. Speeds whose norm is below 0.05 make the robot stand.

## 1. The Task: `arena/i4h_arena/envcfg/clinic_walk.py`

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""G1 walks to the table and stops beside it."""

from __future__ import annotations

from typing import Any

import torch
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg

from i4h_arena.assets.authoring_catalog import authoring_asset
from i4h_arena.tensor_utils import to_torch


def table_box(items: tuple[dict[str, Any], ...]) -> tuple[float, float, float, float]:
    """The baked table's footprint ``(x_min, x_max, y_min, y_max)`` in the environment frame, for an unrotated table."""
    table = next(item for item in items if item.get("preset") == "surgical_table")
    width, depth, _ = authoring_asset("surgical_table").canonical_size_m
    x, y, _ = table["position_m"]
    return x - width / 2, x + width / 2, y - depth / 2, y + depth / 2


def to_nearest_edge(env: Any, box: tuple[float, float, float, float]) -> torch.Tensor:
    """The vector (x, y) from each robot's base to the nearest point of ``box``; its length is the distance."""
    base = (to_torch(env.scene["robot"].data.root_pos_w) - env.scene.env_origins)[:, :2]
    low, high = base.new_tensor((box[0], box[2])), base.new_tensor((box[1], box[3]))
    return torch.minimum(torch.maximum(base, low), high) - base


def stopped_at_table(
    env: Any, box: tuple[float, float, float, float], max_distance: float, max_speed: float
) -> torch.Tensor:
    """The robot is upright, within ``max_distance`` [m] of the nearest edge, and slower than ``max_speed`` [m/s]."""
    robot = env.scene["robot"].data
    near = to_nearest_edge(env, box).norm(dim=-1) <= max_distance
    still = to_torch(robot.root_lin_vel_w)[:, :2].norm(dim=-1) <= max_speed
    upright = to_torch(robot.projected_gravity_b)[:, 2] <= -0.9
    return near & still & upright


def fallen(env: Any, minimum_height: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """The robot's base is below ``minimum_height`` [m]; G1 stands with its base near 0.75 m."""
    return to_torch(env.scene[asset_cfg.name].data.root_pos_w)[:, 2] < minimum_height


class ClinicWalkTask(TaskBase):
    def __init__(self, box: tuple[float, float, float, float], episode_length_s: float = 40.0) -> None:
        super().__init__(episode_length_s=episode_length_s, task_description="Walk to the table and stop beside it.")
        self.box = box

    def get_scene_cfg(self) -> None:
        return None

    def get_events_cfg(self) -> None:
        return None

    def get_mimic_env_cfg(self, arm_mode: Any) -> None:
        return None

    def get_termination_cfg(self) -> TaskTerminationCfg:
        reached = TerminationTermCfg(
            func=stopped_at_table, params={"box": self.box, "max_distance": 0.3, "max_speed": 0.1}
        )
        fell = TerminationTermCfg(func=fallen, params={"minimum_height": 0.4, "asset_cfg": SceneEntityCfg("robot")})
        return TaskTerminationCfg(
            timeout_s=self.get_episode_length_s(),
            success=[CompletionCriteria(name="at_table", predicate_sequence=[reached])],
            failures={"fallen": fell},
        )
```

## 2. The policy: `arena/i4h_arena/policies/clinic_walk.py`

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Walk G1 to the table of the clinic_walk scene."""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import torch
from isaaclab_arena.assets.register import register_policy
from isaaclab_arena.policy.policy_base import PolicyBase, PolicyCfg

from i4h_arena.envcfg.clinic_walk import table_box, to_nearest_edge
from i4h_arena.policies.hold import HoldPolicy, HoldPolicyCfg
from i4h_arena.scenes.clinic_walk import AUTHORED_ITEMS
from i4h_arena.tensor_utils import to_torch


@dataclass
class ClinicWalkPolicyCfg(PolicyCfg):
    """Configure the walk to the table."""

    #: Stop walking at this distance [m] from the nearest edge, inside the Task's success distance.
    stop_distance: float = 0.22


@register_policy
class ClinicWalkPolicy(PolicyBase[ClinicWalkPolicyCfg]):
    """Turn towards the nearest table edge, walk to it, and stand."""

    name = "clinic_walk"

    def __init__(self, config: ClinicWalkPolicyCfg):
        super().__init__(config)
        self._hold = HoldPolicy(HoldPolicyCfg())
        self._box = table_box(AUTHORED_ITEMS)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self._hold.reset(env_ids)

    def get_action(self, env: gym.Env, observation) -> torch.Tensor:
        action = self._hold.get_action(env, observation).clone()
        env = env.unwrapped
        to_edge = to_nearest_edge(env, self._box)
        distance = to_edge.norm(dim=-1)
        x, y, z, w = to_torch(env.scene["robot"].data.root_quat_w).unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        turn = torch.atan2(to_edge[:, 1], to_edge[:, 0]) - yaw
        turn = torch.atan2(torch.sin(turn), torch.cos(turn))
        walking = distance > self.config.stop_distance
        facing = turn.abs() < 0.3
        # The action ends in forward, sideways, turning speed, base height, torso roll, pitch, yaw.
        action[:, -7] = torch.where(walking & facing, distance.clamp(0.2, 0.5), 0.0)
        action[:, -6] = 0.0
        action[:, -5] = torch.where(walking, turn.clamp(-0.5, 0.5), 0.0)
        return action
```

## 3. The scene: `arena/i4h_arena/scenes/clinic_walk.py`

In `build()`, replace `task=None` and import the Task beside the other imports of `build()`:

```python
from i4h_arena.envcfg.clinic_walk import ClinicWalkTask, table_box

task=ClinicWalkTask(table_box(AUTHORED_ITEMS)),
```

## 4. The modes: `workflows/hospital-automation-robotics/clinic_walk.yaml`

Edit the declaration `./scripts/create_blank_environment.py` made; do not add a second one. A rule-based mode names the policy class of part 2:

```yaml
modes:
  rule-based:
    policy: i4h_arena.policies.clinic_walk.ClinicWalkPolicy
```

A GR00T N1.6 mode uses Arena's own client, so it needs no policy file. No checkpoint is trained for a new scene, so it is `checkpoint: required`:

```yaml
  policy:
    server: {stack: gr00t_n16, task: clinic_walk}
    checkpoint: required
    policy: isaaclab_arena_gr00t.policy.gr00t_remote_closedloop_policy.Gr00tRemoteClosedloopPolicy
    args: [--policy_config_yaml_path, tasks/gr00t_n16/config/g1_locomanipulation.yaml]
```

Add `clinic_walk` to `TASKS` in `tasks/gr00t_n16/i4h_tasks/gr00t_n16/serve.py`, and its manifest beside `locomanip_push_cart.yaml` in `tasks/gr00t_n16/i4h_tasks/gr00t_n16/manifest/`: the same fields with this Task's `summary`, `prompt` and `train.output_dir`, and a `model` of only `embodiment_tag: new_embodiment`.

## Check it

```bash
./run.sh show clinic_walk --rule-based
./run.sh clinic_walk --rule-based --episodes 1
python3 scripts/run_tests.py --suite light
```

`1/1 episodes succeeded` is the proof. `0/1` means the simulation ran and the goal was not met: read the distance, the speed and the failure conditions before changing the code again.
