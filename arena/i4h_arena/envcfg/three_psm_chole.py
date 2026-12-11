# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Arena adapter for the numerical three-PSM chole scene."""

import copy

from i4h_isaaclab.three_psm.config import NAMES, configuration, settings
from i4h_isaaclab.three_psm.env import ActionsCfg, ObservationsCfg, RewardsCfg, TerminationsCfg, ThreePSMEnv
from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnv
from isaaclab_arena.scene.scene import Scene as ArenaScene
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena.utils.physics_backend import PhysicsBackend

from i4h_arena.assets.config_asset import ConfigAsset
from i4h_arena.scenes.three_psm_chole import without_cavity


class ThreePSM(EmbodimentBase):
    registry_name = "three_psm"

    def __init__(self):
        super().__init__(enable_cameras=False)
        self.action_config = ActionsCfg()


class CholeTask(TaskBase):
    def __init__(self):
        super().__init__(episode_length_s=3600.0, task_description="Manipulate chole anatomy with three PSM arms.")

    def get_scene_cfg(self):
        return None

    def get_events_cfg(self):
        return None

    def get_mimic_env_cfg(self, arm_mode):
        return None

    def get_observation_cfg(self):
        return ObservationsCfg()

    def get_rewards_cfg(self):
        return RewardsCfg()

    def get_termination_cfg(self):
        return TaskTerminationCfg(timeout_s=3600.0)

    def get_metrics(self):
        return []


class ThreePSMArenaEnv(ThreePSMEnv, IsaacLabArenaManagerBasedRLEnv):
    """Use the shared three-arm dynamics in Arena's environment lifecycle."""

    def __init__(self, *args, **kwargs):
        self._geometry = None
        super().__init__(*args, **kwargs)
        if self.sim.has_gui:
            from i4h_isaaclab.three_psm.kit_geometry import KitGeometry

            self._geometry = KitGeometry(self)
            self._geometry.publish()

    def step(self, action):
        result = super().step(action)
        if self._geometry is not None:
            self._geometry.publish()
        return result

    def close(self):
        if self._geometry is not None:
            self._geometry.close()
            self._geometry = None
        return super().close()


class ThreePSMBuilder(ArenaEnvBuilder):
    def get_entry_point(self):
        return ThreePSMArenaEnv


def make_environment():
    authored, _ = configuration(settings())
    without_cavity(authored.sim.physics.solver_cfg.case)

    def configure(cfg):
        for field in ("one_way", "tool_orientations", "component_pose", "decimation", "episode_length_s"):
            setattr(cfg, field, copy.deepcopy(getattr(authored, field)))
        cfg.sim = copy.deepcopy(authored.sim)
        cfg.actions = ActionsCfg()
        cfg.observations = ObservationsCfg()
        cfg.rewards = RewardsCfg()
        cfg.terminations = TerminationsCfg()
        cfg.idle_action = [0.0] * 24
        cfg.task_progress = None
        return cfg

    assets = [ConfigAsset("i4h", copy.deepcopy(authored.scene.i4h))]
    assets.extend(ConfigAsset(name, copy.deepcopy(getattr(authored.scene, name))) for name in NAMES)
    env = IsaacLabArenaEnvironment(
        name="three_psm_chole",
        scene=ArenaScene(assets=assets),
        embodiment=ThreePSM(),
        task=CholeTask(),
        default_physics_backend=PhysicsBackend.NEWTON,
        env_cfg_callback=configure,
    )
    env.env_entry_point = ThreePSMArenaEnv
    return env
