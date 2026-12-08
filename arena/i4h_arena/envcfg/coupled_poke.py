# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Arena hosting of the shared STAR robot–tissue task."""

import copy
from dataclasses import replace

from i4h_isaaclab.coupled_poke.task import (
    ActionsCfg,
    ObservationsCfg,
    PokeRuntimeMixin,
    RewardsCfg,
    TerminationsCfg,
    configuration,
)
from i4h_isaaclab.manager import I4hHostMixin
from isaaclab.assets import ArticulationCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnv
from isaaclab_arena.scene.scene import Scene as ArenaScene
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena.utils.cameras import ArenaCameraCfg
from isaaclab_arena.utils.physics_backend import PhysicsBackend

from i4h_arena.assets.config_asset import ConfigAsset
from i4h_arena.embodiments.star import STAR_ROOM_CAMERA_CFG


@configclass
class RobotSceneCfg:
    robot: ArticulationCfg = None


@configclass
class CamerasCfg(ArenaCameraCfg):
    room: CameraCfg = STAR_ROOM_CAMERA_CFG.copy()


class PokeStar(EmbodimentBase):
    registry_name = "star_poke"

    def __init__(self, robot, enable_cameras=True):
        super().__init__(enable_cameras=enable_cameras)
        self.scene_config = RobotSceneCfg(robot=robot)
        self.camera_config = CamerasCfg()
        self.camera_config.room.offset = CameraCfg.OffsetCfg(
            pos=(0.82, -0.5, 0.65),
            rot=(0.821324899, 0.201835756, -0.127331147, -0.518145266),
            convention="ros",
        )
        self.camera_config.set_use_tiled_camera(False)
        self.action_config = ActionsCfg()


class PokeTask(TaskBase):
    def __init__(self):
        super().__init__(
            episode_length_s=5.0, task_description="Indent the tissue patch by 3 mm and hold for 0.5 seconds."
        )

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
        return TaskTerminationCfg(timeout_s=5.0)

    def get_metrics(self):
        return []


class CoupledPokeEnv(PokeRuntimeMixin, I4hHostMixin, IsaacLabArenaManagerBasedRLEnv):
    """Arena owns stepping; the shared mixin owns contact, IK and reset."""

    def __init__(self, *args, **kwargs):
        self.poke_display = None
        cfg = args[0] if args else kwargs.get("cfg")
        if cfg is not None and cfg.profile == "chole-1x":
            from i4h_isaaclab.coupled_poke.profiles import profile

            # The default rest-pose patch is buried after the cavity-free liver
            # settles. This surface patch is reachable in the settled fixture.
            kwargs["physical"] = replace(profile(cfg.profile), patch_ids=(1257, 1258, 1260, 1251))
        super().__init__(*args, **kwargs)
        from i4h_arena.assets.coupled_poke import PokeDisplay

        self.poke_display = PokeDisplay(self)
        target = self.reference_patch[0].detach().cpu().numpy()
        self.sim.set_camera_view(tuple(target + (0.9, -1.2, 0.7)), tuple(target))

    def step(self, actions):
        result = super().step(actions)
        self.poke_display.update()
        return result

    def reset(self, *args, **kwargs):
        result = super().reset(*args, **kwargs)
        if self.poke_display is not None:
            self.poke_display.update()
        return result


class CoupledPokeBuilder(ArenaEnvBuilder):
    def get_entry_point(self):
        return CoupledPokeEnv


def make_environment(name, profile, *, enable_cameras=True):
    authored, _ = configuration(profile, None)
    if profile == "chole-1x":
        # The scaled tissue settles below the original fixture; lower the STAR
        # base so its settled approach remains within the arm's workspace.
        authored.scene.robot.init_state.pos = (0.0, 0.0, -0.08)
        # Maintain tracking against the two-way contact reaction at life scale.
        authored.scene.robot.actuators["arm"].stiffness = 2000.0
        authored.scene.robot.actuators["arm"].damping = 100.0
        from i4h_arena.scenes.coupled_poke import remove_cavity

        remove_cavity(authored.sim.physics.solver_cfg.case)

    def configure(cfg):
        # Keep Arena's cameras, recorders and registration; share the task/physics.
        for field in (
            "robot_model",
            "one_way",
            "profile",
            "teleop",
            "decimation",
            "episode_length_s",
            "target_depth",
            "depth_tolerance",
            "max_depth",
            "max_tool_depth",
            "compute_final_obs",
        ):
            setattr(cfg, field, copy.deepcopy(getattr(authored, field)))
        cfg.sim.dt = authored.sim.dt
        cfg.sim.render_interval = authored.sim.render_interval
        cfg.sim.gravity = authored.sim.gravity
        cfg.sim.physics = copy.deepcopy(authored.sim.physics)
        cfg.terminations = TerminationsCfg()
        cfg.observations = ObservationsCfg()
        cfg.rewards = RewardsCfg()
        cfg.actions = ActionsCfg()
        cfg.idle_action = [0.0, 0.0, 0.0]
        cfg.task_progress = None
        cfg.viewer.eye = (1.0, -0.5, 0.85)
        cfg.viewer.lookat = (0.48, 0.15, 0.30)
        return cfg

    env = IsaacLabArenaEnvironment(
        name=name,
        scene=ArenaScene(
            assets=[
                ConfigAsset("i4h", copy.deepcopy(authored.scene.i4h)),
                ConfigAsset("probe_visual", copy.deepcopy(authored.scene.probe_visual)),
            ]
        ),
        embodiment=PokeStar(authored.scene.robot, enable_cameras=enable_cameras),
        task=PokeTask(),
        default_physics_backend=PhysicsBackend.NEWTON,
        env_cfg_callback=configure,
    )
    env.env_entry_point = CoupledPokeEnv
    return env
