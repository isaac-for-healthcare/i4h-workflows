# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Arena hosting of the shared STAR robot–tissue task."""

import copy

import isaaclab.sim as sim_utils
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
from isaaclab.managers import RecorderTerm, RecorderTermCfg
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
from i4h_arena.embodiments.recorders import action_state_recorders

STAR_ROOM_CAMERA_CFG = CameraCfg(
    prim_path="{ENV_REGEX_NS}/RoomCamera",
    offset=CameraCfg.OffsetCfg(
        pos=(0.62, -0.36, 0.62),
        rot=(0.791743, 0.372507, -0.276788, -0.395891),
        convention="ros",
    ),
    data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=12.0,
        focus_distance=100.0,
        horizontal_aperture=20.955,
        clipping_range=(0.01, 1.0e5),
    ),
    width=640,
    height=480,
    update_period=1 / 30.0,
)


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

    def get_recorder_term_cfg(self, record_trajectories=False):
        return action_state_recorders(super().get_recorder_term_cfg(record_trajectories))


class PokeDisplaySync(RecorderTerm):
    """Publish the current tissue after physics, before Lab renders cameras."""

    def record_post_physics_decimation_step(self):
        self._env.sync_poke_display()
        return None, None


@configclass
class PokeDisplayRecorderCfg:
    sync_poke_display: RecorderTermCfg = RecorderTermCfg(class_type=PokeDisplaySync)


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

    def get_recorder_term_cfg(self):
        return PokeDisplayRecorderCfg()


class CoupledPokeEnv(PokeRuntimeMixin, I4hHostMixin, IsaacLabArenaManagerBasedRLEnv):
    """Arena owns stepping; the shared mixin owns contact, IK and reset."""

    def __init__(self, *args, **kwargs):
        self.poke_display = None
        super().__init__(*args, **kwargs)
        from i4h_arena.assets.coupled_poke import PokeDisplay

        self.poke_display = PokeDisplay(self)
        target = self.reference_patch[0].detach().cpu().numpy()
        self.sim.set_camera_view(tuple(target + (0.9, -1.2, 0.7)), tuple(target))

    def sync_poke_display(self):
        if self.poke_display is not None:
            self.poke_display.update()

    def _reset_idx(self, env_ids):
        # PokeRuntimeMixin completes the physical restore before this returns.
        # Both explicit and automatic resets pass here, before reset renders/obs.
        super()._reset_idx(env_ids)
        self.sync_poke_display()


class CoupledPokeBuilder(ArenaEnvBuilder):
    def get_entry_point(self):
        return CoupledPokeEnv


def make_environment(name, profile, *, enable_cameras=True):
    authored, _ = configuration(profile, None)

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
        # Arena has already composed task policy and embodiment camera groups.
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
