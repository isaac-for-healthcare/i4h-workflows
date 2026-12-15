# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Extension to the configuration for the Franka Emika robots.

From: Reference: https://github.com/frankaemika/franka_ros
The following configurations are available:

* :obj:`FRANKA_PANDA_CFG`: Franka Emika Panda robot with Panda hand
* :obj:`FRANKA_PANDA_HIGH_PD_CFG`: Franka Emika Panda robot with Panda hand with stiffer PD control

They are now extended by
* :obj:`FRANKA_PANDA_REALSENSE_CFG`: Franka Emika Panda robot with Panda hand and Intel Realsense camera


"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab_physx.sim.schemas import PhysxArticulationRootPropertiesCfg, PhysxRigidBodyPropertiesCfg

from i4h_arena.assets.constants import PANDA_USD

##
# Configuration
##

FRANKA_PANDA_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/panda_instanceable.usd",
        activate_contact_sensors=False,
        rigid_props=PhysxRigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=PhysxArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "panda_joint1": 0.0,
            "panda_joint2": -0.569,
            "panda_joint3": 0.0,
            "panda_joint4": -2.810,
            "panda_joint5": 0.0,
            "panda_joint6": 3.037,
            "panda_joint7": 0.741,
            "panda_finger_joint.*": 0.04,
        },
    ),
    actuators={
        "panda_shoulder": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[1-4]"],
            effort_limit_sim=87.0,
            stiffness=80.0,
            damping=4.0,
        ),
        "panda_forearm": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[5-7]"],
            effort_limit_sim=12.0,
            stiffness=80.0,
            damping=4.0,
        ),
        "panda_hand": ImplicitActuatorCfg(
            joint_names_expr=["panda_finger_joint.*"],
            effort_limit_sim=200.0,
            stiffness=2e3,
            damping=1e2,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)

NOHAND_FRANKA_PANDA = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/localhost/Library/ultrasound/assemblies/assembly.usd",
        activate_contact_sensors=False,
        rigid_props=PhysxRigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=PhysxArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "panda_joint1": 0.0,
            "panda_joint2": -0.569,
            "panda_joint3": 0.0,
            "panda_joint4": -2.810,
            "panda_joint5": 0.0,
            "panda_joint6": 3.037,
            "panda_joint7": 0.741,
        },
    ),
    actuators={
        "panda_shoulder": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[1-4]"],
            effort_limit_sim=87.0,
            stiffness=80.0,
            damping=4.0,
        ),
        "panda_forearm": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[5-7]"],
            effort_limit_sim=12.0,
            stiffness=80.0,
            damping=4.0,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)

FRANKA_PANDA_REALSENSE_CFG = FRANKA_PANDA_CFG.copy()

spawn = sim_utils.UsdFileCfg(
    usd_path="omniverse://localhost/Library/ultrasound/franka_realsense_no_world.usd",
    activate_contact_sensors=False,
    rigid_props=PhysxRigidBodyPropertiesCfg(
        disable_gravity=True,
        max_depenetration_velocity=5.0,
    ),
    articulation_props=PhysxArticulationRootPropertiesCfg(
        enabled_self_collisions=True,
        solver_position_iteration_count=8,
        solver_velocity_iteration_count=0,
    ),
)
FRANKA_PANDA_REALSENSE_CFG.spawn = spawn
FRANKA_PANDA_REALSENSE_CFG.actuators["panda_shoulder"].stiffness = 400.0
FRANKA_PANDA_REALSENSE_CFG.actuators["panda_shoulder"].damping = 80.0
FRANKA_PANDA_REALSENSE_CFG.actuators["panda_forearm"].stiffness = 400.0
FRANKA_PANDA_REALSENSE_CFG.actuators["panda_forearm"].damping = 80.0


FRANKA_PANDA_REALSENSE_ULTRASOUND_CFG = NOHAND_FRANKA_PANDA.copy()
spawn = sim_utils.UsdFileCfg(
    usd_path=PANDA_USD,
    activate_contact_sensors=True,
    rigid_props=PhysxRigidBodyPropertiesCfg(
        disable_gravity=True,
        max_depenetration_velocity=5.0,
    ),
    articulation_props=PhysxArticulationRootPropertiesCfg(
        enabled_self_collisions=True,
        solver_position_iteration_count=8,
        solver_velocity_iteration_count=0,
    ),
    semantic_tags=[("class", "robot")],
)
FRANKA_PANDA_REALSENSE_ULTRASOUND_CFG.spawn = spawn
FRANKA_PANDA_REALSENSE_ULTRASOUND_CFG.actuators["panda_shoulder"].stiffness = 400.0
FRANKA_PANDA_REALSENSE_ULTRASOUND_CFG.actuators["panda_shoulder"].damping = 80.0
FRANKA_PANDA_REALSENSE_ULTRASOUND_CFG.actuators["panda_forearm"].stiffness = 400.0
FRANKA_PANDA_REALSENSE_ULTRASOUND_CFG.actuators["panda_forearm"].damping = 80.0

# High PD Force Control
FRANKA_PANDA_HIGH_PD_FORCE_CFG = FRANKA_PANDA_CFG.copy()
FRANKA_PANDA_HIGH_PD_FORCE_CFG.spawn.rigid_props.disable_gravity = True
FRANKA_PANDA_HIGH_PD_FORCE_CFG.spawn.activate_contact_sensors = True
FRANKA_PANDA_HIGH_PD_FORCE_CFG.actuators["panda_shoulder"].stiffness = 400.0
FRANKA_PANDA_HIGH_PD_FORCE_CFG.actuators["panda_shoulder"].damping = 80.0
FRANKA_PANDA_HIGH_PD_FORCE_CFG.actuators["panda_forearm"].stiffness = 400.0
FRANKA_PANDA_HIGH_PD_FORCE_CFG.actuators["panda_forearm"].damping = 80.0


# ---- Franka ultrasound Arena embodiment -------------------------------------


import isaaclab.envs.mdp as _mdp  # noqa: E402
import torch as _torch  # noqa: E402
from isaaclab.controllers import DifferentialIKControllerCfg as _DifferentialIKControllerCfg  # noqa: E402
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg as _IKActionCfg  # noqa: E402
from isaaclab.managers import ObservationGroupCfg as _ObsGroup  # noqa: E402
from isaaclab.managers import ObservationTermCfg as _ObsTerm  # noqa: E402
from isaaclab.managers import SceneEntityCfg as _SceneEntityCfg  # noqa: E402
from isaaclab.markers.config import FRAME_MARKER_CFG as _FRAME_MARKER_CFG  # noqa: E402
from isaaclab.sensors import CameraCfg as _CameraCfg  # noqa: E402
from isaaclab.sensors import FrameTransformerCfg as _FrameTransformerCfg  # noqa: E402
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg as _OffsetCfg  # noqa: E402
from isaaclab.utils import configclass as _configclass  # noqa: E402
from isaaclab_arena.assets.register import register_asset as _register_asset  # noqa: E402
from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase as _EmbodimentBase  # noqa: E402
from isaaclab_arena.utils.cameras import ArenaCameraCfg as _ArenaCameraCfg  # noqa: E402

from i4h_arena.tensor_utils import quat_from_euler_degrees as _euler_to_quats  # noqa: E402

FRANKA_ULTRASOUND_READY_JOINT_POS = (
    0.22038573,
    -0.77819395,
    -0.19327030,
    -2.50321174,
    -0.13299505,
    1.74937165,
    0.11596330,
)

_FRANKA_SEMANTIC_MAPPING = {
    "class:table": (0, 255, 0, 255),
    "class:organ": (0, 0, 255, 255),
    "class:robot": (255, 255, 0, 255),
    "class:ground": (255, 0, 0, 255),
    "class:UNLABELLED": (0, 0, 0, 255),
}


@_register_asset
class FrankaUltrasoundEmbodiment(_EmbodimentBase):
    """Franka Panda + Realsense + ultrasound probe, IK-controlled on the TCP."""

    registry_name: str = "franka_ultrasound"
    tags: list[str] = ["embodiment", "franka", "ultrasound"]
    #: Merged into the scene's RTX settings by :meth:`i4h_arena.scenes.base.Scene.arena_environment`.
    rtx_settings = {"enable_translucency": True}

    def __init__(self, enable_cameras: bool = True, initial_pose=None):
        super().__init__(enable_cameras=enable_cameras, initial_pose=initial_pose)
        self.scene_config = _RobotSceneCfg()
        # Every episode starts with the probe pointing down above the phantom, the pose
        # the scan policies were trained from.
        self.scene_config.robot.init_state.joint_pos = {
            f"panda_joint{index}": value for index, value in enumerate(FRANKA_ULTRASOUND_READY_JOINT_POS, start=1)
        }
        self.camera_config = _CameraSceneCfg()
        # Arena's independent renderer supports RGB only; this rig also needs
        # depth and semantic segmentation from Isaac Lab's tiled renderer.
        self.camera_config.set_use_tiled_camera(True)
        self.action_config = _ActionsCfg()
        self.observation_config = _ObservationsCfg()
        if not self.enable_cameras:
            self.observation_config.policy.wrist = None
            self.observation_config.policy.room = None

    def tune_env_cfg(self, env_cfg):
        env_cfg.decimation = 4
        env_cfg.sim.dt = 1 / 200
        env_cfg.sim.render_interval = env_cfg.decimation
        return env_cfg

    def get_recorder_term_cfg(self, record_trajectories: bool = False):
        from i4h_arena.embodiments.recorders import action_state_recorders

        return action_state_recorders(super().get_recorder_term_cfg(record_trajectories))


class FrankaUltrasoundRLEmbodiment(FrankaUltrasoundEmbodiment):
    """Probe embodiment with flat, camera-free observations for online RL."""

    registry_name: str = "franka_ultrasound_rl"

    def __init__(self):
        super().__init__(enable_cameras=False)
        # Images and the phantom location belong to the visual scan policy, not
        # this low-dimensional reach objective.  The task contributes probe and
        # target poses in its own ``task_obs`` group.
        self.observation_config.policy.object_position = None
        self.observation_config.policy.joint_pos = None
        self.observation_config.policy.concatenate_terms = True
        # Bound one normalized action to a small Cartesian delta.  This keeps
        # early PPO exploration from commanding metre-scale IK jumps.
        self.action_config.arm_action.scale = 0.05


@_configclass
class _RobotSceneCfg:
    robot = FRANKA_PANDA_REALSENSE_ULTRASOUND_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    ee_frame: _FrameTransformerCfg = _FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
        debug_vis=False,
        visualizer_cfg=_FRAME_MARKER_CFG.replace(prim_path="/Visuals/FrameTransformer"),
        target_frames=[
            _FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/TCP",
                name="end_effector",
                offset=_OffsetCfg(pos=[0.0, 0.0, 0.0]),
            )
        ],
    )
    ee_to_us_transform: _FrameTransformerCfg = _FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/TCP",
        debug_vis=False,
        visualizer_cfg=_FRAME_MARKER_CFG.replace(prim_path="/Visuals/ee_to_us_transform"),
        target_frames=[
            _FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/TCP",
                name="ee_to_us_transform",
                offset=_OffsetCfg(
                    pos=[0.0, 0.0, 0.0],
                    rot=_euler_to_quats(_torch.tensor([0.0, 0.0, -90.0])),
                ),
            )
        ],
    )


@_configclass
class _CameraSceneCfg(_ArenaCameraCfg):
    wrist_camera: _CameraCfg = _CameraCfg(
        data_types=["rgb", "distance_to_image_plane", "semantic_segmentation"],
        prim_path="{ENV_REGEX_NS}/Robot/D405_rigid/D405/Camera_OmniVision_OV9782_Color",
        spawn=None,
        height=224,
        width=224,
        update_period=0.0,
        colorize_semantic_segmentation=True,
        semantic_segmentation_mapping=_FRANKA_SEMANTIC_MAPPING,
    )
    room_camera: _CameraCfg = _CameraCfg(
        prim_path="{ENV_REGEX_NS}/third_person_cam",
        update_period=0.0,
        height=224,
        width=224,
        data_types=["rgb", "distance_to_image_plane", "semantic_segmentation"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=12.0,
            focus_distance=100.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 1.0e5),
        ),
        offset=_CameraCfg.OffsetCfg(
            pos=(0.55942, 0.56039, 0.36243),
            rot=_euler_to_quats(_torch.tensor([248.0, 0.0, 180.0])),
            convention="ros",
        ),
        colorize_semantic_segmentation=True,
        semantic_segmentation_mapping=_FRANKA_SEMANTIC_MAPPING,
    )


@_configclass
class _ActionsCfg:
    arm_action: _IKActionCfg = _IKActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        body_name="TCP",
        controller=_DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
        scale=1.0,
        body_offset=_IKActionCfg.OffsetCfg(
            pos=[0.0, 0.0, 0.0],
            rot=_euler_to_quats(_torch.tensor([0.0, 0.0, 0.0])),
        ),
    )


from i4h_arena.envcfg.panda_phantom import object_position_in_robot_root_frame as _object_position  # noqa: E402


@_configclass
class _ObservationsCfg:
    @_configclass
    class PolicyCfg(_ObsGroup):
        joint_pos_rel = _ObsTerm(func=_mdp.joint_pos_rel)
        joint_vel_rel = _ObsTerm(func=_mdp.joint_vel_rel)
        object_position = _ObsTerm(func=_object_position)
        actions = _ObsTerm(func=_mdp.last_action)
        #: Absolute joint angles, the scan policy's state.
        joint_pos = _ObsTerm(func=_mdp.joint_pos)
        wrist = _ObsTerm(
            func=_mdp.image_rgb,
            params={"sensor_cfg": _SceneEntityCfg("wrist_camera"), "data_type": "rgb", "normalize": False},
        )
        room = _ObsTerm(
            func=_mdp.image_rgb,
            params={"sensor_cfg": _SceneEntityCfg("room_camera"), "data_type": "rgb", "normalize": False},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
