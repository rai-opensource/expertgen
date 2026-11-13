# Copyright (c) 2024-2025 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

import numpy as np
import os
import pathlib
import tempfile

from expertgen.envs.anytask.mdp.command_cfgs import UniformLinkPoseCommandCfg
from expertgen.envs.anytask.utils.gripper_configs import ArmWithGripperArticulationCfg, GripperContactSensorInfo

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg

# DEFAULT_TASK_FILE_NAME = "_default_task.config.json"
DEFAULT_TASK_FILE_NAME = "_default_task_debug.config.json"
from expertgen.paths import ANYTASK_ASSETS, DATA_DIR

FM_ASSETS_PATH = ANYTASK_ASSETS
FM_EPISODE_PATH = DATA_DIR / "anytask"

ROBOT_PATH = str(FM_ASSETS_PATH / "usd/franka/franka_with_colored_finray_non_instantiable.usd")
ROBOT_WITH_ROBOTIQ_GRIPPER_PATH = str(
    FM_ASSETS_PATH / "usd/franka/fr3_ft_robotiq_2f_85_finrays/usd/fr3_ft_robotiq_2f_85_finrays.usd"
)
ROBOT_WITH_ROBOTIQ_GRIPPER_TCP_PATH = str(
    FM_ASSETS_PATH / "usd/franka/fr3_ft_robotiq_2f_85_finrays_tcp/usd/fr3_ft_robotiq_2f_85_finrays.usd"
)
ROBOT_INDUSTREAL_PATH = str(FM_ASSETS_PATH / "usd/franka/franka_with_industreal_finger.usd")
TABLE_PATH = str(FM_ASSETS_PATH / "usd/table/Franka_table.usd")
DRAWER_PATH = str(FM_ASSETS_PATH / "usd/two_layer_drawer/two_layer_drawer_instanceable.usd")
DRAWERV2_PATH = str(FM_ASSETS_PATH / "usd/two_layer_drawer_iphone_with_link/two_layer_drawer_iphone_with_link.usd")

WORKSPACE_LIMITS = np.array([[0.25, -0.50, 0.00], [0.65, 0.18, 0.35]])
SCENEGEN_WORKSPACE_LIMITS = np.array([[0.25, -0.50, 0.00], [0.65, 0.18, 0.35]])
FRAME_MARKER_SMALL_CFG = FRAME_MARKER_CFG.copy()
FRAME_MARKER_SMALL_CFG.markers["frame"].scale = (0.10, 0.10, 0.10)

ROBOTIQ_GRIPPER_ACTUATED_JOINTS = ["robotiq_85_right_knuckle_joint", "robotiq_85_left_knuckle_joint"]
ORDERED_FRANKA_ARM_ACTUATED_JOINTS = [
    "fr3_joint1",
    "fr3_joint2",
    "fr3_joint3",
    "fr3_joint4",
    "fr3_joint5",
    "fr3_joint6",
    "fr3_joint7",
]
ORDERED_FRANKA_ACTUATED_JOINTS = ORDERED_FRANKA_ARM_ACTUATED_JOINTS + ROBOTIQ_GRIPPER_ACTUATED_JOINTS

FRANKA_PANDA_SLOW_CFG = ArmWithGripperArticulationCfg(
    gripper_opening_angle=0.04,
    gripper_closing_angle=0.0,
    gripper_actuated_joints=["panda_finger_joint1", "panda_finger_joint2"],
    arm_actuated_joints=[
        "panda_joint1",
        "panda_joint2",
        "panda_joint3",
        "panda_joint4",
        "panda_joint5",
        "panda_joint6",
        "panda_joint7",
    ],
    ee_command_pose=UniformLinkPoseCommandCfg(
        asset=SceneEntityCfg("robot"),
        body_name="endeffector",  # TODO: old endeffector_record link should be handled separately
        offset=OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0, 0, 0.0)),
    ),
    left_finger_link="panda_leftfinger",
    right_finger_link="panda_rightfinger",
    frame_transformer_source_prim_path="/World/envs/env_.*/Robot/panda_link0",
    frame_transformer_target_prim_path="/World/envs/env_.*/Robot/panda_hand",
    frame_transformer_offset_pos=(0.0, 0.0, 0.2),
    frame_transformer_offset_rot=(1.0, 0.0, 0.0, 0.0),
    contact_sensors_info=[
        GripperContactSensorInfo(name="contact_sensor_left", prim_path="/World/envs/env_.*/Robot/panda_leftfinger"),
        GripperContactSensorInfo(name="contact_sensor_right", prim_path="/World/envs/env_.*/Robot/panda_rightfinger"),
        GripperContactSensorInfo(name="contact_sensor_hand", prim_path="/World/envs/env_.*/Robot/panda_hand"),
    ],
    spawn=sim_utils.UsdFileCfg(
        usd_path=ROBOT_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=0
        ),
        # collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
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
            effort_limit=87.0,
            velocity_limit=2.175 / 4.0,
            velocity_limit_sim=2.175 / 4.0,
            stiffness=80.0,
            damping=4.0,
        ),
        "panda_forearm": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[5-7]"],
            effort_limit=12.0,
            velocity_limit=2.61 / 4.0,
            velocity_limit_sim=2.61 / 4.0,
            stiffness=80.0,
            damping=4.0,
        ),
        "panda_hand": ImplicitActuatorCfg(
            joint_names_expr=["panda_finger_joint.*"],
            effort_limit=200.0,
            velocity_limit=0.4,
            velocity_limit_sim=0.4,
            stiffness=2e3,
            damping=1e2,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)

FRANKA_MOLA_HIGH_PD_CFG = ArmWithGripperArticulationCfg(
    gripper_opening_angle=0.04,
    gripper_closing_angle=0.0,
    gripper_actuated_joints=["panda_finger_joint1", "panda_finger_joint2"],
    arm_actuated_joints=[
        "panda_joint1",
        "panda_joint2",
        "panda_joint3",
        "panda_joint4",
        "panda_joint5",
        "panda_joint6",
        "panda_joint7",
    ],
    ee_command_pose=UniformLinkPoseCommandCfg(
        asset=SceneEntityCfg("robot"),
        body_name="endeffector",  # TODO: old endeffector_record link should be handled separately
        offset=OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0, 0, 0.0)),
    ),
    left_finger_link="panda_leftfinger",
    right_finger_link="panda_rightfinger",
    frame_transformer_source_prim_path="/World/envs/env_.*/Robot/panda_link0",
    frame_transformer_target_prim_path="/World/envs/env_.*/Robot/panda_hand",
    frame_transformer_offset_pos=(0.0, 0.0, 0.2),
    frame_transformer_offset_rot=(1.0, 0.0, 0.0, 0.0),
    contact_sensors_info=[
        GripperContactSensorInfo(name="contact_sensor_left", prim_path="/World/envs/env_.*/Robot/panda_leftfinger"),
        GripperContactSensorInfo(name="contact_sensor_right", prim_path="/World/envs/env_.*/Robot/panda_rightfinger"),
        GripperContactSensorInfo(name="contact_sensor_hand", prim_path="/World/envs/env_.*/Robot/panda_hand"),
    ],
    spawn=sim_utils.UsdFileCfg(
        usd_path=ROBOT_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=0
        ),
        # collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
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
            effort_limit=87.0,
            velocity_limit=2.175,
            stiffness=400.0,
            damping=80.0,
        ),
        "panda_forearm": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[5-7]"],
            effort_limit=12.0,
            velocity_limit=2.61,
            stiffness=400.0,
            damping=80.0,
        ),
        "panda_hand": ImplicitActuatorCfg(
            joint_names_expr=["panda_finger_joint.*"],
            effort_limit=200.0,
            velocity_limit=0.2,
            stiffness=200.0,
            damping=20.0,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)

FRANKA_WITH_ROBOTIQ_GRIPPER_CFG = ArmWithGripperArticulationCfg(
    gripper_opening_angle=0.0,
    gripper_closing_angle=0.785,
    gripper_actuated_joints=["robotiq_85_right_knuckle_joint", "robotiq_85_left_knuckle_joint"],
    arm_actuated_joints=[
        "fr3_joint1",
        "fr3_joint2",
        "fr3_joint3",
        "fr3_joint4",
        "fr3_joint5",
        "fr3_joint6",
        "fr3_joint7",
    ],
    ee_command_pose=UniformLinkPoseCommandCfg(
        asset=SceneEntityCfg("robot"),
        body_name="fr3_link7",
        offset=OffsetCfg(pos=(0.0, 0.0, 0.33305), rot=(0.9238795, 0, 0, 0.3826834)),
    ),
    left_finger_link="robotiq_85_left_knuckle_link",
    right_finger_link="robotiq_85_right_knuckle_link",
    frame_transformer_source_prim_path="/World/envs/env_.*/Robot/fr3/base",
    frame_transformer_target_prim_path="/World/envs/env_.*/Robot/fr3/fr3_link7",
    frame_transformer_offset_pos=(0.0, 0.0, 0.33305),
    frame_transformer_offset_rot=(0.9238795, 0, 0, 0.3826834),
    contact_sensors_info=[
        GripperContactSensorInfo(
            name="contact_sensor_left", prim_path="/World/envs/env_.*/Robot/fr3/robotiq_85_left_finger_tip_link"
        ),
        GripperContactSensorInfo(
            name="contact_sensor_right", prim_path="/World/envs/env_.*/Robot/fr3/robotiq_85_right_finger_tip_link"
        ),
        GripperContactSensorInfo(name="contact_sensor_hand", prim_path="/World/envs/env_.*/Robot/fr3/fr3_link7"),
    ],
    spawn=sim_utils.UsdFileCfg(
        # usd_path=ROBOT_WITH_ROBOTIQ_GRIPPER_PATH,
        usd_path=ROBOT_WITH_ROBOTIQ_GRIPPER_TCP_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=16, solver_velocity_iteration_count=1
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.01, rest_offset=0.01),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "fr3_joint1": 0.00,
            "fr3_joint2": -0.32,
            "fr3_joint3": 0.0,
            "fr3_joint4": -2.25,
            "fr3_joint5": 0.00,
            "fr3_joint6": 2.00,
            "fr3_joint7": 0.80,
            "robotiq_85_left_knuckle_joint": 0.0,
            "robotiq_85_right_knuckle_joint": 0.0,
            'robotiq_85_left_finger_joint': 0.0,
            'robotiq_85_right_finger_joint': 0.0,
            'robotiq_85_left_finger_tip_joint': 0.0,
            'robotiq_85_right_finger_tip_joint': 0.0,
            'robotiq_85_left_finger_knuckle': 0.0,
            'robotiq_85_right_finger_knuckle': 0.0
        },
    ),
    actuators={
        "fr3_shoulder": ImplicitActuatorCfg(
            joint_names_expr=["fr3_joint[1-4]"],
            effort_limit=87.0,
            velocity_limit=2.175,
            stiffness=400.0,
            damping=80.0,
        ),
        "fr3_forearm": ImplicitActuatorCfg(
            joint_names_expr=["fr3_joint[5-7]"],
            effort_limit=12.0,
            velocity_limit=2.61,
            stiffness=400.0,
            damping=80.0,
        ),
        "fr3_hand": ImplicitActuatorCfg(
            # maria used effort limit 1.2, velocity limit 120, which could be a typo, need to double check
            joint_names_expr=["robotiq_85_left_knuckle_joint", "robotiq_85_right_knuckle_joint"],
            effort_limit=3.0,
            velocity_limit=2.0,
            stiffness=0.3,
            damping=0.05,
        ),
        "robotiq_passive": ImplicitActuatorCfg(
            joint_names_expr=[
                'robotiq_85_left_finger_joint',
                'robotiq_85_right_finger_joint',
                'robotiq_85_left_finger_tip_joint',
                'robotiq_85_right_finger_tip_joint',
                'robotiq_85_left_finger_knuckle',
                'robotiq_85_right_finger_knuckle'
            ],
            effort_limit=10.0,
            velocity_limit=2.0,
            stiffness=100.0,
            damping=5.0,
        )
    },
    soft_joint_pos_limit_factor=1.0,
)

FRANKA_WITH_ROBOTIQ_GRIPPER_SLOW_CFG = FRANKA_WITH_ROBOTIQ_GRIPPER_CFG.copy()
FRANKA_WITH_ROBOTIQ_GRIPPER_SLOW_CFG.actuators["fr3_shoulder"].stiffness = 80.0
FRANKA_WITH_ROBOTIQ_GRIPPER_SLOW_CFG.actuators["fr3_shoulder"].damping = 4.0
FRANKA_WITH_ROBOTIQ_GRIPPER_SLOW_CFG.actuators["fr3_forearm"].stiffness = 80.0
FRANKA_WITH_ROBOTIQ_GRIPPER_SLOW_CFG.actuators["fr3_forearm"].damping = 4.0
FRANKA_WITH_ROBOTIQ_GRIPPER_SLOW_CFG.actuators["fr3_hand"].stiffness = 2e3
FRANKA_WITH_ROBOTIQ_GRIPPER_SLOW_CFG.actuators["fr3_hand"].damping = 1e2

# High stiffness/damping configuration for resisting external forces
FRANKA_WITH_ROBOTIQ_GRIPPER_STIFF_CFG = FRANKA_WITH_ROBOTIQ_GRIPPER_CFG.copy()
FRANKA_WITH_ROBOTIQ_GRIPPER_STIFF_CFG.actuators["fr3_shoulder"].stiffness = 2000.0
FRANKA_WITH_ROBOTIQ_GRIPPER_STIFF_CFG.actuators["fr3_shoulder"].damping = 400.0
FRANKA_WITH_ROBOTIQ_GRIPPER_STIFF_CFG.actuators["fr3_forearm"].stiffness = 2000.0
FRANKA_WITH_ROBOTIQ_GRIPPER_STIFF_CFG.actuators["fr3_forearm"].damping = 400.0
FRANKA_WITH_ROBOTIQ_GRIPPER_STIFF_CFG.actuators["fr3_hand"].stiffness = 80
FRANKA_WITH_ROBOTIQ_GRIPPER_STIFF_CFG.actuators["fr3_hand"].damping = 20

# Path to the hand_eye_calibration json file
EXT_HANDEYE_CALIBRATION_PATH = os.path.join(
    str(ANYTASK_ASSETS.parent), "hand_eye_calibration.yaml"
)

SIMPLIFIED_MESH_TMP_DIR = os.path.join(tempfile.gettempdir(), "simplified_mesh")
