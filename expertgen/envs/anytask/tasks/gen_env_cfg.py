# Copyright (c) 2024-2025 Boston Dynamics AI Institute LLC. All rights reserved.

import json

import isaaclab.envs.mdp as mdp
from isaaclab.utils import configclass
import isaaclab.sim as sim_utils
from isaaclab.sensors import TiledCameraCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg

from expertgen.envs.anytask.scenes.franka_gen_scene_cfg import FrankaGenSceneCfg
from expertgen.envs.anytask.scenes.franka_gen_robotiq_scene_cfg import FrankaGenSceneCfg as FrankaRobotiqGenSceneCfg
from expertgen.envs.anytask import mdp as gen_mdp
from expertgen.envs.anytask.envs.env_cfgs import FrankaGenMPEnvCfg
from expertgen.envs.anytask.utils.constants import EXT_HANDEYE_CALIBRATION_PATH


##
# Scene definition
##


##
# MDP settings
##

@configclass
class ActionsCfg:
    """7-dof joint position actions + a binary gripper action."""
    arm_action: mdp.JointPositionActionCfg = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        scale=1.0,
        use_default_offset=False,
    )
    gripper_action: gen_mdp.FrankaBinaryJointPositionActionCfg = gen_mdp.FrankaBinaryJointPositionActionCfg(
        class_type=gen_mdp.BinaryJointPositionAction,  # this modified action class uses 0.5 as the threshold
        asset_name="robot",
        joint_names=["panda_finger.*"],
        open_command_expr={"panda_finger_.*": 0.04},  # Open the gripper to 0.04 when action > 0
        close_command_expr={"panda_finger_.*": 0.00},   # Close the gripper to 0.0 when action <= 0
    )

@configclass
class EEFPose7DActionsCfg(ActionsCfg):
    """7-dof end-effector pose actions."""
    arm_action: DifferentialInverseKinematicsActionCfg = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        body_name="endeffector_record",
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="pinv"),
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
    )

@configclass
class EEPose9DActionsCfg(ActionsCfg):
    """9-dof end-effector pose (3-dof pos + 6-dof rotation) actions."""
    arm_action: DifferentialInverseKinematicsActionCfg = DifferentialInverseKinematicsActionCfg(
        class_type=gen_mdp.DifferentialInverseKinematicsAction9D,
        asset_name="robot",
        joint_names=["panda_joint.*"],
        body_name="endeffector_record",
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="pinv"),
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observation specification for policy group."""
        # proprioception
        eef_pose = ObsTerm(
            func=gen_mdp.eef_pose,
            params={"ee_record_link_cfg": SceneEntityCfg("robot", body_names=["endeffector_record"])}
        )
        joint_pos = ObsTerm(func=mdp.joint_pos)
        # gripper force (privileged information that cannot be used for sim2real)
        gripper_force = ObsTerm(
            func=gen_mdp.gripper_force,
        )
        # object state
        # position (B, 3 * num_objects)
        object_positions = ObsTerm(
            func=gen_mdp.object_positions,
        )
        # rotation in 6D representation (B, 6 * num_objects)
        object_rotations = ObsTerm(
            func=gen_mdp.object_rotations_6d,
        )
        articulated_root_pos = ObsTerm(
            func=gen_mdp.articulated_root_pos,
        )
        articulated_root_rot_6d = ObsTerm(
            func=gen_mdp.articulated_root_rot_6d,
        )
        articulated_joint_pos = ObsTerm(
            func=gen_mdp.articulated_joint_pos,
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class VPLCfg(ObsGroup):
        """Observation specification for policy group."""

        # proprioception
        eef_pose = ObsTerm(
            func=gen_mdp.eef_pose,
            params={"ee_record_link_cfg": SceneEntityCfg("robot", body_names=["endeffector_record"])}
        )
        ee_position = ObsTerm(
            func=gen_mdp.ee_position,
            params={"ee_record_link_cfg": SceneEntityCfg("robot", body_names=["endeffector_record"])}
        )
        ee_rotation = ObsTerm(
            func=gen_mdp.ee_rotation,
            params={"ee_record_link_cfg": SceneEntityCfg("robot", body_names=["endeffector_record"])}
        )
        # TODO: this gripper width is not reliable. Make sure the VPL does not use it
        # gripper_width = ObsTerm(
        #     func=gen_mdp.gripper_width,
        #     params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_finger.*"])}
        # )
        joint_pos = ObsTerm(  # old gripper uses binary gripper action by default
            func=gen_mdp.joint_pos_w_binary_gripper,
        )
        # object state
        joint_pos_raw = ObsTerm(func=mdp.joint_pos)
        joint_vel_raw = ObsTerm(func=mdp.joint_vel)
        obj_positions = ObsTerm(
            func=gen_mdp.object_positions,
        )
        obj_rotations_6d = ObsTerm(
            func=gen_mdp.object_rotations_6d,
        )
        articulated_root_pos = ObsTerm(
            func=gen_mdp.articulated_root_pos,
        )
        articulated_root_rot_6d = ObsTerm(
            func=gen_mdp.articulated_root_rot_6d,
        )
        articulated_joint_pos = ObsTerm(
            func=gen_mdp.articulated_joint_pos,
        )

        def __post_init__(self):
            self.enable_corruption = True
            # VPL policy takes in raw obs dict (w/o flattening and concatenation)
            self.concatenate_terms = False

    # observation groups
    policy: PolicyCfg = PolicyCfg()
    vpl: VPLCfg = VPLCfg(
        history_length=1,
        flatten_history_dim=False
    )


@configclass
class CommandsCfg:
    """Command terms for the MDP."""
    # for success logging
    gen_success = gen_mdp.GenSuccessCommandCfg()


@configclass
class EventCfg:
    """Configuration for events."""
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.1, 0.1),
            "velocity_range": (0.0, 0.0),
            # "asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"]),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    gen_init_randomization = EventTerm(
        func=gen_mdp.gen_init_randomization,
        mode="startup",
    )
    gen_domain_randomization = EventTerm(
        func=gen_mdp.gen_domain_randomization,
        mode="reset",
    )


@configclass
class DenseRewardsCfg:
    """Reward terms for the MDP."""
    # generated reward function
    gen_reward = RewTerm(func=gen_mdp.gen_reward, weight=0.1)
    gen_success_reward = RewTerm(func=gen_mdp.gen_success_reward, weight=1.0)


@configclass
class SparseRewardsCfg:
    """Reward terms for the MDP."""
    # generated reward function
    gen_reward = RewTerm(func=gen_mdp.gen_reward, weight=0.0)
    gen_success_reward = RewTerm(func=gen_mdp.gen_success_reward, weight=1.0)


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class TerminationSuccessCfg(TerminationsCfg):
    gen_success = DoneTerm(func=gen_mdp.gen_success_termination)


@configclass
class DenseAnnealingCurriculumCfg:
    """Curriculum configuration."""
    annealing_dense_reward = CurrTerm(
        func=gen_mdp.modify_reward_weight_lin_interp,
        params={"term_name": "gen_reward", "weight": (0.1, 0.0), "num_steps": (1000, 6000)},
    )

@configclass
class CurriculumCfg:
    pass

##
# Environment configuration
##


@configclass
class GenEnvCfg(FrankaGenMPEnvCfg):
    """Configuration for the YCB environment."""

    # Scene settings
    scene: FrankaGenSceneCfg = FrankaGenSceneCfg(num_envs=4096, env_spacing=2.0)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    # actions: EEPose9DActionsCfg = EEPose9DActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    rewards: DenseRewardsCfg = DenseRewardsCfg()
    actions = EEPose9DActionsCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 2
        self.viewer.eye = (-2.0, 2.0, 2.0)
        self.viewer.lookat = (0.8, 0.0, 0.5)
        # simulation settings
        self.sim.dt = 1 / 60  # 60Hz
        self.sim.render_interval = self.decimation
        self.sim.physx.bounce_threshold_velocity = 0.2
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.friction_correlation_distance = 0.00625
        self.sim.physx.gpu_max_rigid_patch_count = 262_144
        self.sim.physx.gpu_collision_stack_size = 128 * 1024 * 1024

        # replace termination config if terminate_at_success is True
        if self.terminate_at_success:
            self.terminations = TerminationSuccessCfg()

        if self.sparse_reward:
            self.rewards: SparseRewardsCfg = SparseRewardsCfg()
        #     self.curriculum: CurriculumCfg = CurriculumCfg()
        # else:
        #     self.curriculum: DenseAnnealingCurriculumCfg = DenseAnnealingCurriculumCfg()
        #     self.curriculum.annealing_dense_reward.params["num_steps"] = (
        #         self.dense_annealing_start,
        #         self.dense_annealing_end,
        #     )

        if self.action_type == "joint_pos":
            self.actions = ActionsCfg()
        elif self.action_type == "eef_pose_7d":
            self.actions = EEFPose7DActionsCfg()
        elif self.action_type == "eef_pose_9d":
            self.actions = EEPose9DActionsCfg()
        else:
            raise ValueError(f"Unsupported action type: {self.action_type}")

        if self.flip_actions:
            self.actions.gripper_action.flip_actions = True

        # add cameras to the scene
        if self.add_camera_sensors:
        # if True:
            with open(EXT_HANDEYE_CALIBRATION_PATH) as f:
                hand_eye_calibration = json.load(f)

            for camera_name, camera_calibration in hand_eye_calibration.items():
                rot = camera_calibration["quat"]
                # change from xyzw to wxyz
                rot = [rot[3], rot[0], rot[1], rot[2]]

                cfg = TiledCameraCfg(
                    prim_path=f"/World/envs/env_.*/{camera_name}",
                    update_period=self.decimation * self.sim.dt,
                    height=self.image_height,
                    width=self.image_width,
                    data_types=["distance_to_image_plane", "rgb"],
                    spawn=sim_utils.PinholeCameraCfg(
                        focal_length=1.0,
                        focus_distance=10,
                        horizontal_aperture=1.658,
                        vertical_aperture=1.245,
                        clipping_range=(0.01, 1.0e5),
                        lock_camera=True,
                    ),
                    offset=TiledCameraCfg.OffsetCfg(
                        pos=camera_calibration["pos"],
                        rot=rot,
                        convention="world",
                    ),
                )
                setattr(self.scene, camera_name, cfg)

            # add cameras to VPL observations if cameras are enabled
            vpl_obs_cfg: ObservationsCfg.VPLCfg = self.observations.vpl

            for camera_name in hand_eye_calibration.keys():
                if self.add_rgb_vpl:
                    rgb_obs = ObsTerm(
                        func=gen_mdp.image,
                        params={
                            "sensor_cfg": SceneEntityCfg(camera_name),
                            "data_type": "rgb"
                        },
                    )
                    setattr(vpl_obs_cfg, camera_name+"_rgb", rgb_obs)
                if self.add_depth_vpl:
                    depth_obs = ObsTerm(
                        func=gen_mdp.image,
                        params={
                            "sensor_cfg": SceneEntityCfg(camera_name),
                            "data_type": "distance_to_image_plane",
                            "convert_perspective_to_orthogonal": True,
                        },
                    )
                    setattr(vpl_obs_cfg, camera_name+"_depth", depth_obs)

            if self.add_pointcloud_vpl:
                pointcloud_flat = ObsTerm(
                    func=gen_mdp.pointcloud_flat,
                    params={
                        "camera_names": list(hand_eye_calibration.keys())
                    },
                )
                setattr(vpl_obs_cfg, "point_cloud", pointcloud_flat)

# ---------- Robotiq Gen Env Cfg ---------- #

@configclass
class RobotiqEventCfg:
    """Configuration for events."""
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.15, 0.15),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    gen_init_randomization = EventTerm(
        func=gen_mdp.gen_init_randomization,
        mode="startup",
    )
    gen_domain_randomization = EventTerm(
        func=gen_mdp.gen_domain_randomization,
        mode="reset",
    )


@configclass
class RobotiqObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observation specification for policy group."""
        # proprioception
        eef_pose = ObsTerm(
            func=gen_mdp.robotiq_eef_pose,
        )
        joint_pos = ObsTerm(func=mdp.joint_pos)
        # gripper force (privileged information that cannot be used for sim2real)
        gripper_force = ObsTerm(
            func=gen_mdp.gripper_force,
        )
        # object state
        # position (B, 3 * num_objects)
        object_positions = ObsTerm(
            func=gen_mdp.object_positions,
        )
        # rotation in 6D representation (B, 6 * num_objects)
        object_rotations = ObsTerm(
            func=gen_mdp.object_rotations_6d,
        )
        articulated_root_pos = ObsTerm(
            func=gen_mdp.articulated_root_pos,
        )
        articulated_root_rot_6d = ObsTerm(
            func=gen_mdp.articulated_root_rot_6d,
        )
        articulated_joint_pos = ObsTerm(
            func=gen_mdp.articulated_joint_pos,
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class VPLCfg(ObsGroup):
        """Observation specification for policy group."""

        # proprioception
        eef_pose = ObsTerm(
            func=gen_mdp.robotiq_eef_pose,
        )
        ee_position = ObsTerm(
            func=gen_mdp.robotiq_ee_position,
        )
        ee_rotation = ObsTerm(
            func=gen_mdp.robotiq_ee_rotation,
        )
        joint_pos = ObsTerm(
            func=gen_mdp.joint_pos_gripper,
            params={
                "binary_gripper": False
            }  # check this later
        )
        # object state
        joint_pos_raw = ObsTerm(func=mdp.joint_pos)
        joint_vel_raw = ObsTerm(func=mdp.joint_vel)
        # object state
        obj_positions = ObsTerm(
            func=gen_mdp.object_positions,
        )
        obj_rotations_6d = ObsTerm(
            func=gen_mdp.object_rotations_6d,
        )
        obj_rotations = ObsTerm(
            func=gen_mdp.object_rotations,
        )
        articulated_root_pos = ObsTerm(
            func=gen_mdp.articulated_root_pos,
        )
        articulated_root_rot_6d = ObsTerm(
            func=gen_mdp.articulated_root_rot_6d,
        )
        articulated_joint_pos = ObsTerm(
            func=gen_mdp.articulated_joint_pos,
        )

        def __post_init__(self):
            self.enable_corruption = True
            # VPL policy takes in raw obs dict (w/o flattening and concatenation)
            self.concatenate_terms = False

    # observation groups
    policy: PolicyCfg = PolicyCfg()
    vpl: VPLCfg = VPLCfg(
        history_length=1,
        flatten_history_dim=False
    )


@configclass
class RobotiqGenEnvCfg(GenEnvCfg):
    scene: FrankaRobotiqGenSceneCfg = FrankaRobotiqGenSceneCfg(num_envs=4096, env_spacing=2.0)
    events: RobotiqEventCfg = RobotiqEventCfg()
    observations: RobotiqObservationsCfg = RobotiqObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        if self.action_type in ["eef_pose_7d", "eef_pose_9d"]:
            self.actions.arm_action.controller.ik_method = "pinv"
            self.actions.arm_action.controller.ik_params = {"k_val": 1.0, "min_singular_value": 1e-5}

        self.actions.gripper_action = gen_mdp.FrankaBinaryJointPositionActionCfg(
            class_type=gen_mdp.ContinuousGripperJointPositionAction,  # this modified action class uses 0.5 as the threshold
            asset_name="robot",
            joint_names=["robotiq_85_left_knuckle_joint", "robotiq_85_right_knuckle_joint"],
            open_command_expr = {
                "robotiq_85_left_knuckle_joint": 0.,
                "robotiq_85_right_knuckle_joint": 0.
            },
            close_command_expr = {
                "robotiq_85_left_knuckle_joint": 0.785,
                "robotiq_85_right_knuckle_joint": -0.785,
            }
        )

        self.actions.arm_action.joint_names = ["fr3_joint.*"]
        if self.action_type.startswith("eef_pose"):
            self.actions.arm_action.body_name = "tcp"
