# Copyright (c) 2024-2025 Boston Dynamics AI Institute LLC. All rights reserved.
"""The eight AnyTask benchmark tasks with the Robotiq gripper."""

import isaaclab.envs.mdp as mdp
from isaaclab.utils import configclass
from isaaclab.managers import ObservationTermCfg as ObsTerm, ObservationGroupCfg as ObsGroup
from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
from expertgen.envs.anytask import mdp as gen_mdp
from .gen_env_cfg import RobotiqGenEnvCfg, RobotiqObservationsCfg, EventCfg


@configclass
class MTBCEightTasksEventCfg(EventCfg):
    # The original one-shot event is at 24 s; the longest benchmark episode
    # is 40 s, so upstream interval semantics trigger it at most once.
    open_gripper_perturbation = EventTerm(
        func=gen_mdp.open_gripper_perturbation,
        mode="interval",
        interval_range_s=(24.0, 24.0),
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


EPISODE_LENGTH_SCALING = [1.0, 1.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]

@configclass
class RobotiqMTBCEightTasksObservationCfg(RobotiqObservationsCfg):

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
        # TODO: this gripper width is not reliable. Make sure the VPL does not use it
        gripper_width = ObsTerm(
            func=gen_mdp.gripper_width,
            params={"asset_cfg": SceneEntityCfg("robot")}
        )
        joint_pos = ObsTerm(func=gen_mdp.joint_pos_gripper)
        joint_pos_raw = ObsTerm(func=mdp.joint_pos)
        joint_vel_raw = ObsTerm(func=mdp.joint_vel)
        # object state
        obj_positions = ObsTerm(
            func=gen_mdp.object_positions,
            params={
                "num_objects": 2,
            }
        )
        obj_rotations_6d = ObsTerm(
            func=gen_mdp.object_rotations_6d,
            params={
                "num_objects": 2,
            }
        )
        articulated_root_pos = ObsTerm(
            func=gen_mdp.articulated_root_pos,
            params={
                "num_objects": 1,
            }
        )
        articulated_root_rot_6d = ObsTerm(
            func=gen_mdp.articulated_root_rot_6d,
            params={
                "num_objects": 1,
            }
        )
        articulated_joint_pos = ObsTerm(
            func=gen_mdp.articulated_joint_pos,
            params={
                "num_objects": 1,
            }
        )
        task_index = ObsTerm(
            func=gen_mdp.task_index,
        )

        def __post_init__(self):
            self.enable_corruption = True
            # VPL policy takes in raw obs dict (w/o flattening and concatenation)
            self.concatenate_terms = False

    vpl: VPLCfg = VPLCfg(
        history_length=1,
        flatten_history_dim=False
    )

    def __post_init__(self):
        self.vpl.task_index.flatten_history_dim=True
        self.vpl.task_index.history_length=1


@configclass
class MTBCEightTasksRobotiqEnvCfg(RobotiqGenEnvCfg):
    observations: RobotiqMTBCEightTasksObservationCfg = RobotiqMTBCEightTasksObservationCfg()
    events: MTBCEightTasksEventCfg = MTBCEightTasksEventCfg()
    # commands: PushPearCommandsCfg = PushPearCommandsCfg()

    def __post_init__(self):
        super().__post_init__()
        if hasattr(self, "task_index"):
            self.episode_length_s = EPISODE_LENGTH_SCALING[self.task_index] * self.episode_length_s
        else:
            print("Warning: MTBCEightTasksEnvCfg instantiated without task_index!")
