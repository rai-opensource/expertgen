# Copyright (c) 2025 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

from dataclasses import MISSING, field

from expertgen.envs.anytask.mdp.command_cfgs import UniformLinkPoseCommandCfg

from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass


@configclass
class GripperContactSensorInfo:
    name: str = MISSING
    prim_path: str = MISSING


@configclass
class ArmWithGripperArticulationCfg(ArticulationCfg):
    gripper_opening_angle: float = MISSING
    gripper_closing_angle: float = MISSING
    gripper_actuated_joints: list = field(default_factory=list)

    arm_actuated_joints: list = field(default_factory=list)
    ee_command_pose: UniformLinkPoseCommandCfg = MISSING

    left_finger_link: str = MISSING
    right_finger_link: str = MISSING


    # base_link_name: str = MISSING
    frame_transformer_source_prim_path: str = MISSING
    frame_transformer_target_prim_path: str = MISSING
    frame_transformer_offset_pos: tuple[float, float, float] = MISSING
    frame_transformer_offset_rot: tuple[float, float, float, float] = MISSING

    contact_sensors_info: list[GripperContactSensorInfo] = field(default_factory=list)
