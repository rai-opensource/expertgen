import torch
import isaaclab.utils.math as math_utils
from isaaclab.envs import ManagerBasedRLEnv, DirectRLEnv

def get_world_to_ee_transform(env: ManagerBasedRLEnv | DirectRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Combine the pose of the end-effector with respect to the world frame.

    It assumes that the config class of the input environment has an attribute named ee_command_pose,
    of type UniformLinkPoseCommandCfg.

    Args:
        env: instance of the environment.

    Returns:
        A tuple containing the position and orientation of the end-effector frame w.r.t. the world frame of
        each environment.
        Shape of the tensors are (N, 3) and (N, 4) respectively, where N is the total number of environments.
    """
    robot = env.scene._articulations["robot"]
    ee_command_pose = env.scene.cfg.robot.ee_command_pose
    num_envs = env.num_envs

    body_index_list, _ = robot.find_bodies(ee_command_pose.body_name)
    body_idx = body_index_list[0]
    body_position_w = robot.data.body_pos_w[:, body_idx]
    rotation_w_body = robot.data.body_quat_w[:, body_idx]

    position_body_to_tcp_in_body = torch.tensor(ee_command_pose.offset.pos, device=env.device).repeat(num_envs, 1)
    quaternion_body_to_tcp_in_body = torch.tensor(ee_command_pose.offset.rot, device=env.device).repeat(num_envs, 1)

    position_w_tcp, quaternion_w_tcp = math_utils.combine_frame_transforms(
        t01=body_position_w, q01=rotation_w_body, t12=position_body_to_tcp_in_body, q12=quaternion_body_to_tcp_in_body
    )
    return position_w_tcp, quaternion_w_tcp
