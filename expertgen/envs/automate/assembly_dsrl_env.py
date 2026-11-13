import json
from expertgen.paths import DATA_DIR
import torch
import numpy as np
import isaacsim.core.utils.torch as torch_utils
import isaaclab.utils.math as math_utils
from isaaclab.envs import DirectRLEnv

from .assembly_env import AssemblyEnv
from .assembly_env_cfg import AssemblyDSRLEnvCfg

def axis_angle_to_quaternion(axis_angle: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as axis/angle to quaternions.

    Args:
        axis_angle: Rotations given as a vector in axis angle form,
            as a tensor of shape (..., 3), where the magnitude is
            the angle turned anticlockwise in radians around the
            vector's direction.

    Returns:
        quaternions with real part first, as tensor of shape (..., 4).
    """
    angles = torch.norm(axis_angle, p=2, dim=-1, keepdim=True)
    sin_half_angles_over_angles = 0.5 * torch.sinc(angles * 0.5 / torch.pi)
    return torch.cat(
        [torch.cos(angles * 0.5), axis_angle * sin_half_angles_over_angles], dim=-1
    )

def normalize(vec: np.ndarray | torch.Tensor, eps: float = 1e-12) -> np.ndarray | torch.Tensor:
    if isinstance(vec, torch.Tensor):
        norm = torch.linalg.vector_norm(vec, axis=-1)
        norm = torch.maximum(norm, torch.tensor(eps, device=norm.device))
    else:
        norm = np.linalg.norm(vec, axis=-1)
        norm = np.maximum(norm, eps)
    out = (vec.T / norm).T
    return out

def rot6d_to_mat(d6: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = normalize(a1)
    if isinstance(d6, torch.Tensor):
        b2 = a2 - torch.sum(b1 * a2, dim=-1, keepdim=True) * b1
        b2 = normalize(b2)
        b3 = torch.cross(b1, b2, axis=-1)
        out = torch.stack((b1, b2, b3), dim=-2)
    else:
        b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
        b2 = normalize(b2)
        b3 = np.cross(b1, b2, axis=-1)
        out = np.stack((b1, b2, b3), axis=-2)
    return out


class AssemblyDSRLEnv(AssemblyEnv, DirectRLEnv):

    def __init__(self, cfg: AssemblyDSRLEnvCfg, render_mode = None, **kwargs):
        # cfg.action_type = "eef_pose_6d_wo_gripper"
        cfg.action_type = "eef_pose_9d_wo_gripper"
        cfg.action_space = 9
        super().__init__(cfg, render_mode, **kwargs)
        self.assembly_id = self.cfg_task.assembly_id

        with open(DATA_DIR / "task_embedding.json", "r") as f:
            self.task_embedding_json = json.load(f)
        self.task_embedding = torch.tensor(self.task_embedding_json[self.assembly_id], device=self.device).unsqueeze(0).repeat(self.num_envs, 1)

    """Apply actions for policy as absolute 6D actions."""
    def _apply_action(self):
        # Get current yaw for success checking.
        _, _, curr_yaw = torch_utils.get_euler_xyz(self.fingertip_midpoint_quat)
        self.curr_yaw = torch.where(curr_yaw > np.deg2rad(235), curr_yaw - 2 * np.pi, curr_yaw)

        # Note: We use finite-differenced velocities for control and observations.
        # Check if we need to re-compute velocities within the decimation loop.
        if self.last_update_timestamp < self._robot._data._sim_timestamp:
            self._compute_intermediate_values(dt=self.physics_dt)

        # Interpret actions as target pos displacements and set pos target
        pos_actions = self.actions[:, 0:3] / 100.0 + self.gripper_goal_pos

        self.ctrl_target_fingertip_midpoint_pos = pos_actions

        if self.cfg.action_type == "eef_pose_6d_wo_gripper":
            target_pose_axis_angle = self.actions[:, 3:6]
            target_pose_quat = axis_angle_to_quaternion(target_pose_axis_angle)
            self.ctrl_target_fingertip_midpoint_quat = target_pose_quat[:, [3, 0, 1, 2]]  # convert to w,x,y,z
        elif self.cfg.action_type == "eef_pose_9d_wo_gripper":
            target_pose_6d = self.actions[:, 3:9]
            target_pose_matrix = rot6d_to_mat(target_pose_6d)
            target_pose_quat = math_utils.quat_from_matrix(target_pose_matrix)
            self.ctrl_target_fingertip_midpoint_quat = target_pose_quat
        else:
            raise ValueError(f"Unknown ACTION_TYPE {self.cfg.action_type}.")

        target_euler_xyz = torch.stack(torch_utils.get_euler_xyz(self.ctrl_target_fingertip_midpoint_quat), dim=1)
        target_euler_xyz[:, 0] = 3.14159  # Restrict actions to be upright.
        target_euler_xyz[:, 1] = 0.0

        self.ctrl_target_fingertip_midpoint_quat = torch_utils.quat_from_euler_xyz(
            roll=target_euler_xyz[:, 0], pitch=target_euler_xyz[:, 1], yaw=target_euler_xyz[:, 2]
        )

        self.ctrl_target_gripper_dof_pos = 0.0
        self.generate_ctrl_signals()

    def _get_zero_actions(self):
        zero_actions = torch.cat([
            (self.fingertip_midpoint_pos - self.gripper_goal_pos) * 100.0,
            math_utils.axis_angle_from_quat(self.fingertip_midpoint_quat)
        ], dim=-1)
        return zero_actions

    def _get_observations(self):
        obs_dict = super()._get_observations()

        # ------- VPL specific obs/state --------
        eef_rotation_matrix = (
            math_utils.matrix_from_quat(
                self.fingertip_midpoint_quat
            )
        )
        eef_pose = torch.eye(4)[None, :, :].repeat(self.num_envs, 1, 1).to(self.device)
        eef_pose[:, 0:3, 0:3] = eef_rotation_matrix
        eef_pose[:, 0:3, 3] = (self.fingertip_midpoint_pos - self.gripper_goal_pos) * 100.0
        eef_pose = eef_pose.reshape(
            self.num_envs, 16
        )

        held_rotation_matrix = math_utils.matrix_from_quat(
            self.held_quat
        )
        vpl_dict = {
            "eef_pose": eef_pose.unsqueeze(1),  # add time dim
            "obj_positions": torch.cat(
                [
                    (self.held_pos - self.gripper_goal_pos) * 100,
                ], dim=-1
            ).unsqueeze(1),  # add time dim
            "obj_rotations_6d": torch.cat(
                [
                    held_rotation_matrix[:, :2, :].reshape(self.num_envs, 6),
                ], dim=-1
            ).unsqueeze(1),  # add time dim
            "task_embedding": self.task_embedding.unsqueeze(1),  # add time dim
        }

        self.extras["vpl"] = vpl_dict
        return obs_dict
