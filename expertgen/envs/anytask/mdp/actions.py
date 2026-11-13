import torch
import numpy as np
import numpy.typing as npt

from isaaclab.envs import ManagerBasedEnv
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
from isaaclab.envs.mdp.actions import actions_cfg

import omni.log
import isaaclab.utils.math as math_utils
import isaaclab.utils.string as string_utils
from isaaclab.controllers.differential_ik import DifferentialIKController
from isaaclab.envs.mdp.actions import binary_joint_actions


# if TYPE_CHECKING:
from .action_cfgs import FrankaBinaryJointPositionActionCfg


def normalize(vec: npt.NDArray | torch.Tensor, eps: float = 1e-12) -> npt.NDArray | torch.Tensor:
    if isinstance(vec, torch.Tensor):
        norm = torch.linalg.vector_norm(vec, axis=-1)
        norm = torch.maximum(norm, torch.tensor(eps, device=norm.device))
    else:
        norm = np.linalg.norm(vec, axis=-1)
        norm = np.maximum(norm, eps)
    out = (vec.T / norm).T
    return out

def rot6d_to_mat(d6: npt.NDArray | torch.Tensor) -> np.ndarray | torch.Tensor:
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

def pose10d_to_mat(d10: npt.NDArray | torch.Tensor) -> npt.NDArray | torch.Tensor:
    """
    Converts a 10-dimensional pose array from diffusion policy to a homogeneous (4-by-4) matrix.

    This function assumes single-arm systems where the representation is an end-effector pose and gripper position.
    Specifically, the indices are:
        - 0-2 : End effector position (xyz)
        - 3-8 : End effector orientation, in "6D rotation" format
        - 9 : Gripper position (unused by this function)
    """
    pos = d10[..., :3]
    d6 = d10[..., 3:9]
    rotmat = rot6d_to_mat(d6)
    if isinstance(d10, torch.Tensor):
        out = torch.zeros(d10.shape[:-1] + (4, 4), dtype=d10.dtype, device=d10.device)
    else:
        out = np.zeros(d10.shape[:-1] + (4, 4), dtype=d10.dtype)
    out[..., :3, :3] = rotmat
    out[..., :3, 3] = pos
    out[..., 3, 3] = 1
    return out


class DifferentialInverseKinematicsAction9D(DifferentialInverseKinematicsAction):

    @property
    def action_dim(self) -> int:
        return 9

    """ Differential IK action that takes 9D end-effector pose changes (position + 6D rotation) as input. """
    def __init__(self, cfg: actions_cfg.DifferentialInverseKinematicsActionCfg, env: ManagerBasedEnv):

        # initialize the action term
        super().__init__(cfg, env)

        # resolve the joints over which the action term is applied
        self._joint_ids, self._joint_names = self._asset.find_joints(self.cfg.joint_names)
        self._num_joints = len(self._joint_ids)
        # parse the body index
        body_ids, body_names = self._asset.find_bodies(self.cfg.body_name)
        if len(body_ids) != 1:
            raise ValueError(
                f"Expected one match for the body name: {self.cfg.body_name}. Found {len(body_ids)}: {body_names}."
            )
        # save only the first body index
        self._body_idx = body_ids[0]
        self._body_name = body_names[0]
        # check if articulation is fixed-base
        # if fixed-base then the jacobian for the base is not computed
        # this means that number of bodies is one less than the articulation's number of bodies
        if self._asset.is_fixed_base:
            self._jacobi_body_idx = self._body_idx - 1
            self._jacobi_joint_ids = self._joint_ids
        else:
            self._jacobi_body_idx = self._body_idx
            self._jacobi_joint_ids = [i + 6 for i in self._joint_ids]

        # log info for debugging
        omni.log.info(
            f"Resolved joint names for the action term {self.__class__.__name__}:"
            f" {self._joint_names} [{self._joint_ids}]"
        )
        omni.log.info(
            f"Resolved body name for the action term {self.__class__.__name__}: {self._body_name} [{self._body_idx}]"
        )
        # Avoid indexing across all joints for efficiency
        if self._num_joints == self._asset.num_joints:
            self._joint_ids = slice(None)

        # create the differential IK controller
        self._ik_controller = DifferentialIKController(
            cfg=self.cfg.controller, num_envs=self.num_envs, device=self.device
        )

        # create tensors for raw and processed actions
        self._raw_actions = torch.zeros(self.num_envs, 9, device=self.device)
        self._processed_actions = torch.zeros(self.num_envs, 7, device=self.device)

        # save the scale as tensors
        self._scale = torch.zeros((self.num_envs, 7), device=self.device)
        self._scale[:] = torch.tensor(self.cfg.scale, device=self.device)

        # convert the fixed offsets to torch tensors of batched shape
        if self.cfg.body_offset is not None:
            self._offset_pos = torch.tensor(self.cfg.body_offset.pos, device=self.device).repeat(self.num_envs, 1)
            self._offset_rot = torch.tensor(self.cfg.body_offset.rot, device=self.device).repeat(self.num_envs, 1)
        else:
            self._offset_pos, self._offset_rot = None, None

        # parse clip
        if self.cfg.clip is not None:
            if isinstance(cfg.clip, dict):
                self._clip = torch.tensor([[-float("inf"), float("inf")]], device=self.device).repeat(
                    self.num_envs, 7, 1
                )
                index_list, _, value_list = string_utils.resolve_matching_names_values(self.cfg.clip, self._joint_names)
                self._clip[:, index_list] = torch.tensor(value_list, device=self.device)
            else:
                raise ValueError(f"Unsupported clip type: {type(cfg.clip)}. Supported types are dict.")

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        # convert 6D rotation to quaternion
        target_pose_matrix = pose10d_to_mat(actions[:, :9])
        target_quat = math_utils.quat_from_matrix(target_pose_matrix[:, :3, :3])
        # concatenate position and quaternion
        target_pos = target_pose_matrix[:, :3, 3]
        # target_pos[:, 2] += 0.05
        actions = torch.cat([target_pos, target_quat, actions[:, 9:]], dim=-1)
        # store the raw actions
        self._processed_actions[:] = actions * self._scale
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(
                self._processed_actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1]
            )
        # obtain quantities from simulation
        ee_pos_curr, ee_quat_curr = self._compute_frame_pose()
        # set command into controller
        self._ik_controller.set_command(self._processed_actions, ee_pos_curr, ee_quat_curr)


class BinaryJointPositionAction(binary_joint_actions.BinaryJointPositionAction):
    cfg: FrankaBinaryJointPositionActionCfg

    def process_actions(self, actions: torch.Tensor):
        # ZIFAN: Franka gripper action has 0.5 as the threshold
        # store the raw actions
        self._raw_actions[:] = actions
        # compute the binary mask
        if actions.dtype == torch.bool:
            # true: close, false: open
            binary_mask = actions == 0
        else:
            # true: close, false: open
            binary_mask = actions > 0.5
        if self.cfg.flip_actions:
            binary_mask = ~binary_mask
        # compute the command
        self._processed_actions = torch.where(binary_mask, self._close_command, self._open_command)
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(
                self._processed_actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1]
            )


class ContinuousGripperJointPositionAction(binary_joint_actions.BinaryJointPositionAction):
    cfg: FrankaBinaryJointPositionActionCfg

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        # compute the command
        commanded_actions = torch.cat([
            actions[:, [0]],
            -actions[:, [0]]
        ], dim=-1)
        self._processed_actions = commanded_actions
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(
                self._processed_actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1]
            )
