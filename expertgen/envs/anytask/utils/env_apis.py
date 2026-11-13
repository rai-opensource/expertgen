# Copyright (c) 2024-2025 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

import math
import numpy as np
import torch
from collections.abc import Sequence
from typing import Any

# from expertgen.envs.anytask.utils.constants import SCENEGEN_WORKSPACE_LIMITS
from expertgen.envs.anytask.utils.observation_utils import get_world_to_ee_transform
from expertgen.envs.anytask.utils.util import (
    boxes_do_not_intersect_batch,
    boxes_inside_batch,
    boxes_xy_diag_norm,
    transform_3d_bounding_boxes,
)

import isaaclab.utils.math as math_utils

SCENEGEN_WORKSPACE_LIMITS = np.array([[0.25, -0.50, 0.00], [0.65, 0.18, 0.35]])

# -----util funcs that will not be called by generated code-------

def step_sim(env, save_action=False, count_step=True, save_action_env_ids=None, action=None):
    if action is None:
        robot = env.unwrapped.scene._articulations["robot"]
        actuated_joints_names = env.scene.cfg.robot.arm_actuated_joints + env.scene.cfg.robot.gripper_actuated_joints
        joint_ids, _ = robot.find_joints(actuated_joints_names)
        action = robot.data.joint_pos[:, joint_ids].clone()
        # handle gripper action targets
        # Check if absolute value of the last gripper joint is smaller than opening_angle - 0.02
        # If so, set target gripper joints to closing angle to hold still
        # last_gripper_joint = action[:, -1]
        # threshold = env.scene.cfg.robot.gripper_opening_angle - 0.02
        # should_close = torch.abs(last_gripper_joint) < threshold
        # print (f"set envs {should_close} to closing angle")
        # action[should_close, -2:] = env.scene.cfg.robot.gripper_closing_angle

    action = action.to(env.device)
    if save_action_env_ids is None:
        save_action_env_ids = env.scene._articulations["robot"]._ALL_INDICES
    if save_action and env.controller.vpl_saver is not None:
        env.controller.vpl_saver.store(action, env, env_ids=save_action_env_ids)
    if save_action and env.controller.debug_saver is not None:
        env.controller.debug_saver.store(action, env, env_ids=save_action_env_ids)
    env.unwrapped.scene.write_data_to_sim()
    if isinstance(env.cfg, (FrankaGenRLCameraRecordingEnvCfg, FrankaGenMPRecordingEnvCfg)) or getattr(env.cfg, 'add_camera_sensors', False):
        env.unwrapped.sim.step(render=True)
    else:
        env.unwrapped.sim.step(render=True)
    env.unwrapped.scene.update(dt=env.unwrapped.physics_dt)
    if count_step:
        env._global_step += 1
        env._step_counter += 1
    env._get_observations()


def get_internal_id_by_external_id(env: Any, external_id: int) -> str:
    try:
        return env.cfg.episode_cfg["internal_ids"][str(external_id)]
    except KeyError:
        return env.cfg.episode_cfg["internal_ids"][int(external_id)]


def get_external_id_by_internal_id(env: Any, internal_id: str) -> int:
    return env.cfg.episode_cfg["external_ids"][internal_id]


def get_object_by_internal_id(env: Any, internal_id: str) -> Any:
    if internal_id in env.cfg.episode_cfg["articulated_objects"]:
        return env.scene._articulations[internal_id]
    else:
        return env.scene._rigid_objects[internal_id]


def to_same_device(*args: Any) -> list[Any]:
    device = torch.device("cpu")
    new_vars = []
    for x in args:
        if isinstance(x, torch.Tensor):
            if x.device != torch.device("cpu"):
                device = x.device
    for x in args:
        if isinstance(x, np.ndarray):
            new_vars.append(torch.from_numpy(x, device=device))
        elif isinstance(x, torch.Tensor):
            if x.device != device:
                new_vars.append(x.to(device))
            else:
                new_vars.append(x)
        else:
            new_vars.append(x)
    return new_vars


def _place_object_collision_free(
    env: Any,
    object_id: int,
    proposed_position: torch.Tensor,
    proposed_rotation: torch.Tensor,
    env_ids: torch.Tensor | None = None,
    _in_reset: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """check and adjust the `proposed_position` to ensure object `object_id` is placed collision-free wrt other
        objects placed in the scene. Working in env local coordinates.

    Args:
        env (Any): env
        object_id (int): object external id
        proposed_position (torch.Tensor): proposed object placement position
        proposed_rotation (torch.Tensor): proposed object rotation in quat
        env_ids (torch.Tensor | None, optional): env ids. Defaults to None.
        _in_reset (bool, optional): if in reset. Defaults to False. Note: this function should only be called in reset.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: add object success and adjusted proposed position
    """

    if env_ids is None:
        env_ids = env.scene._articulations["robot"]._ALL_INDICES
    N = len(env_ids)
    object_internal_id = get_internal_id_by_external_id(env, object_id)

    # calculate the bboxes of other objects
    other_object_bboxes = []
    other_object_translations = []
    for other_object_internal_id in env.all_object_internal_ids:
        if other_object_internal_id != object_internal_id:
            other_external_id = get_external_id_by_internal_id(env, other_object_internal_id)
            translations = get_object_position(env, other_external_id, env_ids=env_ids, _in_reset=_in_reset)  # (N, 3)
            # skip the objects that have not been placed yet
            if (translations[..., 2] < -5).all():
                continue
            other_object_bbox = get_object_bbox(
                env, other_external_id, env_ids, _in_reset=_in_reset, _return_minmax=False
            )
            other_object_bboxes.append(other_object_bbox)
            other_object_translations.append(translations)

    # if no other objects placed, no collision
    num_other_objects = len(other_object_bboxes)
    if num_other_objects == 0:
        return torch.ones(N, dtype=torch.bool, device=env.device), proposed_position
    # (N*M, 8, 3), M is the number of other objects that have been placed
    other_object_bboxes = torch.cat(other_object_bboxes, dim=0)
    other_object_translations = torch.cat(other_object_translations, dim=0)

    object_bbox_concanicolized = env.canonicalize_object_bbox_corners[object_internal_id]  # (8, 3)
    rotation = math_utils.matrix_from_quat(proposed_rotation)  # (N, 3, 3)
    object_bbox_proposed = transform_3d_bounding_boxes(object_bbox_concanicolized, rotation, proposed_position)
    # repeat proposed object bbox, resulting in shape (N*M, 8, 3), the same as above so we can compute pairwisely
    object_bbox_proposed = object_bbox_proposed.repeat(num_other_objects, 1, 1)

    # check collision and push them
    inside = boxes_inside_batch(object_bbox_proposed, other_object_bboxes)
    no_collision = boxes_do_not_intersect_batch(object_bbox_proposed, other_object_bboxes)

    # initialize the distance to push away the proposed object from other objects, by 1cm incremental
    retry = 0
    pushed_away_coeff = 1.0
    collision_indices = ~no_collision & ~inside  # collision but not inside (N*M)

    # calculate diag norm on xy plane
    object_proposed_xy_diag_norm = boxes_xy_diag_norm(object_bbox_proposed)  # (N*M)
    other_objects_xy_diag_norm = boxes_xy_diag_norm(other_object_bboxes)  # (N*M)
    push_xy = torch.zeros((len(other_object_bboxes), 2), dtype=torch.float, device=env.device)  # (N*M, 2)

    while torch.sum(collision_indices) > 0 and retry < 10:
        # print (f"retry {retry}, proposed_position {proposed_position}")
        collision_env_ids = torch.nonzero(collision_indices.view(-1, N).any(dim=0)).flatten()
        all_pair_ids_in_collision_env = torch.cat(
            [collision_env_ids + j * N for j in range(num_other_objects)]
        )  # (N'*M)

        xy_direction_to_collision = torch.mean(other_object_bboxes[collision_indices][..., :2], dim=1) - torch.mean(
            object_bbox_proposed[collision_indices][..., :2], dim=1
        )  # (N_M', 2)
        distance_to_collision = torch.linalg.vector_norm(xy_direction_to_collision, dim=-1, keepdim=True)
        norm_direction_to_collision = xy_direction_to_collision / (distance_to_collision + 1e-7)  # (N_M', 2)

        # push away to make two bboxes further than sum of half diag of two bboxes
        half_diag_sum = (
            object_proposed_xy_diag_norm[collision_indices] + other_objects_xy_diag_norm[collision_indices]
        ) / 2  # (N_M')
        push_away_distance = half_diag_sum.unsqueeze(1) - distance_to_collision
        # (N_M', 2)
        push_xy[collision_indices] = -pushed_away_coeff * push_away_distance * norm_direction_to_collision
        # print (f"pushxy {push_xy}")

        # expand proposed position, shape (N*M, 3)
        proposed_position_expanded = proposed_position.repeat(num_other_objects, 1)
        # apply the push to proposed positions
        proposed_position_expanded[..., :2] += push_xy
        # update the proposed position by the average of pushing away direction,
        # according to env ids that have collision
        # TODO: <jshang> handle the average.
        proposed_position[collision_env_ids] = proposed_position_expanded.view(-1, N, 3).mean(dim=0)[collision_env_ids]
        # re-compute proposed object bboxes
        object_bbox_proposed = transform_3d_bounding_boxes(
            object_bbox_concanicolized, rotation, proposed_position
        ).repeat(num_other_objects, 1, 1)

        # only check collision on bboxes have collision, (N'*M)
        no_collision = boxes_do_not_intersect_batch(
            object_bbox_proposed[all_pair_ids_in_collision_env], other_object_bboxes[all_pair_ids_in_collision_env]
        )
        inside = boxes_inside_batch(
            object_bbox_proposed[all_pair_ids_in_collision_env], other_object_bboxes[all_pair_ids_in_collision_env]
        )

        collision_indices[all_pair_ids_in_collision_env] = ~no_collision & ~inside
        retry += 1
        # print (f"retry {retry}, collision after push {collision_indices}")
    within_workspace = check_within_workspace(
        env, object_id=object_id, proposed_position=proposed_position, env_ids=env_ids
    )
    ok = (~(collision_indices.view(-1, N).any(dim=0))) & within_workspace
    return ok, proposed_position


def axis_str_to_dir(axis_str: str) -> torch.Tensor:
    """Return the unit vector of positive X/Y/Z direction.

    Args:
        axis_str (str): axis string. X-Z or x-z.

    Returns:
        torch.Tensor: quat in Tensor (3, ).
    """
    if axis_str.lower() == "x":
        return torch.tensor([1.0, 0.0, 0.0], dtype=torch.float)
    elif axis_str.lower() == "y":
        return torch.tensor([0.0, -1.0, 0.0], dtype=torch.float)
    elif axis_str.lower() == "z":
        return torch.tensor([0.0, 0.0, 1.0], dtype=torch.float)


API_NOT_EXPOSED_TO_LLM = [
    "get_internal_id_by_external_id",
    "get_external_id_by_internal_id",
    "get_object_by_internal_id",
    "to_same_device",
    "step_sim",
    "_place_object_collision_free",
    "axis_str_to_dir",
]


# -----util funcs that will not be called by generated code END----


def get_object_position(
    env: Any, object_id: int, env_ids: torch.Tensor | None = None, _in_reset: bool = False
) -> torch.Tensor:
    """Get object's **current** position in environments.

    Args:
        env (Any): simulation environment.
        object_id (int): object id.
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Return:
        position (torch.Tensor): batched (x, y, z) of the object positions given the id. (N, 3) float tensor.
    """
    if _in_reset:
        return get_object_initial_position(env, object_id, env_ids, _in_reset=_in_reset)
    internal_id = get_internal_id_by_external_id(env, object_id)
    if env_ids is None:
        result = get_object_by_internal_id(env, internal_id).data.root_pos_w[:, :3].clone() - env.scene.env_origins
    else:
        result = (
            get_object_by_internal_id(env, internal_id).data.root_pos_w[env_ids, :3].clone()
            - env.scene.env_origins[env_ids]
        )

    # Ensure result is always 2D: (N, 3)
    if result.dim() == 1:
        result = result.unsqueeze(0)

    return result


def get_object_initial_position(
    env: Any, object_id: int, env_ids: torch.Tensor | None = None, _in_reset: bool = False
) -> torch.Tensor:
    """Get object's initial position in all environments.

    Args:
        env (Any): simulation environment.
        object_id (int): object id.
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Return:
        position (torch.Tensor): batched (x, y, z) of the object initial position given the id. (N, 3) float tensor.
    """
    internal_id = get_internal_id_by_external_id(env, object_id)

    if env_ids is None:
        result = env.init_obj_pose[internal_id][:, :3].clone() - env.scene.env_origins
    else:
        result = env.init_obj_pose[internal_id][env_ids, :3].clone() - env.scene.env_origins[env_ids]

    # Ensure result is always 2D: (N, 3)
    if result.dim() == 1:
        result = result.unsqueeze(0)

    return result


def get_object_last_position(env: Any, object_id: int, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Get object's position of at the previous step in all the environments.

    Args:
        env (Any): simulation environment
        object_id (int): object id
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Return:
        position (torch.Tensor): batched (x, y, z) of the object position at last step given the id.
            (N, 3) float tensor.
    """
    internal_id = get_internal_id_by_external_id(env, object_id)
    if env_ids is None:
        return env.last_obj_pose[internal_id][:, :3].clone() - env.scene.env_origins
    return env.last_obj_pose[internal_id][env_ids, :3].clone() - env.scene.env_origins[env_ids]


def get_object_rotation(
    env: Any, object_id: int, env_ids: torch.Tensor | None = None, _in_reset: bool = False
) -> torch.Tensor:
    """Get object's rotation in the given environment.

    Args:
        env (Any): simulation environment
        object_id (int): object id
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Return:
        rotation (torch.Tensor): batched quaternion rotation (w, x, y, z). (N, 4) float tensor.
    """
    if _in_reset:
        return get_object_initial_rotation(env, object_id, env_ids, _in_reset=_in_reset)
    internal_id = get_internal_id_by_external_id(env, object_id)
    if env_ids is None:
        return get_object_by_internal_id(env, internal_id).data.root_quat_w.clone()
    return get_object_by_internal_id(env, internal_id).data.root_quat_w.clone()


def get_object_initial_rotation(
    env: Any, object_id: int, env_ids: torch.Tensor | None = None, _in_reset: bool = False
) -> torch.Tensor:
    """Get object's initial rotation in all environments.

    Args:
        env (Any): simulation environment.
        object_id (int): object id.
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Return:
        rotation (torch.Tensor): batched quaternion (w, x, y, z) of the object rotation given the id.
    """
    internal_id = get_internal_id_by_external_id(env, object_id)
    if env_ids is None:
        return env.init_obj_pose[internal_id][:, 3:7].clone()

    return env.init_obj_pose[internal_id][env_ids, 3:7].clone()


def get_object_last_rotation(env: Any, object_id: int, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Get object's rotation of at the previous step in all the environments.

    Args:
        env (Any): simulation environment
        object_id (int): object id
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Return:
        rotation (torch.Tensor): batched quaternion (w, x, y, z) of the object rotation given the id.
    """
    internal_id = get_internal_id_by_external_id(env, object_id)
    if env_ids is None:
        return env.last_obj_pose[internal_id][:, 3:7].clone()
    return env.last_obj_pose[internal_id][env_ids, 3:7].clone()




def check_no_collision(
    env: Any,
    object_id: int,
    proposed_position: torch.Tensor,
    env_ids: torch.Tensor | None = None,
    _in_reset: bool = False,
) -> torch.Tensor:
    """Check if the proposed object in the proposed position will collide with other objects.

    Args:
        env (Any): simulation environment
        object_id (int): id of the object to be placed
        proposed_position (torch.Tensor): proposed (x, y, z) position to place the object. (N, 3).
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Returns:
        torch.Tensor: boolean tensor in shape (N, ). True if there is no collision
    """
    if env_ids is None:
        env_ids = env.scene._articulations["robot"]._ALL_INDICES
    N = len(env_ids)
    if _in_reset:
        # during reset, don't check collision here
        # add_object() will handle the collision during reset
        return torch.ones(N, dtype=torch.bool, device=env.device)

    object_internal_id = get_internal_id_by_external_id(env, object_id)
    object_bbox_concanicolized = env.canonicalize_object_bbox_corners[object_internal_id]  # (8, 3)
    # TODO: <jshang> replace proposed rotation with the actual value when we support it.
    rotation = (
        math_utils.matrix_from_quat(env.init_obj_pose[object_internal_id][0, 3:7]).unsqueeze(0).repeat(N, 1, 1)
    )  # (N, 3, 3)
    object_bbox_proposed = transform_3d_bounding_boxes(object_bbox_concanicolized, rotation, proposed_position)

    # calculate the bboxes of other objects
    other_object_bboxes = []
    for other_object_internal_id in env.all_object_internal_ids:
        if other_object_internal_id != object_internal_id:
            other_external_id = get_external_id_by_internal_id(env, other_object_internal_id)
            other_object_bbox = get_object_bbox(
                env, other_external_id, env_ids, _in_reset=_in_reset, _return_minmax=False
            )
            other_object_bboxes.append(other_object_bbox)

    # (N*M, 8, 3), M is the number of other objects that have been placed
    other_object_bboxes = torch.cat(other_object_bboxes, dim=0)
    # repeat proposed object bbox, resulting in shape (N*M, 8, 3), the same as above so we can compute pairwisely
    object_bbox_proposed = object_bbox_proposed.repeat(len(other_object_bboxes) // len(object_bbox_proposed), 1, 1)

    # check collision and push them
    inside = boxes_inside_batch(object_bbox_proposed, other_object_bboxes)
    no_collision = boxes_do_not_intersect_batch(object_bbox_proposed, other_object_bboxes)
    ok = (inside | no_collision).view(-1, N).all(dim=0)
    return ok


def get_workspace_limit(env: Any, env_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the workspace limit.

    Args:
        env (Any): simulation environment
        env_ids (torch.Tensor | None): not used
    Returns:
        tuple[torch.Tensor, torch.Tensor]: min limit (x, y, z) and max limit (x, y, z)
    """
    if hasattr(env, "get_workspace_limit"):
        return env.get_workspace_limit()
    else:
        # Return a predefined workspace limit.
        # probably the table boundary
        # return (np.array([0.19, -0.8, 0]), np.array([0.93, -0.4, 0]))
        return (
            torch.tensor(SCENEGEN_WORKSPACE_LIMITS[0], dtype=torch.float, device=env.device),
            torch.tensor(SCENEGEN_WORKSPACE_LIMITS[1], dtype=torch.float, device=env.device),
        )
        # return (torch.Tensor([0.19, -0.55, 0.0]).to(env.device), torch.Tensor([0.65, -0.12, 0.15]).to(env.device))


def sample_position_in_workspace(
    env: Any, workspace_limit: tuple[torch.Tensor, torch.Tensor], env_ids: torch.Tensor | None = None
) -> torch.Tensor:
    """sample a position in the workspace

    Args:
        env (Any): simulation environment
        workspace_limit (tuple[torch.Tensor, torch.Tensor]): workspace limit. Each limit is (3, ) tensor.
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Returns:
        Any: sampled position point coordinate in (x, y, z). (N, 3), N is number of envs.
    """
    lb, ub = workspace_limit
    limits = torch.stack((lb, ub)).transpose(0, 1).to(env.device)  # (3, 2)
    if env_ids is None:
        return math_utils.sample_uniform(limits[:, 0], limits[:, 1], (env.num_envs, limits.size(0)), device=env.device)
    return math_utils.sample_uniform(limits[:, 0], limits[:, 1], (len(env_ids), limits.size(0)), device=env.device)


def check_within_workspace(
    env: Any, object_id: int, proposed_position: torch.Tensor, env_ids: torch.Tensor = None
) -> bool:
    """Check if the proposed object can be place in the workspace

    Args:
        env (Any): simulation environment
        object_id (int): id of the object to be placed, not used
        proposed_position (torch.Tensor): proposed (x, y, z) position to place the object
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Returns:
        torch.Tensor: boolean tensor in shape (N, ). True if it can be in the workspace
    """
    # TODO: whether implement object size
    lb, ub = get_workspace_limit(env, env_ids)
    flag = torch.ones(len(proposed_position), dtype=torch.bool, device=env.device)
    for i, (lbax, ubax) in enumerate(zip(lb, ub)):
        if i == 2:  # z
            # TODO: fix skip z if have good z placement
            # flag = flag & (proposed_position[:, i] <= ubax)
            continue
        flag = flag & (proposed_position[:, i] >= lbax) & (proposed_position[:, i] <= ubax)
    return flag


def add_object_to_env(
    env: Any,
    object_id: int,
    position: torch.Tensor,
    env_ids: torch.Tensor | None = None,
    rotation: torch.Tensor | None = None,
    joint_states: dict[str, torch.Tensor] = {},
) -> torch.Tensor:
    """Add object to env, return if the object is successfully added.

    Args:
        env (Any): simulation environment
        object_id (int): object id
        position (torch.Tensor): position of this object
        env_ids (torch.Tensor | None): a list of environment instance ids. Defaults to None.
        rotation (torch.Tensor | None): euler angles in roll pitch yaw order describing the object rotation in (N, 3)
            Defaults to None. (random sampling yaw).
        joint_states (dict[str, torch.Tensor]): If the object is an articulated object, it is allowed to specify
            initial joint states by a dictionary like {"joint_name": a tensor, ...}. The tensor is shape (N, ).
            Defaults to {}.
    Returns:
        torch.Tensor: boolean tensor in shape (N, ) about if the object is successfully added.
    """
    # Randomize orientation of the object
    if env_ids is None:
        env.scene._articulations["robot"]._ALL_INDICES
    internal_id = get_internal_id_by_external_id(env, object_id)
    bbox = env.cfg.episode_cfg["objects"][object_id - 1]["bbox"]
    ori_position = position

    position = position.clone()
    position[:, 2] = (bbox[1][2] - bbox[0][2]) / 2

    # for our magic drawer
    asset_path = env.cfg.episode_cfg["objects"][object_id - 1]["asset_path"]
    if "two_layer_drawer" in asset_path:
        position[:, 2] -= (bbox[1][2] - bbox[0][2]) / 2

    if "two_layer_drawer" in asset_path or "/unit_" in asset_path or "3d_print" in asset_path:
        # SCENEGEN_WORKSPACE_LIMITS = np.array([[0.15, -0.68, 0.01], [0.65, -0.2, 0.01]])
        DRAWER_WORKSPACE_LIMITS = torch.tensor([[0.35, -0.55, 0.01], [0.55, -0.30, 0.01]], device=env.device)
        position[:, :2] = (
            position[:, :2] - torch.tensor(SCENEGEN_WORKSPACE_LIMITS[0, :2], device=env.device)
        ) / torch.tensor(SCENEGEN_WORKSPACE_LIMITS[1, :2] - SCENEGEN_WORKSPACE_LIMITS[0, :2], device=env.device) * (
            DRAWER_WORKSPACE_LIMITS[1, :2] - DRAWER_WORKSPACE_LIMITS[0, :2]
        ) + DRAWER_WORKSPACE_LIMITS[
            0, :2
        ]

    if rotation is None:
        if "drawer" in asset_path or "/unit_" in asset_path or "3d_print" in asset_path:
            rotation_range = {
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (-np.pi / 4, np.pi / 4),
            }
        else:
            rotation_range = {
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (-np.pi, np.pi),
            }
        obj = get_object_by_internal_id(env, internal_id)
        range_list = [rotation_range.get(key, (0.0, 0.0)) for key in ["roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=env.device)
        rand_samples = math_utils.sample_uniform(
            ranges[:, 0],
            ranges[:, 1],
            (len(env_ids), 3),
            device=env.device,
        )
        orientations = math_utils.quat_from_euler_xyz(rand_samples[:, 0], rand_samples[:, 1], rand_samples[:, 2])
    else:
        if isinstance(rotation, torch.Tensor):
            if len(rotation.size()) == 1:
                rotation = rotation.unsqueeze(0).repeat(len(env_ids), 1)
        if torch.max(rotation) > 10:
            # if the value range goes beyond rad, convert it to rad
            rotation = rotation / 180.0 * math.pi
        orientations = math_utils.quat_from_euler_xyz(rotation[:, 0], rotation[:, 1], rotation[:, 2])
        obj = get_object_by_internal_id(env, internal_id)
        # TODO: figure out how to align orientation for different assets
        # drawers' front face is negative y or pos x, this rotate them to all pos y,
        # plus the orientation from the initialization
    if "two_layer_drawer" in asset_path:
        orientations_delta = torch.tensor([0.0, 0.0, np.pi / 2], device=env.device).unsqueeze(0).repeat(len(env_ids), 1)
        orientations = math_utils.quat_mul(
            math_utils.quat_from_euler_xyz(
                orientations_delta[:, 0], orientations_delta[:, 1], orientations_delta[:, 2]
            ),
            orientations,
        )
    elif ("/unit_" in asset_path or "3d" in asset_path) and internal_id in env.scene._articulations:
        orientations_delta = torch.tensor([0.0, 0.0, np.pi], device=env.device).unsqueeze(0).repeat(len(env_ids), 1)
        orientations = math_utils.quat_mul(
            math_utils.quat_from_euler_xyz(
                orientations_delta[:, 0], orientations_delta[:, 1], orientations_delta[:, 2]
            ),
            orientations,
        )

    ok, position = _place_object_collision_free(
        env, object_id, proposed_position=position, proposed_rotation=orientations, env_ids=env_ids, _in_reset=True
    )

    # Set the object position and orientation
    ori_position[:] = position[:]  # modify the original position in-place
    position += env.scene.env_origins[env_ids]
    proposed_pose = torch.cat([position, orientations], dim=-1)
    obj.write_root_pose_to_sim(proposed_pose, env_ids=env_ids)

    # record init pos (global coordinates)
    env.init_obj_pose[internal_id][env_ids] = proposed_pose

    if internal_id in env.scene._articulations:
        if joint_states is not None and isinstance(joint_states, dict) and len(joint_states) > 0:
            joint_pos = env.scene._articulations[internal_id].data.default_joint_pos
            for joint_name in joint_states:
                state = joint_states[joint_name]
                joint_index = obj.find_joints(joint_name)[0][0]
                joint_pos[env_ids, joint_index] = state.to(env.device)
            joint_vel = torch.zeros_like(joint_pos[env_ids])
            env.scene._articulations[internal_id].write_joint_state_to_sim(
                joint_pos[env_ids], joint_vel, env_ids=env_ids
            )

    # return if the object is successfully added
    return ok


def get_object_list(env: Any, env_ids: torch.Tensor | None = None) -> list[dict[Any, Any]]:
    """Get the entire object list of the environment.

    Args:
        env (Any): simulation environment
        env_ids (torch.Tensor | None): unused. Just in case LLM writes code in this way.
    Returns:
        list[dict[Any, Any]]: object list. Each element is a dictionary about attributes of the object.
            {"object_id": ..., "path": ...}. object_id is external id
    """
    return env.cfg.episode_cfg["objects"]


def point_to_object_distance(
    env: Any, object_id: int, position: torch.Tensor, env_ids: torch.Tensor | None = None
) -> torch.Tensor:
    """Get the distance between the object (specify by object id) and a point.

    Args:
        env (Any): simulation environment
        object_id (int): object id
        position (torch.Tensor): (x, y, z) of the point
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Returns:
        torch.Tensor: the distance, float Tensor in shape (N, )
    """
    if env_ids is None:
        env_ids = env.scene._articulations["robot"]._ALL_INDICES
    object_position = get_object_position(env, object_id, env_ids)
    position = position.to(object_position.device)  # TODO: more type checks
    return torch.norm(object_position - position, dim=-1)


def get_robot_joint_positions(env: Any, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Get the current joint positions of the robot.

    Args:
        env (Any): simulation environment
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Returns:
        torch.Tensor: robot joint positions, float Tensor in shape (N, 9)
    """
    robot = env.unwrapped.scene._articulations["robot"]
    joint_positions = robot.data.joint_pos
    if env_ids is None:
        return joint_positions.clone()
    return joint_positions[env_ids].clone()


def get_robot_eef_orientation(env: Any, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Get the current end effector / gripper orientation of the robot.

    Args:
        env (Any): simulation environment
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Returns:
        torch.Tensor: robot eef orientation in quaternion (w, x, y, z), float Tensor in shape (N, 4)
    """
    if env_ids is None:
        return env.scene._articulations["robot"].data.body_quat_w[:, env.ee_link_idx].clone()
    return env.scene._articulations["robot"].data.body_quat_w[env_ids, env.ee_link_idx].clone()


def get_robot_eef_position(env: Any, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Get the current end effector / gripper position of the robot.

    Args:
        env (Any): simulation environment
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Returns:
        torch.Tensor: robot eef position in (x, y, z), float Tensor in shape (N, 3)
    """
    ee_position_w, _ = get_world_to_ee_transform(env)
    if env_ids is None:
        return ee_position_w.clone() - env.scene.env_origins
    return ee_position_w[env_ids].clone() - env.scene.env_origins[env_ids]


def get_robot_eef_last_position(env: Any, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Get the end effector / gripper position of the robot at the previous step.

    Args:
        env (Any): simulation environment
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Returns:
        torch.Tensor: robot last eef position in (x, y, z), float Tensor in shape (N, 3)
    """
    if env_ids is None:
        return env.last_ee_pose[:, :3].clone() - env.scene.env_origins
    return env.last_ee_pose[env_ids, :3].clone() - env.scene.env_origins[env_ids]


def get_robot_eef_initial_position(env: Any, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Get the end effector / gripper position of the robot at the previous step.

    Args:
        env (Any): simulation environment
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Returns:
        torch.Tensor: robot init eef position in (x, y, z), float Tensor in shape (N, 3)
    """
    if env_ids is None:
        return env.init_ee_pose[:, :3].clone() - env.scene.env_origins
    return env.init_ee_pose[env_ids, :3].clone() - env.scene.env_origins[env_ids]


def distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return the distance between two points a and b

    Args:
        a (torch.Tensor): batched point a in (x, y, z)
        b (torch.Tensor): batched point b in (x, y, z)

    Returns:
        torch.Tensor: batched distance between a and b
    """
    a, b = to_same_device(a, b)
    return torch.norm(a - b, dim=1)


def object_to_robot_eef_distance(env: Any, object_id: int, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Get the **current** distance between the object and the robot end effector / gripper.

    Args:
        env (Any): simulation environment
        object_id (int): id of the object
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Returns:
        torch.Tensor: batched distance in shape (N, )
    """
    object_position = get_object_position(env, object_id, env_ids=env_ids)
    eef_position = get_robot_eef_position(env, env_ids=env_ids)
    return distance(object_position, eef_position)


def point_to_robot_eef_distance(env: Any, point: torch.Tensor, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Get the distance between the point and the robot end effector / gripper.

    Args:
        env (Any): simulation environment
        point (torch.Tensor): point coordinate in (x, y, z)
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Returns:
        torch.Tensor: batched distance in shape (N, )
    """
    eef_position = get_robot_eef_position(env, env_ids=env_ids)
    return distance(point, eef_position)


def is_grasping_object(
    env: Any, object_id: int, part_name: str = "", force_thresh: float = 1.0, env_ids: torch.Tensor | None = None
) -> torch.Tensor:
    """Check if the robot is gripping the queried object (part).

    Args:
        env (Any): simulation environment
        object_id (int): object id
        part_name (str): name of the object part. Defaults to "" -- no object part specified.
            If the object is an articulated object and the `part_name` is empty or not found,
                return the gathered results of its parts by `or`.
            If the object is a rigid object, ignore the `part_name`.
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Returns:
        torch.Tensor: True if the robot is gripping the object (part)
    """
    if env_ids is None:
        env_ids = env.scene._articulations["robot"]._ALL_INDICES
    internal_id = get_internal_id_by_external_id(env, object_id)
    if internal_id not in env.cfg.episode_cfg["articulated_objects"]:
        return env.object_grasped[env_ids, env.cfg.episode_cfg["part_ids"][internal_id]].clone()
    else:
        if part_name not in env.cfg.episode_cfg["part_ids"][internal_id]:
            part_indices = list(env.cfg.episode_cfg["part_ids"][internal_id].values())
            return torch.any(env.object_grasped[env_ids, [part_indices]].clone(), dim=1)
        else:
            part_index = env.cfg.episode_cfg["part_ids"][internal_id][part_name]
            return env.object_grasped[env_ids, part_index].clone()


def success_grasp(env: Any, object_id: int, part_name: str = "", env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """return if the robot successfully grasp an object

    Args:
        env (Any): simulation environment
        object_id (int): object id
        part_name (str): name of the object part. Defaults to "" -- no object part specified.
            If the object is an articulated object and the `part_name` is empty or not found,
                return the gathered results of its parts by `or`.
            If the object is a rigid object, ignore the `part_name`.
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Returns:
        torch.Tensor: if the robot successfully grasp an object. boolean Tensor in shape (N, )
    """
    if env_ids is None:
        env_ids = env.scene._articulations["robot"]._ALL_INDICES
    internal_id = get_internal_id_by_external_id(env, object_id)
    if internal_id not in env.cfg.episode_cfg["articulated_objects"]:
        return env.success_grasped[env_ids, env.cfg.episode_cfg["part_ids"][internal_id]].clone()
    else:
        if part_name not in env.cfg.episode_cfg["part_ids"][internal_id]:
            part_indices = list(env.cfg.episode_cfg["part_ids"][internal_id].values())
            return torch.any(env.success_grasped[env_ids, [part_indices]].clone(), dim=1)
        else:
            part_index = env.cfg.episode_cfg["part_ids"][internal_id][part_name]
            return env.success_grasped[env_ids, part_index].clone()


def maintain_grasp(env: Any, object_id: int, part_name: str = "", env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """return if the robot maintains grasping an object

    Args:
        env (Any): simulation environment
        object_id (int): object id
        part_name (str): name of the object part. Defaults to "" -- no object part specified.
            If the object is an articulated object and the `part_name` is empty or not found,
                return the gathered results of its parts by `or`.
            If the object is a rigid object, ignore the `part_name`.
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Returns:
        bool: if the robot maintains grasping an object. boolean Tensor in shape (N, )
    """
    return success_grasp(env, object_id, part_name=part_name, env_ids=env_ids) & is_grasping_object(
        env, object_id, part_name=part_name, env_ids=env_ids
    )


def drop_grasp(env: Any, object_id: int, part_name: str = "", env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """return true if the robot drops the object that was being grasped

    Args:
        env (Any): simulation environment
        object_id (int): object id
        part_name (str): name of the object part. Defaults to "" -- no object part specified.
            If the object is an articulated object and the `part_name` is empty or not found,
                return the gathered results of its parts by `or`.
            If the object is a rigid object, ignore the `part_name`.
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Returns:
        bool: return if the robot drops the object that was being grasped. boolean Tensor in shape (N, )
    """
    if env_ids is None:
        env_ids = env.scene._articulations["robot"]._ALL_INDICES
    internal_id = get_internal_id_by_external_id(env, object_id)
    if internal_id not in env.cfg.episode_cfg["articulated_objects"]:
        return env.drop_grasped[env_ids, env.cfg.episode_cfg["part_ids"][internal_id]].clone()
    else:
        if part_name not in env.cfg.episode_cfg["part_ids"][internal_id]:
            part_indices = list(env.cfg.episode_cfg["part_ids"][internal_id].values())
            return torch.any(env.drop_grasped[env_ids, [part_indices]].clone(), dim=1)
        else:
            part_index = env.cfg.episode_cfg["part_ids"][internal_id][part_name]
            return env.drop_grasped[env_ids, part_index].clone()


def make_a_tensor(env: Any, vec: Sequence[float]) -> torch.Tensor:
    """Create a tensor on the same device as `env`.

    Args:
        env (Any): simulation environment
        vec (Sequence[float]): input sequence of numbers, could be tuple, list, or np.ndarray

    Returns:
        torch.Tensor: the tensor
    """
    return torch.tensor(vec, device=env.device)


def get_object_bbox(
    env: Any, object_id: int, env_ids: torch.Tensor | None = None, _in_reset: bool = False, _return_minmax=False
) -> torch.Tensor:
    """Get the bounding box that is specified by minimum point and maximum point on the diagonal.

    Args:
        env (Any): simulation environment
        object_id (int): object id
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.
    Returns:
        torch.Tensor: 8 corners of the object bounding box in shape (N, 8, 3).
    """
    if env_ids is None:
        env_ids = env.scene._articulations["robot"]._ALL_INDICES
    internal_id = get_internal_id_by_external_id(env, object_id)
    canonicalize_corners = env.canonicalize_object_bbox_corners[internal_id]
    # translations are already per env local coordinates
    translations = get_object_position(env, object_id, env_ids=env_ids, _in_reset=_in_reset)  # (N, 3)
    rotation_matrices = math_utils.matrix_from_quat(
        get_object_rotation(env, object_id, env_ids=env_ids, _in_reset=_in_reset)
    )  # (N, 3, 3)
    corners = transform_3d_bounding_boxes(canonicalize_corners, rotation_matrices, translations)
    if _return_minmax:
        return torch.min(corners, dim=1)[0], torch.max(corners, dim=1)[0]  # each (N, 3); torch.min() return tuples
    else:
        return corners


def get_articulated_obj_joint_state(
    env: Any, object_id: int, joint_name: str, env_ids: torch.Tensor | None = None
) -> torch.Tensor:
    """Get the joint position given an articualted object and a joint name.
    This is useful to determine how much to operate the joint together with the joint limit.

    Args:
        env (Any): simulation env.
        object_id (int): object id.
        joint_name (str): joint name.
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.

    Returns:
        torch.Tensor: joint positions, tensor (N,)
    """
    if env_ids is None:
        env_ids = env.scene._articulations["robot"]._ALL_INDICES
    internal_id = get_internal_id_by_external_id(env, object_id)
    obj = get_object_by_internal_id(env, internal_id)
    joint_index = obj.find_joints(joint_name)[0][0]
    return obj.data.joint_pos[env_ids, joint_index]  # (N, *)


def get_articulated_obj_joint_limits(
    env: Any, object_id: int, joint_name: str, env_ids: torch.Tensor | None = None
) -> torch.Tensor:
    """Get the joint limits given an articualted object and a joint name.
    This is useful to determine how much to operate the joint together with the joint position.

    Args:
        env (Any): simulation env.
        object_id (int): object id.
        joint_name (str): joint name.
        env_ids (torch.Tensor | None): if specified, return the information of env_ids only.

    Returns:
        torch.Tensor: joint limits, tensor (N, 2). The second dimension represents lower and upper limit.
    """
    if env_ids is None:
        env_ids = env.scene._articulations["robot"]._ALL_INDICES
    internal_id = get_internal_id_by_external_id(env, object_id)
    obj = get_object_by_internal_id(env, internal_id)
    joint_index = obj.find_joints(joint_name)[0][0]
    return obj._data.joint_pos_limits[env_ids, joint_index]


def get_articulated_obj_joint_operating_direction(
    env: Any, object_id: int, joint_name: str, env_ids: torch.Tensor | None = None
) -> torch.Tensor:
    """Get the end of effector direction of operating a joint for an articulated object, represented by an (N, 3) vector.
    This direction represents the positive direction of operating the joint (eg. open it). Don't use the axis in joint
        description.
    This API is often used together with `grasp()` to specify the orientation to grasping a handle related to that joint.
    However, to use this direction with `grasp()`, we should give the negative of this direction to make sure the
        gripper's orientation is correct, because the gripper direction should point to the negative of the operating
        direction. e.g.
            operating direction=get_articulated_obj_joint_operating_direction(...)
            grasp(..., eef_direction=-operating_direction)

    Args:
        env (Any): simulaton env.
        object_id (int): object id.
        joint_name (str): joint name.
        env_ids (torch.Tensor | None, optional): if specified, return the information of env_ids only.

    Returns:
        torch.Tensor: direction represented by a vector, normalized to unit length, tensor of shape (N, 3).
    """
    if env_ids is None:
        env_ids = env.scene._articulations["robot"]._ALL_INDICES
    internal_id = get_internal_id_by_external_id(env, object_id)
    obj = get_object_by_internal_id(env, internal_id)
    joint_type = env.cfg.episode_cfg["object_metadata"][internal_id][joint_name]["type"]
    parent_name = env.cfg.episode_cfg["object_metadata"][internal_id][joint_name]["parent"].split("/")[2]
    parent_part_index = obj.find_bodies(parent_name)[0][0]
    if joint_type == "prismatic":
        # TODO: figure out how to fix assets
        if "two_layer_drawer" in env.cfg.episode_cfg["objects"][object_id - 1]["asset_path"]:
            joint_axis_str = "X"
        else:
            joint_axis_str = env.cfg.episode_cfg["object_metadata"][internal_id][joint_name]["attributes"][
                "physics:axis"
            ]
        # (N, 3, 1)
        joint_axis = axis_str_to_dir(joint_axis_str).to(env.device).unsqueeze(0).repeat(len(env_ids), 1).unsqueeze(2)
        parent_part_rotation = math_utils.matrix_from_quat(obj.data.body_quat_w[env_ids, parent_part_index])
        parent_part_init_rotation = env.init_rot_parts[internal_id][parent_part_index]
        rotation = parent_part_rotation @ parent_part_init_rotation.T.unsqueeze(0)  # (N, 3, 3)
        operate_dir = torch.bmm(rotation, joint_axis).squeeze(2)  # (N, 3, 1) -> (N, 3)
        operate_dir = operate_dir / (torch.linalg.vector_norm(operate_dir, dim=-1, keepdim=True) + 1e-6)
    else:
        raise NotImplementedError(f"{joint_type} is not supported for getting operating direction")
    return operate_dir


def get_articulated_obj_part_pos(
    env: Any,
    object_id: int,
    part_name: str,
    env_ids: torch.Tensor | None = None,
    _use_bbox_center: bool = False,
    _in_reset: bool = False,
) -> torch.Tensor:
    """Get position of a part of an articulated object

    Args:
        env (Any): env
        object_id (int): object id
        part_name (str): name of the part
        env_ids (torch.Tensor | None, optional): env id. Defaults to None.

    Returns:
        torch.Tensor: part position (N, 3)
    """
    if _use_bbox_center:
        # bbox (N, 8, 3)
        bbox = get_articulated_obj_part_bbox(
            env, object_id, part_name, env_ids, _in_reset=_in_reset, _return_minmax=False
        )
        center = torch.mean(bbox, dim=1)
        return center  # (N, 3)
    else:
        if env_ids is None:
            env_ids = env.scene._articulations["robot"]._ALL_INDICES
        internal_id = get_internal_id_by_external_id(env, object_id)
        obj = get_object_by_internal_id(env, internal_id)
        part_index = obj.find_bodies(part_name)[0][0]
        if _in_reset:
            translation = (
                get_object_position(env, object_id, env_ids=env_ids, _in_reset=_in_reset)
                + env.init_pos_parts_local[internal_id][part_index]
            )
            return translation
        else:
            return obj.data.body_pos_w[env_ids, part_index, :3] - env.scene.env_origins[env_ids]


def get_articulated_obj_part_rotation(
    env: Any, object_id: int, part_name: str, env_ids: torch.Tensor | None = None
) -> torch.Tensor:
    """Get rotation of a part of an articulated object

    Args:
        env (Any): env
        object_id (int): object id
        part_name (str): name of the part
        env_ids (torch.Tensor | None, optional): env id. Defaults to None.

    Returns:
        torch.Tensor: part rotation
    """
    if env_ids is None:
        env_ids = env.scene._articulations["robot"]._ALL_INDICES
    internal_id = get_internal_id_by_external_id(env, object_id)
    obj = get_object_by_internal_id(env, internal_id)
    part_index = obj.find_bodies(part_name)[0][0]
    return obj.data.body_quat_w[env_ids, part_index, :4]


def get_articulated_obj_part_bbox(
    env: Any,
    object_id: int,
    part_name: str,
    env_ids: torch.Tensor | None = None,
    _return_minmax: bool = False,
    _in_reset: bool = False,
) -> torch.Tensor:
    """_summary_

    Args:
        env (Any): env
        object_id (int): object id
        part_name (str): name of the part
        env_ids (torch.Tensor | None, optional): env ids. Defaults to None.

    Returns:
        torch.Tensor: 8 corners of the object bounding box in shape (N, 8, 3).
    """
    if env_ids is None:
        env_ids = env.scene._articulations["robot"]._ALL_INDICES
    internal_id = get_internal_id_by_external_id(env, object_id)
    # check if the object is articulated object. If not, ignore the part name and return the object bbox
    if internal_id not in env.scene._articulations:
        return get_object_bbox(env, object_id, env_ids=env_ids, _in_reset=_in_reset, _return_minmax=_return_minmax)
    obj = get_object_by_internal_id(env, internal_id)
    part_index = obj.find_bodies(part_name)[0][0]
    if _in_reset:
        translation = (
            get_object_position(env, object_id=object_id, env_ids=env_ids, _in_reset=_in_reset)
            + env.init_pos_parts_local[internal_id][part_index]
        )
        rotation = math_utils.matrix_from_quat(
            get_object_rotation(env, object_id=object_id, env_ids=env_ids, _in_reset=_in_reset)
        )
    else:
        translation = obj.data.body_pos_w[env_ids, part_index]
        rotation = math_utils.matrix_from_quat(obj.data.body_quat_w[env_ids, part_index])
        init_rotation = env.init_rot_parts[internal_id][part_index]
        rotation = rotation @ init_rotation.T.unsqueeze(0)
    canonicalize_bbox_part = env.canonicalize_object_bbox_corners_parts[internal_id][part_index]
    bbox_part = transform_3d_bounding_boxes(canonicalize_bbox_part, rotation, translation)
    if not _in_reset:
        # we already use per env local coordinates for `_in_reset=True``
        bbox_part -= env.scene.env_origins[env_ids].unsqueeze(1)
    if _return_minmax:
        return torch.min(bbox_part, dim=1)[0], torch.max(bbox_part, dim=1)[0]
    else:
        return bbox_part


def sample_orientation_facing_towards_robot(env: Any, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Return a random orientation (represented by euler angles (in rad)) that make the object's default pose
    facing towards the robot. This is useful for manipulating articulated objects and some rigid objects.

    Args:
        env (Any): env
        env_ids (torch.Tensor | None): env ids. Defaults to None.

    Returns:
        torch.Tensor: orientation represented by euler angles (rad) roll (rotation wrt x) pitch (y) yaw (z), shape (N, 3).
    """
    if env_ids is None:
        env_ids = env.scene._articulations["robot"]._ALL_INDICES
    rotation_range = {
        "roll": (0.0, 0.0),
        "pitch": (0.0, 0.0),
        "yaw": (-np.pi / 4, np.pi / 4),
    }
    range_list = [rotation_range.get(key, (0.0, 0.0)) for key in ["roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=env.device)
    rand_samples = math_utils.sample_uniform(
        ranges[:, 0],
        ranges[:, 1],
        (len(env_ids), 3),
        device=env.device,
    )
    return rand_samples


def zero_rewards(env: Any, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Return a zero reward tensor.

    Args:
        env (Any): simulation environment
        env_ids (torch.Tensor | None): not used
    Returns:
        torch.Tensor: zero reward tensor
    """
    if env_ids is None:
        return torch.zeros((env.num_envs,), dtype=torch.float, device=env.device)
    else:
        return torch.zeros((len(env_ids),), dtype=torch.float, device=env.device)


def _format_log_template(log_dict: dict[str, Any] | None, index: int, num_envs: int) -> str | None:
    """Format log string per env using the template and args in the log_dict

    Args:
        log_dict (dict[str, Any] | None): dict that has format {"template":<fstring template>, "kwargs":{<key>:<value>}}
        index (int): index
        num_envs (int): number of total envs to check if we need to take an element or the entire tensor for a value.

    Returns:
        str: formatted string
    """
    if log_dict is None:
        return None
    if isinstance(log_dict, str):
        return log_dict
    if isinstance(log_dict, dict) and log_dict.get("template") is None:
        return None
    if (
        ("kwargs" not in log_dict)
        or (log_dict["kwargs"] is None)
        or (not isinstance(log_dict["kwargs"], dict))
        or (isinstance(log_dict["kwargs"], dict) and len(log_dict["kwargs"]) == 0)
    ):
        return log_dict["template"]

    log_kwargs = {}
    for k in log_dict["kwargs"]:
        # if log content is an iterable
        if isinstance(log_dict["kwargs"][k], (list, tuple, torch.Tensor, np.ndarray)):
            # if it is an iterable but does not match number of environment
            # meaning that it is the value for all environments
            # (scripted policy caveat: now scripted policy is executed one env by one env,
            #   and log is only used in scripted policy so far, so num_envs will always be 1,
            #   which is useful for handling tensors with length 3 like positions)
            if (
                isinstance(log_dict["kwargs"][k], torch.Tensor)
                and len(log_dict["kwargs"][k].size()) == 1
                and log_dict["kwargs"][k].size(0) != num_envs
            ):
                v = log_dict["kwargs"][k]
            # otherwise, take the value of that index
            else:
                v = log_dict["kwargs"][k][index]
            if torch.is_tensor(v) and torch.numel(v) == 1:
                v = v.item()
            else:
                v = str(v.tolist()) if torch.is_tensor(v) else str(v)
        else:
            v = str(log_dict["kwargs"][k])
        log_kwargs[k] = v
    return log_dict["template"].format(**log_kwargs)


def log_step_description(
    env: Any,
    env_ids: torch.Tensor | None = None,
    before_step: dict[str, Any] | None = None,
    action_todo: dict[str, Any] | None = None,
    after_step: dict[str, Any] | None = None,
) -> None:
    """Log your explanation for each step / skill you execute. Either give both `before_step` and `action_todo` (before
    executing the step), or give `after_step` (after executing the step).
        - `before_step`: before each step, describe the current environment, like including the status of the objects of
            interest for the next action and the robot
        - `action_todo`: before each step, describe the details of the action you will do at this step, involved
            objects, and any other information
        - `after_step`: after each step, describe the outcome of the step you just take, similar to `before_step`
    For each field, use the format {
        "template": <a string (parameterized fields optional)>,
        "kwargs": {<key that matches field in template>: <value>}
    }. This allows us to format a sentence for each individual environment.
    If there no parameter fields in template, `kwargs` can be an empty dictionary.
    For example:
    ```
        log_step_description(
            env,
            before_step={
                "template": "object A is at position {object_a_position}. Robot eef is at position {robot_eef_position}"
                "kwargs": {
                    "object_a_position": get_object_position(env, object_a_id),
                    "robot_eef_position": get_robot_eef_position(env),
                }
            action_todo=...,
        })
    ```

    Args:
        env (Any): simulation environment.
        env_ids (torch.Tensor | None): environment ids. Defaults to None.
        before_step (dict[str, Any] | None): description of the env before each step. Defaults to None.
        action_todo (dict[str, Any] | None): description of the action you will take at this step. Defaults to None.
        after_step (dict[str, Any] | None): description of the env after you take the step. Defaults to None.
    """
    if env_ids is None:
        env_ids = env.scene._articulations["robot"]._ALL_INDICES
    contents = []
    num_envs = len(env_ids)
    for i in range(num_envs):
        contents.append({
            "step_description": {
                "before_step": _format_log_template(before_step, i, num_envs=num_envs),
                "action_todo": _format_log_template(action_todo, i, num_envs=num_envs),
                "after_step": _format_log_template(after_step, i, num_envs=num_envs),
            }
        })

    env.phase_log.add(steps=env._step_counter[env_ids], contents=contents)


def is_object_contained_in_bbox(
    env: Any, object_id: int, outer_bbox: torch.Tensor, margin: float = 0.01
) -> torch.Tensor:
    """
    Return True if the object is fully contained within the bounding box corners for all environments.
    Args:
        env: simulation environment
        object_id: object id
        outer_bbox: (N, 8, 3) tensor of bounding box corners
        margin: extra margin to add to the bounding box min-max corners
    Returns:
        torch.Tensor: (N,) bool tensor, True if the object is fully contained in the bounding box for all environments, False otherwise.
    """
    # TODO: This currently only checks for axis aligned boxes, need to add functionality for non-axis aligned bboxes
    inner_object_corners = get_object_bbox(env, object_id)
    inner_min = inner_object_corners.min(dim=1).values  # (N, 3)
    inner_max = inner_object_corners.max(dim=1).values  # (N, 3)
    outer_min = outer_bbox.min(dim=1).values + margin
    outer_max = outer_bbox.max(dim=1).values - margin
    return ((inner_min >= outer_min) & (inner_max <= outer_max)).all(dim=-1)
