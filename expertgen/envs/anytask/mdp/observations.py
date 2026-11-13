# Copyright (c) 2024-2025 Boston Dynamics AI Institute LLC. All rights reserved.

from isaaclab.envs.manager_based_env import ManagerBasedEnv
import torch

import isaaclab.utils.math as math_utils

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.assets import RigidObject, Articulation
from isaaclab.utils.math import matrix_from_quat
from isaaclab.sensors import Camera, RayCasterCamera, TiledCamera

from expertgen.envs.anytask.utils import env_apis
from expertgen.envs.anytask.envs.manager_based import FrankaGenMPEnv

from .utils import update_api_in_namespace


def joint_pos_gripper(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    binary_gripper: bool = False,
) -> torch.Tensor:
    """ Get the joint positions of the robot, with the last two joints (gripper) converted to binary values."""
    # extract the used quantities (to enable type-hinting)
    robot: Articulation = env.scene[asset_cfg.name]
    arm_actuated_joint_names = env.scene.cfg.robot.arm_actuated_joints
    gripper_actuated_joint_names = env.scene.cfg.robot.gripper_actuated_joints

    arm_actuated_joint_idx, _ = robot.find_joints(arm_actuated_joint_names)
    arm_joint_position = robot.data.joint_pos[:, arm_actuated_joint_idx]
    gripper_joint_idx, _ = robot.find_joints(gripper_actuated_joint_names)
    gripper_joint_position = robot.data.joint_pos[:, gripper_joint_idx]
    if binary_gripper:
        gripper_joint_position = torch.where(
            gripper_joint_position > 0.05,
            torch.ones_like(gripper_joint_position, device=gripper_joint_position.device),
            torch.zeros_like(gripper_joint_position, device=gripper_joint_position.device),
        )
        # gripper_action = env.action_manager.get_term("gripper_action")
        # gripper_joint_position = torch.cat([
        #     gripper_action.raw_actions,
        #     -gripper_action.raw_actions
        # ], dim=1)
    return torch.cat((
        arm_joint_position,
        gripper_joint_position
    ), dim=-1)

def joint_pos_w_binary_gripper(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """ Get the joint positions of the robot, with the last two joints (gripper) converted to binary values."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    joint_position = asset.data.joint_pos[:, asset_cfg.joint_ids].clone()
    # to align with the binary joint position from VPL
    gripper_action_term = env.action_manager.get_term("gripper_action")
    gripper_action = gripper_action_term.raw_actions[-1]
    if gripper_action_term.cfg.flip_actions:
        gripper_action = 1 - gripper_action
    return torch.cat((
        joint_position[:, :7],
        (1 - gripper_action).unsqueeze(1).repeat(env.num_envs, 2)
    ), dim=-1)

def object_positions(
    env: FrankaGenMPEnv,
    num_objects: int = -1,
) -> torch.Tensor:
    """Get the positions of all objects in the environment. (order decided by the internal IDs)
    """
    if hasattr(env.cfg, "episode_cfg") and env.cfg.episode_cfg is not None:
        ns = {}
        update_api_in_namespace(env_apis, ns)
        globals().update(ns)

        object_position_list = []

        num_rigid_objects = 0
        for obj_internal_id in env.all_object_internal_ids:
            if obj_internal_id in env.scene.rigid_objects:
                # this will make sure the object order aligns with the VPL data recording
                obj: RigidObject = env_apis.get_object_by_internal_id(env, obj_internal_id)
                obj_pos = obj.data.root_state_w[:, :3] - env.scene.env_origins[:, :3]
                object_position_list.append(obj_pos)
                num_rigid_objects += 1

        if num_objects == -1:
            num_objects = num_rigid_objects
        object_positions = torch.zeros(env.num_envs, num_objects * 3, device=env.device)

        if object_position_list:
            object_positions[:, :len(object_position_list)*3] = torch.cat(object_position_list, dim=-1)
            return object_positions
        else:
            return object_positions
    else:
        raise ValueError("The environment does not have episode_cfg defined.")

def object_rotations_6d(
    env: FrankaGenMPEnv,
    num_objects: int = -1
) -> torch.Tensor:
    """Get the 6D rotations of all objects in the environment. (order decided by the internal IDs)
    """
    if hasattr(env.cfg, "episode_cfg") and env.cfg.episode_cfg is not None:
        ns = {}
        update_api_in_namespace(env_apis, ns)
        globals().update(ns)

        object_rotation_list = []

        num_rigid_objects = 0
        for obj_internal_id in env.all_object_internal_ids:
            if obj_internal_id in env.scene.rigid_objects:
                # this will make sure the object order aligns with the VPL data recording
                obj: RigidObject = env_apis.get_object_by_internal_id(env, obj_internal_id)
                obj_quat = obj.data.root_quat_w.clone()
                obj_rot_matrix = matrix_from_quat(obj_quat)
                obj_rot_6d = obj_rot_matrix[:, :2, :].reshape(obj_rot_matrix.shape[0], 6)
                object_rotation_list.append(obj_rot_6d)
                num_rigid_objects += 1

        if num_objects == -1:
            num_objects = num_rigid_objects

        object_rotations = torch.zeros(env.num_envs, num_objects * 6, device=env.device)

        if object_rotation_list:
            object_rotations[:, :len(object_rotation_list)*6] = torch.cat(object_rotation_list, dim=-1)
            return object_rotations
        else:
            return object_rotations
    else:
        raise ValueError("The environment does not have episode_cfg defined.")

def object_rotations(
    env: FrankaGenMPEnv,
    num_objects: int = -1
) -> torch.Tensor:
    """Get the quaternion of all objects in the environment. (order decided by the internal IDs)
    """
    if hasattr(env.cfg, "episode_cfg") and env.cfg.episode_cfg is not None:
        ns = {}
        update_api_in_namespace(env_apis, ns)
        globals().update(ns)

        object_rotation_list = []

        num_rigid_objects = 0
        for obj_internal_id in env.all_object_internal_ids:
            if obj_internal_id in env.scene.rigid_objects:
                # this will make sure the object order aligns with the VPL data recording
                obj: RigidObject = env_apis.get_object_by_internal_id(env, obj_internal_id)
                obj_quat = obj.data.root_quat_w.clone()
                object_rotation_list.append(obj_quat)
                num_rigid_objects += 1

        if num_objects == -1:
            num_objects = num_rigid_objects

        object_rotations = torch.zeros(env.num_envs, num_objects * 4, device=env.device)
        if object_rotation_list:
            object_rotations[:, :len(object_rotation_list)*4] = torch.cat(object_rotation_list, dim=-1)
            return object_rotations
        else:
            return object_rotations
    else:
        raise ValueError("The environment does not have episode_cfg defined.")

def articulated_root_pos(
    env: FrankaGenMPEnv,
    num_objects: int = -1
) -> torch.Tensor:
    """Get the root positions of all articulated objects in the environment. (order decided by the internal IDs)
    """
    if hasattr(env.cfg, "episode_cfg") and env.cfg.episode_cfg is not None:
        ns = {}
        update_api_in_namespace(env_apis, ns)
        globals().update(ns)

        articulated_root_position_list = []

        num_articulated_objects = 0
        for obj_internal_id in env.all_object_internal_ids:
            if obj_internal_id in env.scene.articulations:
                # this will make sure the object order aligns with the VPL data recording
                obj: Articulation = env_apis.get_object_by_internal_id(env, obj_internal_id)
                obj_pos = obj.data.root_state_w[:, :3] - env.scene.env_origins[:, :3]
                articulated_root_position_list.append(obj_pos)
                num_articulated_objects += 1

        if num_objects == -1:
            num_objects = num_articulated_objects

        articulated_root_positions = torch.zeros(env.num_envs, num_objects * 3, device=env.device)

        if articulated_root_position_list:
            articulated_root_positions[:, :len(articulated_root_position_list)*3] = torch.cat(articulated_root_position_list, dim=-1)
            return articulated_root_positions
        else:
            return articulated_root_positions
    else:
        raise ValueError("The environment does not have episode_cfg defined.")

def articulated_root_rot_6d(
    env: FrankaGenMPEnv,
    num_objects: int = -1
) -> torch.Tensor:
    """Get the root 6D rotations of all articulated objects in the environment. (order decided by the internal IDs)
    """
    if hasattr(env.cfg, "episode_cfg") and env.cfg.episode_cfg is not None:
        ns = {}
        update_api_in_namespace(env_apis, ns)
        globals().update(ns)

        articulated_root_rotation_list = []

        num_articulated_objects = 0
        for obj_internal_id in env.all_object_internal_ids:
            if obj_internal_id in env.scene.articulations:
                # this will make sure the object order aligns with the VPL data recording
                obj: Articulation = env_apis.get_object_by_internal_id(env, obj_internal_id)
                obj_quat = obj.data.root_quat_w.clone()
                obj_rot_matrix = matrix_from_quat(obj_quat)
                obj_rot_6d = obj_rot_matrix[:, :2, :].reshape(obj_rot_matrix.shape[0], 6)
                articulated_root_rotation_list.append(obj_rot_6d)
                num_articulated_objects += 1

        if num_objects == -1:
            num_objects = num_articulated_objects

        articulated_root_rotations = torch.zeros(env.num_envs, num_objects * 6, device=env.device)

        if articulated_root_rotation_list:
            articulated_root_rotations[:, :len(articulated_root_rotation_list)*6] = torch.cat(articulated_root_rotation_list, dim=-1)
            return articulated_root_rotations
        else:
            return articulated_root_rotations
    else:
        raise ValueError("The environment does not have episode_cfg defined.")

def articulated_joint_pos(
    env: FrankaGenMPEnv,
    num_objects: int = -1
) -> torch.Tensor:
    """Get the joint positions (one joint per object!) of all articulated objects in the environment. (order decided by the internal IDs)
    """
    if hasattr(env.cfg, "episode_cfg") and env.cfg.episode_cfg is not None:
        ns = {}
        update_api_in_namespace(env_apis, ns)
        globals().update(ns)

        articulated_joint_position_list = []

        num_articulated_objects = 0
        for obj_internal_id in env.all_object_internal_ids:
            if obj_internal_id in env.scene.articulations:
                # this will make sure the object order aligns with the VPL data recording
                obj: Articulation = env_apis.get_object_by_internal_id(env, obj_internal_id)
                obj_joint_pos = obj.data.joint_pos.clone()
                articulated_joint_position_list.append(obj_joint_pos)
                num_articulated_objects += 1

        if num_objects == -1:
            num_objects = num_articulated_objects

        articulated_joint_positions = torch.zeros(env.num_envs, num_objects, device=env.device)

        if articulated_joint_position_list:
            articulated_joint_positions[:, :len(articulated_joint_position_list)] = torch.cat(articulated_joint_position_list, dim=-1)
            return articulated_joint_positions
        else:
            return articulated_joint_positions
    else:
        raise ValueError("The environment does not have episode_cfg defined.")

def task_index_one_hot(
    env: ManagerBasedRLEnv,
    num_tasks: int
) -> torch.Tensor:
    """Get the task index for each environment."""
    if hasattr(env.cfg, "task_index") and env.cfg.task_index is not None:
        task_index = env.cfg.task_index
        return torch.nn.functional.one_hot(torch.full((env.num_envs,), task_index, device=env.device), num_classes=num_tasks).float()
    else:
        raise ValueError("The environment does not have task_index defined.")

def task_index(
    env: ManagerBasedRLEnv,
) -> torch.Tensor:
    """Get the task index for each environment."""
    if hasattr(env.cfg, "task_index") and env.cfg.task_index is not None:
        task_index = env.cfg.task_index
        return torch.full((env.num_envs, 1), task_index, device=env.device).float()
    else:
        raise ValueError("The environment does not have task_index defined.")

def eef_pose(
    env: ManagerBasedRLEnv,
    ee_record_link_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """The pose of the end-effector in the world frame."""
    ee_record_link: Articulation = env.scene[ee_record_link_cfg.name]
    ee_rotation = ee_record_link.data.body_quat_w[:, ee_record_link_cfg.body_ids].squeeze(1)
    ee_position = ee_record_link.data.body_pos_w[:, ee_record_link_cfg.body_ids, :3].squeeze(1) - env.scene.env_origins[:, :3]

    ee_rot_matrix_world = matrix_from_quat(ee_rotation)
    ee_pose_world = torch.eye(4, device=ee_rot_matrix_world.device).repeat(ee_rot_matrix_world.shape[0], 1, 1)
    ee_pose_world[:, :3, :3] = ee_rot_matrix_world
    ee_pose_world[:, :3, 3] = ee_position

    return ee_pose_world.view(ee_pose_world.shape[0], -1)  # (B, 16)

def ee_position(
    env: ManagerBasedRLEnv,
    ee_record_link_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """The position of the end-effector in the world frame."""
    ee_record_link: Articulation = env.scene[ee_record_link_cfg.name]
    ee_position = ee_record_link.data.body_pos_w[:, ee_record_link_cfg.body_ids, :3].squeeze(1) - env.scene.env_origins[:, :3]
    return ee_position  # (B, 3)

def ee_rotation(
    env: ManagerBasedRLEnv,
    ee_record_link_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """The rotation of the end-effector in the world frame."""
    ee_record_link: Articulation = env.scene[ee_record_link_cfg.name]
    ee_rotation = ee_record_link.data.body_quat_w[:, ee_record_link_cfg.body_ids].squeeze(1)
    return ee_rotation  # (B, 4)

def robotiq_eef_pose(
    env: ManagerBasedRLEnv,
) -> torch.Tensor:
    """The pose of the end-effector in the world frame."""
    ee_command_pose = env.scene.cfg.robot.ee_command_pose
    robot: Articulation = env.scene["robot"]
    body_index_list, _ = robot.find_bodies(ee_command_pose.body_name)
    body_idx = body_index_list[0]

    ee_rotation = robot.data.body_quat_w[:, body_idx]
    ee_position = robot.data.body_pos_w[:, body_idx]

    ee_to_tcp_pos = torch.tensor(ee_command_pose.offset.pos, device=env.device).repeat(env.num_envs, 1)
    ee_to_tcp_rot = torch.tensor(ee_command_pose.offset.rot, device=env.device).repeat(env.num_envs, 1)

    tcp_position, tcp_rotation = math_utils.combine_frame_transforms(
        t01=ee_position, q01=ee_rotation, t12=ee_to_tcp_pos, q12=ee_to_tcp_rot
    )

    ee_rot_matrix_world = matrix_from_quat(tcp_rotation)
    ee_pose_world = torch.eye(4, device=ee_rot_matrix_world.device).repeat(ee_rot_matrix_world.shape[0], 1, 1)
    ee_pose_world[:, :3, :3] = ee_rot_matrix_world
    ee_pose_world[:, :3, 3] = tcp_position - env.scene.env_origins[:, :3]

    return ee_pose_world.view(ee_pose_world.shape[0], -1)  # (B, 16)

def robotiq_ee_position(
    env: ManagerBasedRLEnv,
) -> torch.Tensor:
    """The position of the end-effector in the world frame."""
    ee_command_pose = env.scene.cfg.robot.ee_command_pose
    robot: Articulation = env.scene["robot"]
    body_index_list, _ = robot.find_bodies(ee_command_pose.body_name)
    body_idx = body_index_list[0]

    ee_rotation = robot.data.body_quat_w[:, body_idx]
    ee_position = robot.data.body_pos_w[:, body_idx]

    ee_to_tcp_pos = torch.tensor(ee_command_pose.offset.pos, device=env.device).repeat(env.num_envs, 1)
    ee_to_tcp_rot = torch.tensor(ee_command_pose.offset.rot, device=env.device).repeat(env.num_envs, 1)

    tcp_position, _ = math_utils.combine_frame_transforms(
        t01=ee_position, q01=ee_rotation, t12=ee_to_tcp_pos, q12=ee_to_tcp_rot
    )
    return tcp_position - env.scene.env_origins[:, :3]  # (B, 3)

def robotiq_ee_rotation(
    env: ManagerBasedRLEnv,
) -> torch.Tensor:
    """The rotation of the end-effector in the world frame."""
    ee_command_pose = env.scene.cfg.robot.ee_command_pose
    robot: Articulation = env.scene["robot"]
    body_index_list, _ = robot.find_bodies(ee_command_pose.body_name)
    body_idx = body_index_list[0]

    ee_rotation = robot.data.body_quat_w[:, body_idx]
    ee_position = robot.data.body_pos_w[:, body_idx] - env.scene.env_origins[:, :3]

    ee_to_tcp_pos = torch.tensor(ee_command_pose.offset.pos, device=env.device).repeat(env.num_envs, 1)
    ee_to_tcp_rot = torch.tensor(ee_command_pose.offset.rot, device=env.device).repeat(env.num_envs, 1)

    _, tcp_rotation = math_utils.combine_frame_transforms(
        t01=ee_position, q01=ee_rotation, t12=ee_to_tcp_pos, q12=ee_to_tcp_rot
    )

    return tcp_rotation  # (B, 4)

def gripper_width(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """The width of the gripper."""
    # robot: Articulation = env.scene[asset_cfg.name]
    # gripper_actuated_joint_names = env.scene.cfg.robot.gripper_actuated_joints

    # gripper_joint_idx, _ = robot.find_joints(gripper_actuated_joint_names)
    # gripper_joint_position = robot.data.joint_pos[:, gripper_joint_idx]
    # return (gripper_joint_position[:, [0]] - gripper_joint_position[:, [1]]) / 2.0  # (B,)

    gripper_action_term = env.action_manager.get_term("gripper_action")
    gripper_action = gripper_action_term.raw_actions[:, [-1]]

    return gripper_action

def gripper_force(
    env: ManagerBasedRLEnv,
) -> torch.Tensor:
    """The contact force on the gripper."""
    l_contact_forces = env.scene.sensors["contact_sensor_left"].data.force_matrix_w.squeeze(1).norm(dim=-1)
    r_contact_forces = env.scene.sensors["contact_sensor_right"].data.force_matrix_w.squeeze(1).norm(dim=-1)
    # shape (N, 1)
    gripper_force = torch.cat((l_contact_forces, r_contact_forces), dim=-1)
    return gripper_force  # (B, 2)

def image(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("tiled_camera"),
    data_type: str = "rgb",
    convert_perspective_to_orthogonal: bool = False,
    normalize: bool = True,
) -> torch.Tensor:
    """Images of a specific datatype from the camera sensor.

    If the flag :attr:`normalize` is True, post-processing of the images are performed based on their
    data-types:

    - "rgb": Scales the image to (0, 1) and subtracts with the mean of the current image batch.
    - "depth" or "distance_to_camera" or "distance_to_plane": Replaces infinity values with zero.

    Args:
        env: The environment the cameras are placed within.
        sensor_cfg: The desired sensor to read from. Defaults to SceneEntityCfg("tiled_camera").
        data_type: The data type to pull from the desired camera. Defaults to "rgb".
        convert_perspective_to_orthogonal: Whether to orthogonalize perspective depth images.
            This is used only when the data type is "distance_to_camera". Defaults to False.
        normalize: Whether to normalize the images. This depends on the selected data type.
            Defaults to True.

    Returns:
        The images produced at the last time-step
    """
    # extract the used quantities (to enable type-hinting)
    sensor: TiledCamera | Camera | RayCasterCamera = env.scene.sensors[sensor_cfg.name]

    # obtain the input image
    images = sensor.data.output[data_type]

    # depth image conversion
    if (data_type == "distance_to_image_plane") and convert_perspective_to_orthogonal:
        images = math_utils.orthogonalize_perspective_depth(images, sensor.data.intrinsic_matrices)

    # rgb/depth/normals image normalization
    if normalize:
        if data_type == "rgb":
            images = images.float() / 255.0
            mean_tensor = torch.mean(images, dim=(1, 2), keepdim=True)
            images -= mean_tensor
        elif "distance_to" in data_type or "depth" in data_type:
            images[images == float("inf")] = 0
        elif "normals" in data_type:
            images = (images + 1.0) * 0.5

    return images.clone()

def pointcloud(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("tiled_camera"),
    max_points: int = 4096,
    max_depth: float = 1.5,
) -> torch.Tensor:
    """Pointcloud from a depth camera sensor.

    Args:
        env: The environment the cameras are placed within.
        sensor_cfg: The desired sensor to read from. Defaults to SceneEntityCfg("tiled_camera").
        max_points: The maximum number of points to return. Defaults to 4096.

    Returns:
        The pointcloud produced at the last time-step
    """
    # extract the used quantities (to enable type-hinting)
    sensor: TiledCamera | Camera | RayCasterCamera = env.scene.sensors[sensor_cfg.name]

    # obtain the input image
    depth = sensor.data.output["distance_to_image_plane"]

    intrinsic_matrix = sensor.data.intrinsic_matrices
    cam_pos = sensor.data.pos_w
    cam_quat = sensor.data.quat_w_world

    depth_cloud = math_utils.unproject_depth(depth, intrinsic_matrix)
    depth_cloud = math_utils.transform_points(depth_cloud, cam_pos, cam_quat)

    # randomly sample points if there are too many
    if depth_cloud.shape[0] > max_points:
        sampled_indices = torch.randperm(depth_cloud.shape[0], device=depth_cloud.device)[:max_points]
        depth_cloud = depth_cloud[sampled_indices, ...]
    else:
        # pad with zeros if there are not enough points
        padding = torch.zeros((max_points - depth_cloud.shape[0], 3), device=depth_cloud.device)
        depth_cloud = torch.cat((depth_cloud, padding), dim=0)

        print(f"Warning: Padding point cloud for scene {env.scene}. Creating dummy points.")

    return depth_cloud

def pointcloud_flat(
    env: ManagerBasedEnv,
    camera_names: list[str],
    max_points: int = 4096,
    max_depth: float = 1.5,
    workspace_limits: list[list[float]] = [[0.15, -0.68, 0.004], [0.65, -0.20, 0.35]],
) -> torch.Tensor:
    """Pointcloud from depth cameras with vectorized fixed-size sampling.

    Args:
        env: The environment instance.
        camera_names: List of sensor names to read from.
        max_points: The fixed number of points to return per environment.
        max_depth: Depth threshold for valid points.

    Returns:
        torch.Tensor: Shape (num_envs, max_points, 3)
    """
    points_list = []
    depth_val_list = []

    # 1. Aggregate points from all cameras
    for camera_name in camera_names:
        sensor: TiledCamera | Camera | RayCasterCamera = env.scene.sensors[camera_name]

        # Raw depth: (Num_Envs, H, W) or (Num_Envs, H*W)
        depth = sensor.data.output["distance_to_image_plane"].clone()

        # Get geometry
        intrinsic_matrix = sensor.data.intrinsic_matrices
        cam_pos = sensor.data.pos_w - env.scene.env_origins
        cam_quat = sensor.data.quat_w_ros

        # Unproject to 3D: Result is (Num_Envs, N_pixels, 3)
        # Note: Ensure unproject_depth returns flattened pixels in dim 1
        points_3d = math_utils.unproject_depth(depth, intrinsic_matrix)
        points_3d = math_utils.transform_points(points_3d, cam_pos, cam_quat)

        # Flatten depth to match points structure (Num_Envs, N_pixels) for masking later
        if depth.dim() == 4:
            depth = depth.reshape(depth.shape[0], -1)

        points_list.append(points_3d)
        depth_val_list.append(depth)

    # Concatenate all cameras along the point dimension (dim=1)
    # Shape: (Num_Envs, Total_All_Cam_Pixels, 3)
    all_points = torch.cat(points_list, dim=1)
    # Shape: (Num_Envs, Total_All_Cam_Pixels)
    all_depths = torch.cat(depth_val_list, dim=1)

    # 2. Identify Valid Points
    # Create a boolean mask where depth is valid
    valid_mask = (all_depths > 0) & (all_depths <= max_depth) & \
                 ((~torch.isinf(all_points)).all(dim=-1)) & ((~torch.isnan(all_points)).all(dim=-1)) & \
                 (all_points[:, :, 0] >= workspace_limits[0][0]) & (all_points[:, :, 0] <= workspace_limits[1][0]) & \
                 (all_points[:, :, 1] >= workspace_limits[0][1]) & (all_points[:, :, 1] <= workspace_limits[1][1]) & \
                 (all_points[:, :, 2] >= workspace_limits[0][2]) & (all_points[:, :, 2] <= workspace_limits[1][2])

    # 3. Vectorized Sampling / Padding Strategy
    # We assign a random score to every point.
    # If a point is invalid, we set its score to -infinity.
    # Then we pick the top K scores.

    # Random scores [0, 1]
    scores = torch.rand_like(all_depths)

    # Push invalid points to the bottom of the sort list
    scores[~valid_mask] = -float('inf')
    scores = scores.reshape(env.num_envs, -1)  # (Num_Envs, Total_All_Cam_Pixels)

    # Select indices of the top 'max_points' scores
    # If we have enough valid points, this randomly samples them.
    # If we don't have enough, it picks the valid ones first, then fills the rest with invalid ones (padding).
    _, selected_indices = torch.topk(scores, k=max_points, dim=1)

    # Expand indices to gather the (x,y,z) coordinates
    # Shape becomes (Num_Envs, max_points, 3)
    indices_expanded = selected_indices.unsqueeze(-1).expand(-1, -1, 3)
    final_pc = torch.gather(all_points, 1, indices_expanded)

    # 4. Zero-out Padding
    # The 'padding' points are the ones that had -inf score.
    # We force them to 0.0 (or NaN depending on your preference)
    is_padding = torch.gather(scores, 1, selected_indices) == -float('inf')

    # Mask out the padding points (Set to 0,0,0)
    # You need to expand mask to (Num_Envs, max_points, 3)
    final_pc[is_padding] = 0.0

    # check for nan
    if torch.isnan(final_pc).any() or torch.isinf(final_pc).any():
        raise RuntimeError("Camera point cloud contains non-finite coordinates")

    return final_pc
