# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from expertgen.envs.anytask.utils import env_apis

from .utils import update_api_in_namespace

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def gen_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    # AnyTask generated sparse success reward
    if hasattr(env.cfg, "episode_cfg") and env.cfg.episode_cfg is not None:
        ns = {}
        update_api_in_namespace(env_apis, ns)
        globals().update(ns)
        try:
            exec(env.cfg.episode_cfg["reward_function"])
        except Exception as e:
            print(f"Syntax Error in generated code: reward_function, {e}")
            raise RuntimeError(f"Syntax Error in generated code: reward_function, {e}")
        try:
            rew = locals()["reward_function"](env)
        except Exception as e:
            print(f"Error in generated code: reward_function, {e}")
            raise RuntimeError(f"Error in generated code: reward_function, {e}")
        # print(f"gen_reward: {rew}")
        return rew.float()
    else:
        return torch.zeros(env.num_envs, device=env.device)

def gen_success_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    # AnyTask generated sparse success reward
    if hasattr(env.cfg, "episode_cfg") and env.cfg.episode_cfg is not None:
        ns = {}
        update_api_in_namespace(env_apis, ns)
        globals().update(ns)
        try:
            exec(env.cfg.episode_cfg["check_success"])
        except Exception as e:
            print(f"Syntax Error in generated code: check_success, {e}")
            raise RuntimeError(f"Syntax Error in generated code: check_success, {e}")
        try:
            success = locals()["check_success"](env)
        except Exception as e:
            print(f"Error in generated code: check_success, {e}")
            raise RuntimeError(f"Error in generated code: check_success, {e}")
        return success.float()
    else:
        return torch.zeros(env.num_envs, device=env.device)


# ------------------------- Push Pear Related Rewards ------------------------- #

def pear_position(env: ManagerBasedRLEnv, std: float = 0.1) -> torch.Tensor:
    """Encourage Pear to be close to the target position (0.4, -0.5)."""
    # extract the used quantities (to enable type-hinting)
    object: RigidObject = env.scene["object__pear"]
    # Target object position: (num_envs, 3)
    object_pos_w = object.data.root_pos_w - env.scene.env_origins[:, :3]
    target_pos = torch.tensor([0.4, -0.5, 0.0], device=object_pos_w.device).unsqueeze(0)
    distance = torch.norm(target_pos[:, :2] - object_pos_w[:, :2], dim=1)
    # return 1 / (1 + torch.exp(distance / std))
    # ee_tcp distance to pear
    ee_tcp_pos = env.scene["hand_frame"].data.target_pos_w[..., 0, :] - env.scene.env_origins[:, :3]
    ee_pear_distance = torch.norm(object_pos_w[:, :2] - ee_tcp_pos[:, :2], dim=1)
    rews = torch.exp(-distance / std) # * (ee_pear_distance < 0.1).float()
    # print(f"distance: {distance[0].item():.3f}, rews: {rews[0].item():.3f}")
    return rews

# ------------------------- Stack Banana Rewards ------------------------- #

def stack_banana_grasp(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward for stacking the bananas."""
    import torch
    if hasattr(env.cfg, "episode_cfg") and env.cfg.episode_cfg is not None:
        ns = {}
        update_api_in_namespace(env_apis, ns)
        globals().update(ns)

        banana_id = 2
        can_id = 1

        r = zero_rewards(env)

        # Read state
        grasped = is_grasping_object(env, banana_id, part_name='')
        banana_pos = get_object_position(env, banana_id)
        banana_init = get_object_initial_position(env, banana_id)
        can_pos = get_object_position(env, can_id)
        xy_dist = torch.linalg.norm(banana_pos[:, :2] - can_pos[:, :2], dim=-1)
        near_can_xy = xy_dist <= 0.05
        above_can = banana_pos[:, 2] > can_pos[:, 2]

        # Lifting shaping
        lift = torch.clamp(banana_pos[:, 2] - banana_init[:, 2], min=0.0, max=0.04)

        r[grasped] += 10.0 * lift[grasped]
        # r[grasped] += torch.exp(-10.0 * xy_dist[grasped])
        # r += torch.exp(-10.0 * xy_dist)

        # success = near_can_xy & above_can & (~grasped)
        # r[success] += 20.0

        return r.float()
    else:
        return torch.zeros(env.num_envs, device=env.device)

def stack_banana_approach(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward for stacking the bananas."""
    import torch
    if hasattr(env.cfg, "episode_cfg") and env.cfg.episode_cfg is not None:
        ns = {}
        update_api_in_namespace(env_apis, ns)
        globals().update(ns)

        banana_id = 2
        can_id = 1

        r = zero_rewards(env)

        # Read state
        grasped = is_grasping_object(env, banana_id, part_name='')
        banana_pos = get_object_position(env, banana_id)
        banana_init = get_object_initial_position(env, banana_id)
        can_pos = get_object_position(env, can_id)
        xy_dist = torch.linalg.norm(banana_pos[:, :2] - can_pos[:, :2], dim=-1)
        near_can_xy = xy_dist <= 0.05
        above_can = banana_pos[:, 2] > can_pos[:, 2]

        # Lifting shaping
        lift = torch.clamp(banana_pos[:, 2] - banana_init[:, 2], min=0.0)

        # r[grasped] += 10.0 * lift[grasped]
        r[grasped] += 2 * torch.exp(-10.0 * xy_dist[grasped])
        # r += torch.exp(-10.0 * xy_dist)

        # success = near_can_xy & above_can & (~grasped)
        # r[success] += 20.0

        return r.float()
    else:
        return torch.zeros(env.num_envs, device=env.device)

def stack_banana_success(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward for stacking the bananas."""
    import torch
    if hasattr(env.cfg, "episode_cfg") and env.cfg.episode_cfg is not None:
        ns = {}
        update_api_in_namespace(env_apis, ns)
        globals().update(ns)

        banana_id = 2
        can_id = 1

        r = zero_rewards(env)

        # Read state
        grasped = is_grasping_object(env, banana_id, part_name='')
        banana_pos = get_object_position(env, banana_id)
        banana_init = get_object_initial_position(env, banana_id)
        can_pos = get_object_position(env, can_id)
        xy_dist = torch.linalg.norm(banana_pos[:, :2] - can_pos[:, :2], dim=-1)
        near_can_xy = xy_dist <= 0.05
        above_can = banana_pos[:, 2] > can_pos[:, 2]

        # Lifting shaping
        # lift = torch.clamp(banana_pos[:, 2] - banana_init[:, 2], min=0.0)

        # r[grasped] += 10.0 * lift[grasped]
        # r[grasped] += torch.exp(-10.0 * xy_dist[grasped])
        # r += torch.exp(-10.0 * xy_dist)

        success = near_can_xy & above_can & (~grasped)
        r[success] += 20.0

        return r.float()
    else:
        return torch.zeros(env.num_envs, device=env.device)

def drawer_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward for opening the drawer."""
    import torch
    if hasattr(env.cfg, "episode_cfg") and env.cfg.episode_cfg is not None:
        ns = {}
        update_api_in_namespace(env_apis, ns)
        globals().update(ns)

        # Initialize zero rewards for each batched environment.
        reward = zero_rewards(env)

        # Object id for the two-layer drawer iPhone with link is 1.
        object_id = 1

        # Check if the robot is successfully grasping the handle.
        grasp_success = success_grasp(env, object_id, "upper_drawer_handle")

        # Get current joint displacement for the upper_drawer_joint.
        joint_disp = get_articulated_obj_joint_state(env, object_id, "upper_drawer_joint")

        # Reward for grasping the handle
        reward = reward + 100.0 * grasp_success.float()

        # Shaping reward for pulling the drawer open when the handle is grasped:
        # Provide a continuous reward that scales with the joint displacement,
        # normalized by the target of 0.14 m (clamped between 0 and 1).
        progress = torch.clamp(joint_disp / 0.14, min=0.0, max=1.0)
        reward = reward + 1000.0 * progress * grasp_success.float()

        # Add a significant bonus when the drawer is pulled open by at least 0.14 m and the handle is grasped.
        final_bonus = 10000.0 * ((joint_disp >= 0.14) & grasp_success).float()
        reward = reward + final_bonus

        # If the robot is not yet grasping the handle, reward approach behavior.
        # Obtain the robot's end effector position.
        eef_pos = get_robot_eef_position(env)
        # Obtain the position of the upper_drawer_handle.
        handle_pos = get_articulated_obj_part_pos(env, object_id, "upper_drawer_handle")
        # Compute Euclidean distance between robot end effector and the handle.
        # Assuming the batched dimension is the first one.
        dist = torch.norm(eef_pos - handle_pos, dim=1)
        # If the distance is greater than a threshold (say 0.1m), no extra reward; otherwise a proportional bonus.
        approach_bonus = 50.0 * torch.clamp(0.1 - dist, min=0.0)
        # Only add approach bonus when not yet grasping.
        reward = reward + approach_bonus * (~grasp_success).float()

        return reward
    else:
        return torch.zeros(env.num_envs, device=env.device)
