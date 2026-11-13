import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from expertgen.envs.anytask.utils import env_apis
from expertgen.envs.anytask.envs.manager_based import FrankaGenMPEnv
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction

from .utils import update_api_in_namespace

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

DOMAIN_RANDOMIZE_RETRY = 1000

def gen_success_termination(env: FrankaGenMPEnv, n_success_steps: int = 16):
    # ns = {}
    # update_api_in_namespace(env_apis, ns, in_reset=False)
    # globals().update(ns)

    # try:
    #     exec(env.cfg.episode_cfg["check_success"])
    # except Exception as e:
    #     print(f"Syntax Error in generated code: check_success, {e}")
    #     raise RuntimeError(f"Syntax Error in generated code: check_success, {e}")
    # try:
    #     success = locals()["check_success"](env)
    # except Exception as e:
    #     print(f"Error in generated code: check_success, {e}")
    #     raise RuntimeError(f"Error in generated code: check_success, {e}")
    success = env.command_manager.get_term("gen_success").metrics["last_successes"][:, -n_success_steps:].all(dim=1)

    return success

def gen_init_randomization(
    env: FrankaGenMPEnv,
    env_ids: torch.Tensor,
):
    assert env_ids is None or len(env_ids) == env.num_envs, \
        "gen_init_randomization should be used in startup mode to randomize all envs"
    ns = {}
    update_api_in_namespace(env_apis, ns, in_reset=True)
    globals().update(ns)
    if "randomization" in env.cfg.episode_cfg:
        try:
            exec(env.cfg.episode_cfg["randomization"])
        except Exception as e:
            print(f"Syntax Error in generated code: randomization, {e}")
            raise RuntimeError(f"Syntax Error in generated code: randomization, {e}")
        try:
            locals()["randomization"](env)
        except Exception as e:
            print(f"Error in generated code: randomization, {e}")
            raise RuntimeError(f"Error in generated code: randomization, {e}")

def gen_domain_randomization(
    env: FrankaGenMPEnv,
    env_ids: torch.Tensor,
):
    ns = {}
    update_api_in_namespace(env_apis, ns, in_reset=True)
    globals().update(ns)

    try:
        exec(env.cfg.domain_rand)
    except Exception as e:
        print(f"Syntax Error in generated code: domain_randomize, {e}")
        raise RuntimeError(f"Syntax Error in generated code: domain_randomize, {e}")

    env_ids_to_reset = env_ids.clone()
    retry = DOMAIN_RANDOMIZE_RETRY
    dr_success, task_success, no_collision = None, None, None

    while len(env_ids_to_reset) > 0 and retry:
        # "remove" objects from the current workspace by assigning them init pose
        env._safe_init_obj_pose(env_ids_to_reset)
        ns = {}
        update_api_in_namespace(env_apis, ns, in_reset=True)
        globals().update(ns)
        try:
            dr_success = locals()["domain_randomize"](env, env_ids_to_reset)
        except Exception as e:
            print("Generated domain randomize:\n", env.cfg.domain_rand)
            raise RuntimeError(f"Error in generated code: domain_randomize, {e}")

        # get success
        try:
            exec(env.cfg.episode_cfg["check_success"])
        except Exception as e:
            print(f"Syntax Error in generated code: check_success, {e}")
            raise RuntimeError(f"Syntax Error in generated code: check_success, {e}")
        try:
            task_success = locals()["check_success"](env)
        except Exception as e:
            print(f"Error in generated code: check_success, {e}")
            raise RuntimeError(f"Error in generated code: check_success, {e}")
        task_success = task_success[env_ids_to_reset]

        # get collision
        no_collision = env._check_all_collision(env_ids_to_reset, _in_reset=True)

        # reset is only success when domain randomize success, not in success state, and no collision
        success = dr_success & (~task_success) & no_collision
        env_ids_to_reset = env_ids_to_reset[~success]
        retry -= 1

    if retry == 0 and len(env_ids_to_reset) > 0:
        print("Generated domain randomize:\n", env.cfg.domain_rand)
        print(
            f"Error caused by generated code: {len(env_ids_to_reset)} envs failed to initialize within"
            f" {DOMAIN_RANDOMIZE_RETRY} retries"
        )
        if (~dr_success).any():
            print(f"Detected envs domain_randomize() failure, {env_ids_to_reset[~dr_success]}")
        if (task_success).any():
            print(f"Detected envs failed to avoid success state, {env_ids_to_reset[task_success]}")
        if (~no_collision).any():
            print(f"Detected envs failed to avoid collision, {env_ids_to_reset[~no_collision]}")

        raise RuntimeError(
            f"{len(env_ids_to_reset)} envs failed to initialize within {DOMAIN_RANDOMIZE_RETRY} retries"
        )
    else:
        if env.cfg.debug:
            print(f"Reset env {env_ids} after {DOMAIN_RANDOMIZE_RETRY-retry} tries")


def open_gripper_perturbation(
    env: FrankaGenMPEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    open_position: float = 0.0,
):
    """Event to open the gripper as a perturbation.

    This event opens the gripper to the specified open position. It can be used
    with interval mode to apply random perturbations by opening the gripper at
    random time intervals.

    Args:
        env: The environment instance.
        env_ids: The indices of the environments to apply the event to.
            If None, applies to all environments.
        asset_cfg: The configuration for the robot asset. Defaults to "robot".
        open_position: The position for opening the gripper joints.
            Defaults to 0.0 (fully open for Franka Panda gripper).
    """
    # Resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    else:
        env_ids = env_ids.to(env.device)

    # Get the robot articulation
    robot: Articulation = env.scene[asset_cfg.name]

    # Get gripper joint names from scene config
    gripper_actuated_joint_names = env.scene.cfg.robot.gripper_actuated_joints

    # Find gripper joint IDs
    gripper_joint_ids, _ = robot.find_joints(gripper_actuated_joint_names)

    # Get current joint positions and velocities
    joint_pos = robot.data.joint_pos[env_ids].clone()
    joint_vel = robot.data.joint_vel[env_ids].clone()

    # Set gripper joints to open position
    joint_pos[:, gripper_joint_ids] = open_position
    # Set gripper joint velocities to zero for immediate effect
    joint_vel[:, gripper_joint_ids] = 0.0

    # Directly write joint positions and velocities to simulation
    robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)


def perturb_eef_xyz_action(
    env: FrankaGenMPEnv,
    env_ids: torch.Tensor | None,
    offset_range: tuple[float, float] = (-0.05, 0.05),
    action_term_name: str = "arm_action",
):
    """Event to add random offset to end-effector xyz action target.

    This event perturbs the xyz position target of the end-effector action by adding
    a random offset. It only works when the action type is end-effector pose
    (e.g., eef_pose_7d or eef_pose_9d). The xyz coordinates are at indices [:, 0:3]
    of the processed actions.

    Args:
        env: The environment instance.
        env_ids: The indices of the environments to apply the event to.
            If None, applies to all environments.
        offset_range: The range (min, max) for the random offset in meters.
            Defaults to (-0.05, 0.05).
        action_term_name: The name of the arm action term. Defaults to "arm_action".
    """
    # Resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    else:
        env_ids = env_ids.to(env.device)

    # Check if action manager exists
    if not hasattr(env, "action_manager"):
        return

    # Get the arm action term
    try:
        arm_action_term = env.action_manager.get_term(action_term_name)
    except KeyError:
        # Action term doesn't exist, skip
        return

    # Check if it's an end-effector action type
    if not isinstance(arm_action_term, DifferentialInverseKinematicsAction):
        # Not an end-effector action, skip
        return

    # Get processed actions (contains [x, y, z, ...] for end-effector actions)
    # Access the internal _processed_actions to modify directly
    processed_actions = arm_action_term._processed_actions

    # Sample random offsets for xyz
    offset_min, offset_max = offset_range
    random_offsets = torch.rand(
        (len(env_ids), 3),
        device=env.device,
        dtype=processed_actions.dtype
    ) * (offset_max - offset_min) + offset_min

    # Add offset to xyz coordinates (indices [:, 0:3])
    processed_actions[env_ids, 0:3] += random_offsets

    # Update the controller command with the perturbed actions
    # Get current end-effector pose
    ee_pos_curr, ee_quat_curr = arm_action_term._compute_frame_pose()

    # Update the controller command with the modified processed actions
    arm_action_term._ik_controller.set_command(
        processed_actions, ee_pos_curr, ee_quat_curr
    )

def reset_joints_by_per_joint_offset(
    env: FrankaGenMPEnv,
    env_ids: torch.Tensor,
    position_range: list[tuple[float, float]],
    velocity_range: list[tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Reset the robot joints with offsets around the default position and velocity by the given ranges.

    This function samples random values from the given ranges and biases the default joint positions and velocities
    by these values. The biased values are then set into the physics simulation.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]

    # cast env_ids to allow broadcasting
    if asset_cfg.joint_ids != slice(None):
        iter_env_ids = env_ids[:, None]
    else:
        iter_env_ids = env_ids

    # get default joint state
    joint_pos = asset.data.default_joint_pos[iter_env_ids, asset_cfg.joint_ids].clone()
    joint_vel = asset.data.default_joint_vel[iter_env_ids, asset_cfg.joint_ids].clone()

    # get joint ids
    joint_ids = asset_cfg.joint_ids

    # determine the number of joints to modify
    if joint_ids == slice(None):
        num_joints_to_modify = asset.num_joints
    else:
        num_joints_to_modify = len(joint_ids)

    # generate random offsets for the target joints only
    offset_shape = (len(env_ids), num_joints_to_modify)

    # Process ranges into tensors
    pos_ranges = torch.tensor(position_range, device=joint_pos.device, dtype=torch.float32)
    vel_ranges = torch.tensor(velocity_range, device=joint_vel.device, dtype=torch.float32)

    # Check that ranges match number of joints
    if len(pos_ranges) != num_joints_to_modify:
        # if only one range is provided, duplicate it for all joints
        if len(pos_ranges) == 1:
            pos_ranges = pos_ranges.repeat(num_joints_to_modify, 1)
        else:
            raise ValueError(f"Position ranges length {len(pos_ranges)} does not match number of joints {num_joints_to_modify}")
    if len(vel_ranges) != num_joints_to_modify:
        # if only one range is provided, duplicate it for all joints
        if len(vel_ranges) == 1:
            vel_ranges = vel_ranges.repeat(num_joints_to_modify, 1)
        else:
            raise ValueError(f"Velocity ranges length {len(vel_ranges)} does not match number of joints {num_joints_to_modify}")

    # Sample uniformly for each joint
    pos_offset = math_utils.sample_uniform(pos_ranges[:, 0], pos_ranges[:, 1], offset_shape, device=joint_pos.device)
    vel_offset = math_utils.sample_uniform(vel_ranges[:, 0], vel_ranges[:, 1], offset_shape, device=joint_vel.device)

    # apply the offsets to the specified joints
    joint_pos += pos_offset
    joint_vel += vel_offset

    # clamp joint pos to limit
    if asset_cfg.joint_ids == slice(None):
        joint_pos_limits = asset.data.soft_joint_pos_limits[env_ids]
    else:
        joint_pos_limits = asset.data.soft_joint_pos_limits[iter_env_ids, asset_cfg.joint_ids]
    joint_pos = joint_pos.clamp_(joint_pos_limits[..., 0], joint_pos_limits[..., 1])

    # clamp joint vel to limits
    if asset_cfg.joint_ids == slice(None):
         joint_vel_limits = asset.data.soft_joint_vel_limits[env_ids]
    else:
         joint_vel_limits = asset.data.soft_joint_vel_limits[iter_env_ids, asset_cfg.joint_ids]
    joint_vel = joint_vel.clamp_(-joint_vel_limits, joint_vel_limits)

    # set into the physics simulation
    asset.write_joint_state_to_sim(joint_pos, joint_vel, joint_ids=asset_cfg.joint_ids, env_ids=env_ids)


def set_articulated_joint_friction(
    env: FrankaGenMPEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("PLACEHOLDER_ARTICULATED_OBJECT"),
    static_friction: list[float] = [0.0, 0.0],
    dynamic_friction: list[float] | None = None,
    viscous_friction: list[float] | None = None,
):
    """Set joint friction coefficients on an articulated scene object.

    Uses :meth:`Articulation.write_joint_friction_coefficient_to_sim`. Replace
    ``PLACEHOLDER_ARTICULATED_OBJECT`` in ``asset_cfg`` with your scene entity name.

    Args:
        env: Environment instance.
        env_ids: Env indices to update, or None for all envs.
        asset_cfg: Scene entity (articulation). Use ``joint_names`` or resolved ``joint_ids`` to
            restrict which DOFs are updated.
        static_friction: Static (Coulomb) friction coefficient :math:`\\mu_s`.
        dynamic_friction: Dynamic friction; Isaac Sim 5.0+ only. If None, not updated.
        viscous_friction: Viscous coefficient; Isaac Sim 5.0+ only. If None, not updated.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    else:
        env_ids = env_ids.to(env.device)

    asset: Articulation = env.scene[asset_cfg.name]
    # sample from the ranges for static, dynamic, and viscous friction
    static_friction = math_utils.sample_uniform(static_friction[0], static_friction[1], (len(env_ids),), device=env.device)
    if dynamic_friction is not None:
        dynamic_friction = math_utils.sample_uniform(dynamic_friction[0], dynamic_friction[1], (len(env_ids),), device=env.device)
    if viscous_friction is not None:
        viscous_friction = math_utils.sample_uniform(viscous_friction[0], viscous_friction[1], (len(env_ids),), device=env.device)
    asset.write_joint_friction_coefficient_to_sim(
        joint_friction_coeff=static_friction.unsqueeze(1),
        joint_dynamic_friction_coeff=dynamic_friction.unsqueeze(1),
        joint_viscous_friction_coeff=viscous_friction.unsqueeze(1),
        joint_ids=asset_cfg.joint_ids,
        env_ids=env_ids,
    )
