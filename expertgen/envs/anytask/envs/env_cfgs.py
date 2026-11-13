from dataclasses import MISSING
from isaaclab.envs import ManagerBasedRLEnvCfg

class FrankaGenMPEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for FrankaGen multi-part object manipulation environment."""

    terminate_at_success: bool = False  # whether to terminate the episode when success is achieved
    sparse_reward: bool = False  # whether to use sparse reward
    episode_length_s: float = 20.0  # length of the episode in seconds

    # -------- Action configs -------- #
    # Action type for the environment
    # "joint_pos" for joint position PD control (7-dim)
    # "eef_pose_7d" for end-effector pose x, y, z, quat (7-dim)
    # "eef_pose_9d" for end-effector pose x, y, z, rot_6d (9-dim)
    action_type: str = "joint_pos"
    grasp_force_thresh: float = 0.5  # threshold for contact force to consider an object is grasped
    flip_actions: bool = False  # whether to flip the meaning of open/close actions

    # ------- Curriculum configs -------- #
    dense_annealing_start = 1000  # steps to start annealing dense reward
    dense_annealing_end = 6000  # steps to end annealing dense reward

    # ------- Camera configs -------- #
    add_camera_sensors: bool = False  # whether to add camera sensors
    image_height: int = 240  # height of the camera images
    image_width: int = 320  # width of the camera images
    add_rgb_vpl: bool = False  # whether to add RGB visual proprioception to VPL group
    add_depth_vpl: bool = False  # whether to add depth visual proprioception to VPL group
    add_pointcloud_vpl: bool = False  # whether to add point cloud visual proprioception to VPL group
