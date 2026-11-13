from __future__ import annotations

import torch
from typing import TYPE_CHECKING
from inspect import getmembers, isfunction
from functools import partial
from collections.abc import Sequence

from isaaclab.managers import CommandTerm
import isaaclab.utils.math as math_utils
from expertgen.envs.anytask.utils import env_apis

from .utils import FUNC_VARIANT_RESET

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from .command_cfgs import GenSuccessCommandCfg, UniformLinkPoseCommandCfg, LinkPoseCommandCfg

class GenSuccessCommand(CommandTerm):
    """ A fake command term for logging the generated success checker.
    """

    cfg: GenSuccessCommandCfg
    """Configuration for the command generator."""
    def __init__(self, cfg: GenSuccessCommandCfg, env: ManagerBasedEnv):
        """Initialize the command generator class.

        Args:
            cfg: The configuration parameters for the command generator.
            env: The environment object.
        """
        # initialize the base class
        super().__init__(cfg, env)

        self.metrics["success"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["ever_success"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["last_successes"] = torch.zeros(self.num_envs, 16, device=self.device)

    def __str__(self) -> str:
        msg = "GenSuccessCommand:\n"
        return msg

    def update_api_in_namespace(self, apis, namespace={}, in_reset: bool = False):
        for func_name, func in getmembers(apis, isfunction):
            if func_name.startswith("__") or func_name in apis.API_NOT_EXPOSED_TO_LLM:
                continue
            if func_name in FUNC_VARIANT_RESET:
                namespace[func_name] = partial(func, _in_reset=in_reset)
            else:
                namespace[func_name] = func

    def evaluate_success(self):
        """Evaluate the current state, including immediately before an auto reset."""
        if hasattr(self._env.cfg, "episode_cfg") and self._env.cfg.episode_cfg is not None:
            ns = {}
            self.update_api_in_namespace(env_apis, ns)
            globals().update(ns)
            try:
                exec(self._env.cfg.episode_cfg["check_success"])
            except Exception as e:
                print(f"Syntax Error in generated code: check_success, {e}")
                raise RuntimeError(f"Syntax Error in generated code: check_success, {e}")
            try:
                success = locals()["check_success"](self._env)
            except Exception as e:
                print(f"Error in generated code: check_success, {e}")
                raise RuntimeError(f"Error in generated code: check_success, {e}")
        else:
            success = torch.zeros(self.num_envs, device=self.device)
        return success

    def _update_metrics(self):
        success = self.evaluate_success()
        self.metrics["success"][:] = success.float()
        self.metrics["ever_success"][:] = torch.max(self.metrics["ever_success"], self.metrics["success"])
        self.metrics["last_successes"][:, :-1] = self.metrics["last_successes"][:, 1:].clone()
        self.metrics["last_successes"][:, -1] = self.metrics["success"].clone()

    def _resample_command(self, env_ids):
        pass

    def _update_command(self):
        pass

    def command(self) -> torch.Tensor:
        """ This is a dummy command, just return zeros.
        """
        return torch.zeros(self.num_envs, 1, device=self.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        extras = super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self.metrics["ever_success"][env_ids] = 0
        self.metrics["success"][env_ids] = 0
        self.metrics["last_successes"][env_ids] = 0
        return extras

class LinkPoseCommand(CommandTerm):
    cfg: LinkPoseCommandCfg
    """ Base class for Configuration for the end-effector (Link) command generator"""

    def __init__(self, cfg: LinkPoseCommandCfg, env: ManagerBasedEnv):
        """
        Initialize the BaseInputEECommand with configuration and environment.

        Args:
            cfg (LinkPoseCommandCfg): The configuration of the command generator.
            env (ManagerBasedEnv): The environment to use.
        """
        super().__init__(cfg, env)
        self.asset: Articulation = env.scene[cfg.asset.name]
        if cfg.body_name is None:
            raise ValueError(f"The body_name variable must be defined. Available links are {self.asset.body_names}")
        self._link_id = self._get_link_id(cfg.body_name)

        self._link_offset_quat_l = torch.tensor(self.cfg.offset.rot, device=self.device).repeat(self.num_envs, 1)
        self._link_offset_pos_l = torch.tensor(self.cfg.offset.pos, device=self.device).repeat(self.num_envs, 1)

        # Create buffers to store the command
        self.command_pos_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.command_orient_RPY_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.command_orient_quat_b = torch.zeros(self.num_envs, 4, device=self.device)
        self.command_orient_quat_b[:, 0] = 1.0

        self._frame = cfg.frame
        self.terrain: TerrainImporter = env.scene["terrain"]

        self._env_origin_pos = env.scene.env_origins
        self._ray_directions_w = torch.zeros_like(self._env_origin_pos)
        self._ray_directions_w[:, 2] = -1.0
        self._floor_height_at_command_w = torch.zeros_like(self._env_origin_pos[:, 2])
        if self._frame == self.cfg.CommandFrame.INITIAL_BASE:
            self._initial_root_pos_w = self.asset.data.root_pos_w.clone()
            self._initial_root_quat_w = self.asset.data.root_quat_w.clone()
        if self._frame in [self.cfg.CommandFrame.ENV_ORIGIN, self.cfg.CommandFrame.INITIAL_BASE]:
            # When sampling with ENV_ORIGIN or INITIAL_BASE frame
            # We should sample the command from this frame, then it should stay fixed in world frame (not keep moving with the robot)
            # Thus, we need to store the command in world frame, then continuously update its command in base frame as the base moves
            # In the BASE frame case, we keep the command fixed in the base frame, so it moves around in world frame
            # Thus, we don't need to store the command in world frame, but rather only in base frame
            self._command_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
            self._command_orient_RPY_w = torch.zeros(self.num_envs, 3, device=self.device)
            self._command_orient_quat_w = torch.zeros(self.num_envs, 4, device=self.device)
            self._command_orient_quat_w[:, 0] = 1.0

        self._command_pos_limits_b = torch.tensor(
            [
                self.cfg.ranges.pos_x,
                self.cfg.ranges.pos_y,
                self.cfg.ranges.pos_z,
            ],
            device=self.device,
        )
        self._command_orient_RPY_limits_b = torch.tensor(
            [
                self.cfg.ranges.roll,
                self.cfg.ranges.pitch,
                self.cfg.ranges.yaw,
            ],
            device=self.device,
        )

    @property
    def command(self) -> torch.Tensor:
        """
        Get the concatenated command tensor including position and orientation in the robot base frame.

        Returns:
            torch.Tensor: The concatenated command tensor.
        """
        return torch.cat((self.command_pos_b, self.command_orient_quat_b), dim=-1)

    @property
    def get_command_w(self) -> torch.Tensor:
        """
        Get the concatenated command tensor including position and orientation in the world frame.
        The orientation is represented as a unit quaternion, ordered as W, X, Y, Z.

        Returns:
            torch.Tensor: The concatenated command tensor.
        """
        return torch.cat((self._get_command_pos_w(), self._get_command_quat_w()), dim=-1)

    @property
    def get_link_id(self) -> int:
        return self._link_id

    @property
    def is_standing_env(self) -> torch.Tensor:
        return (
            torch.norm(self._get_command_pos_w()[:, 0:2] - self.asset.data.root_pos_w[:, 0:2], dim=-1)
            < self.cfg.stand_still_threshold
        )

    def _get_link_id(self, body_name: str) -> int:
        """
        Retrieve the index of a link name within the asset's body names.

        Args:
            body_name (str): The name of the link to retrieve the index for.

        Returns:
            int: The index of the link name.

        Raises:
            ValueError: If the link name is not found in the asset's body names.
        """
        try:
            return self.asset.body_names.index(body_name)
        except ValueError:
            err_msg = f"Body name: '{body_name}' is not a valid body of asset type: '{self.asset}'"
            carb.log_error(err_msg)
            raise ValueError(err_msg)

    def _update_metrics(self):
        """Placeholder for updating metrics."""
        pass

    def _resample_command(self, env_ids: Sequence[int]):
        """Updating the root pose information of the robot for the scenarios where the command needs to be generated with respect to the initial robot pose"""
        if self._frame == self.cfg.CommandFrame.INITIAL_BASE:
            self._initial_root_pos_w[env_ids, :] = self.asset.data.root_pos_w[env_ids, :]
            self._initial_root_quat_w[env_ids, :] = self.asset.data.root_quat_w[env_ids, :]

    def _update_command(self):
        """
        Post-processes the pose command.
        """
        pass

    def _set_debug_vis_impl(self, debug_vis: bool):
        """
        Set visibility of debug visual markers.

        Args:
            debug_vis (bool): Whether to enable or disable debug visualization.
        """
        if debug_vis:
            # Create markers if necessary for the first time
            if not hasattr(self, "link_goal_visualizer"):
                marker_cfg = GREEN_ARROW_X_MARKER_CFG.copy()
                marker_cfg.prim_path = "/Visuals/Command/link_goal"
                marker_cfg.markers["arrow"].scale = (0.05, 0.1, 0.1)
                self.link_goal_visualizer = VisualizationMarkers(marker_cfg)

            if not hasattr(self, "link_current_visualizer"):
                marker_cfg = BLUE_ARROW_X_MARKER_CFG.copy()
                marker_cfg.prim_path = "/Visuals/Command/link_current"
                marker_cfg.markers["arrow"].scale = (0.05, 0.1, 0.1)
                self.link_current_visualizer = VisualizationMarkers(marker_cfg)

            # Set visibility to true
            self.link_goal_visualizer.set_visibility(True)
            self.link_current_visualizer.set_visibility(True)
        else:
            # Set visibility to false
            if hasattr(self, "link_goal_visualizer"):
                self.link_goal_visualizer.set_visibility(False)
            if hasattr(self, "link_current_visualizer"):
                self.link_current_visualizer.set_visibility(False)

    def _get_offset_link_quat_w(self) -> torch.Tensor:
        """
        Calculate the orientation of a link with an offset applied.

        Returns:
            torch.Tensor: The orientation quaternion of the link with offset applied.
        """
        return math_utils.quat_mul(self.asset.data.body_quat_w[:, self._link_id, :], self._link_offset_quat_l)

    def _get_offset_link_pos_w(self) -> torch.Tensor:
        """
        Calculate the position of a link with an offset applied.

        Returns:
            torch.Tensor: The position of the link with offset applied.
        """
        return math_utils.transform_points(
            points=self._link_offset_pos_l.reshape(self.num_envs, 1, -1),
            pos=self.asset.data.body_pos_w[:, self._link_id, :],
            quat=self.asset.data.body_quat_w[:, self._link_id, :],
        ).squeeze(1)

    def _get_command_pos_w(self) -> torch.Tensor:
        """
        Get the command position in the world frame.

        Returns:
            torch.Tensor: The command position in the world frame.
        """
        if self._frame in [self.cfg.CommandFrame.ENV_ORIGIN, self.cfg.CommandFrame.INITIAL_BASE]:
            # In these cases, the command position in world frame is fixed and stored
            # TODO: Figure out the following: the other code path SHOULD give us the same value as this
            #       But it seems to not be exactly the same and results in shaky command visualization
            return self._command_pos_w

        return math_utils.transform_points(
            points=self.command_pos_b.reshape(self.num_envs, 1, -1),
            pos=self.asset.data.root_pos_w,
            quat=self.asset.data.root_quat_w,
        ).squeeze(1)

    def _get_command_quat_w(self) -> torch.Tensor:
        """
        Get the command orientation in the world frame.

        Returns:
            torch.Tensor: The command orientation quaternion in the world frame.
        """
        if self._frame in [self.cfg.CommandFrame.ENV_ORIGIN, self.cfg.CommandFrame.INITIAL_BASE]:
            # In these cases, the command position in world frame is fixed and stored
            # TODO: Figure out the following: the other code path SHOULD give us the same value as this
            #       But it seems to not be exactly the same and results in shaky command visualization
            return self._command_orient_quat_w

        return math_utils.quat_mul(self.asset.data.root_quat_w, self.command_orient_quat_b)

    def _get_command_RPY_w(self) -> torch.Tensor:
        """
        Get the command orientation in the world frame in Roll Pitch Yaw.
        The euler angles are assumed in XYZ convention.
        Returns:
            torch.Tensor: The command orientation euler in the world frame.
        """
        command_quat_w = self._get_command_quat_w()
        return torch.stack(math_utils.euler_xyz_from_quat(command_quat_w), dim=-1)

    def _get_command_quat_b(self, env_ids: Sequence[int] | slice = slice(None)) -> torch.Tensor:
        """
        Get the commanded orientation w.r.t. the base frame.

        Returns:
            torch.Tensor: The commanded orientation quaternion w.r.t. the base frame.
        """
        return math_utils.quat_from_euler_xyz(
            roll=self.command_orient_RPY_b[env_ids, 0],
            pitch=self.command_orient_RPY_b[env_ids, 1],
            yaw=self.command_orient_RPY_b[env_ids, 2],
        )

    def _get_terrain_warp_mesh(self) -> warp.array:
        """Access the terrain usd and extract the collider mesh and store as a warp mesh."""

        # traverse the prim and get the collision mesh
        # THINK: Should the user specify the collision mesh?
        if self.terrain is not None:
            mesh_prim = sim_utils.get_first_matching_child_prim(
                self.terrain.cfg.prim_path + "/terrain", lambda prim: prim.GetTypeName() == "Mesh"
            )
            # check if the mesh is valid
            if mesh_prim is None:
                raise ValueError("Could not find any collision mesh in terrain. Please check asset.")
            # cast into UsdGeomMesh
            mesh_prim = UsdGeom.Mesh(mesh_prim)
            # store the mesh
            vertices = np.asarray(mesh_prim.GetPointsAttr().Get())
            faces = np.asarray(mesh_prim.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            # create a warp mesh
            device = "cuda" if "cuda" in self.device else "cpu"
            return convert_to_warp_mesh(vertices, faces, device=device)
        else:
            return None

    def _debug_vis_callback(self, event):
        """
        Callback for handling debug visualization events.

        Args:
            event: The event data associated with the callback.
        """
        # Get marker locations
        offset_link_quat_w = self._get_offset_link_quat_w()
        offset_link_pos_w = self._get_offset_link_pos_w()

        command_quat_w = self._get_command_quat_w()
        command_pos_w = self._get_command_pos_w()

        # Display markers
        self.link_goal_visualizer.visualize(command_pos_w, command_quat_w)
        self.link_current_visualizer.visualize(offset_link_pos_w, offset_link_quat_w)

    def _shift_due_to_terrain(self, env_ids: Sequence[int]):
        """
        Computes the vertical shift required to align command positions with the terrain surface.

        This function updates command positions in the world frame wrt to the terrain pose height.
        So that the commands will not ended up underground or super high.
        """

        self._temp_command_pos_w = self._get_command_pos_w()
        self._temp_command_pos_w[env_ids, 2] = self.cfg.max_terrain_height

        self._floor_height_at_command_w[env_ids] = raycast_mesh(
            self._temp_command_pos_w[env_ids, :],
            self._ray_directions_w[env_ids, :],
            self.terrain_warp_mesh,
        )[0][:, 2]
        self._floor_height_at_command_w[torch.isinf(self._floor_height_at_command_w)] = 0.0

        if self._frame == self.cfg.CommandFrame.ENV_ORIGIN:
            return -self._env_origin_pos[env_ids, 2] + self._floor_height_at_command_w[env_ids]
        elif self._frame == self.cfg.CommandFrame.INITIAL_BASE:
            return -self._initial_root_pos_w[env_ids, 2] + self._floor_height_at_command_w[env_ids]
        return torch.zeros_like(self._env_origin_pos[env_ids, 2])

class UniformLinkPoseCommand(LinkPoseCommand):
    """
    A command generator for uniform sampling of end-effector poses in the base frame.

    This class generates commands for position and orientation of the end-effector (Link) in a uniform manner.
    The commands are assumed to be in the base frame.
    """

    cfg: UniformLinkPoseCommandCfg
    """Configuration for the command generator."""

    def __init__(self, cfg: UniformLinkPoseCommandCfg, env: ManagerBasedEnv):
        """
        Initialize the command generator with the provided configuration and environment.

        Args:
            cfg (UniformLinkPoseCommandCfg): The configuration of the command generator.
            env (ManagerBasedEnv): The environment to use.
        """
        super().__init__(cfg, env)

        # Initialize metrics
        self.metrics: dict[str, torch.Tensor] = {
            f"{name}_error": torch.zeros(self.num_envs, device=self.device) for name in ["position", "orientation"]
        }

    def _str_pos(self) -> str:
        """
        Return a string representation of the position command dimension.

        Returns:
            str: A description of the position command dimension.
        """
        return f"\tPosition Command dimension: {tuple(self.command_pos_b.shape[1:])}\n"

    def _str_orient(self) -> str:
        """
        Return a string representation of the orientation command dimension.

        Returns:
            str: A description of the orientation command dimension.
        """
        return f"\\Orientation Command dimension: {tuple(self.command_orient_RPY_b.shape[1:])}\n"

    def _str_base(self) -> str:
        """
        Return a base string representation of the command generator.

        Returns:
            str: A base description of the command generator.
        """
        msg = f"{self.__class__.__name__}:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        msg += f"\tStanding probability: {self.cfg.rel_standing_envs}"
        return msg

    def __str__(self) -> str:
        """
        Return a complete string representation of the command generator.

        Returns:
            str: A complete description including position and orientation.
        """
        msg = self._str_base()
        msg += self._str_pos()
        msg += self._str_orient()
        return msg

    def _update_pos_metrics(self):
        """
        Update the position error metrics.
        """
        max_command_time = self.cfg.resampling_time_range[1]
        max_command_step = max_command_time / self._env.step_dt

        offset_link_pos_w = self._get_offset_link_pos_w()
        command_pos_w = self._get_command_pos_w()
        self.metrics["position_error"] += (
            torch.linalg.norm((offset_link_pos_w - command_pos_w), dim=-1) / max_command_step
        )

    def _update_orient_metrics(self):
        """
        Update the orientation error metrics.
        """
        max_command_time = self.cfg.resampling_time_range[1]
        max_command_step = max_command_time / self._env.step_dt

        target_quat_w = self._get_command_quat_w()
        offset_link_quat_w = self._get_offset_link_quat_w()

        ang_error = math_utils.quat_error_magnitude(offset_link_quat_w, target_quat_w)
        self.metrics["orientation_error"] += ang_error / max_command_step

    def _update_metrics(self):
        """
        Update both position and orientation metrics.
        """
        self._update_pos_metrics()
        self._update_orient_metrics()

    def _update_command(self):
        """
        If command is fixed in world frame, continuously update the command in base frame as the base moves
        """
        if self._frame in [self.cfg.CommandFrame.ENV_ORIGIN, self.cfg.CommandFrame.INITIAL_BASE]:
            self.command_pos_b, self.command_orient_quat_b = math_utils.subtract_frame_transforms(
                t01=self.asset.data.root_pos_w,
                q01=self.asset.data.root_quat_w,
                t02=self._command_pos_w,
                q02=self._command_orient_quat_w,
            )
            self.command_orient_RPY_b = torch.stack(math_utils.euler_xyz_from_quat(self.command_orient_quat_b), dim=-1)

    def _calculate_sampled_command_RPY_in_b(
        self, env_ids: Sequence[int], roll_orient: torch.Tensor, pitch_orient: torch.Tensor, yaw_orient: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculates the commanded roll, pitch, and yaw (RPY) in the base frame, depending on the configured command frame.

        Args:
            env_ids: List of environment indices to process.
            roll_orient: Tensor of roll angles in radians for each environment.
            pitch_orient: Tensor of pitch angles in radians for each environment.
            yaw_orient: Tensor of yaw angles in radians for each environment.

        Returns:
            torch.Tensor: A tensor of shape (N, 3) where each row corresponds to the commanded [roll, pitch, yaw]
                angles in the base frame for the given environments.

        """
        if self._frame == self.cfg.CommandFrame.ENV_ORIGIN:
            self._command_orient_quat_w[env_ids, :] = math_utils.quat_from_euler_xyz(
                roll=roll_orient,
                pitch=pitch_orient,
                yaw=yaw_orient,
            )
            self._command_orient_RPY_w[env_ids, :] = torch.stack(
                math_utils.euler_xyz_from_quat(self._command_orient_quat_w[env_ids, :]), dim=-1
            )

            #  This works as the env origin is unique hence orient_sampled_quat_env=orient_sampled_quat_w
            command_quat_b = math_utils.quat_mul(
                math_utils.quat_inv(self.asset.data.root_quat_w[env_ids, :]), self._command_orient_quat_w[env_ids, :]
            )

            command_rpy_b = math_utils.euler_xyz_from_quat(command_quat_b)
        elif self._frame == self.cfg.CommandFrame.BASE:
            command_rpy_b = (roll_orient, pitch_orient, yaw_orient)

        elif self._frame == self.cfg.CommandFrame.INITIAL_BASE:
            orient_sampled_quat_initial_base = math_utils.quat_from_euler_xyz(
                roll=roll_orient,
                pitch=pitch_orient,
                yaw=yaw_orient,
            )
            self._command_orient_quat_w[env_ids, :] = math_utils.quat_mul(
                self._initial_root_quat_w[env_ids, :], orient_sampled_quat_initial_base
            )
            self._command_orient_RPY_w[env_ids, :] = torch.stack(
                math_utils.euler_xyz_from_quat(self._command_orient_quat_w[env_ids, :]), dim=-1
            )
            command_quat_b = math_utils.quat_mul(
                math_utils.quat_inv(self.asset.data.root_quat_w[env_ids, :]), self._command_orient_quat_w[env_ids, :]
            )
            command_rpy_b = math_utils.euler_xyz_from_quat(command_quat_b)
        else:
            raise ValueError(f"Unsupported frame: {self._frame}. Supported frames are: {list(self.cfg.CommandFrame)}")

        return math_utils.wrap_to_pi(torch.stack(command_rpy_b, dim=-1))

    def _calculate_sampled_command_pos_in_b(
        self, env_ids: Sequence[int], x_pos: torch.Tensor, y_pos: torch.Tensor, z_pos: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculates the commanded position in the base frame depending on the configured command frame.

        Args:
            env_ids: List of environment indices to process.
            x_pos: X positions in meters (shape: N,).
            y_pos: Y positions in meters (shape: N,).
            z_pos: Z positions in meters (shape: N,).

        Returns:
            torch.Tensor: A tensor of shape (N, 3) containing the commanded positions
                in the base frame for the given environments.
        """
        sampled_pos = torch.stack((x_pos, y_pos, z_pos), dim=1)
        if self._frame == self.cfg.CommandFrame.ENV_ORIGIN:
            #  This works as the env origin is unique so there is no need for re-orientation
            self._command_pos_w[env_ids, :] = sampled_pos[:, 0:3] + self._env_origin_pos[env_ids, :]
            command_pos_b, _ = math_utils.subtract_frame_transforms(
                t01=self.asset.data.root_pos_w[env_ids, :],
                q01=self.asset.data.root_quat_w[env_ids, :],
                t02=self._command_pos_w[env_ids, :],
            )
            return command_pos_b
        elif self._frame == self.cfg.CommandFrame.BASE:
            return sampled_pos
        elif self._frame == self.cfg.CommandFrame.INITIAL_BASE:
            self._command_pos_w[env_ids, :] = math_utils.transform_points(
                points=sampled_pos[:, 0:3].reshape(len(env_ids), 1, -1),
                pos=self._initial_root_pos_w[env_ids, :],
                quat=self._initial_root_quat_w[env_ids, :],
            ).squeeze(1)
            command_pos_b, _ = math_utils.subtract_frame_transforms(
                t01=self.asset.data.root_pos_w[env_ids, :],
                q01=self.asset.data.root_quat_w[env_ids, :],
                t02=self._command_pos_w[env_ids, :],
            )
            return command_pos_b
        else:
            raise ValueError(f"Unsupported frame: {self._frame}. Supported frames are: {list(self.cfg.CommandFrame)}")

    def _resample_orient_command(self, env_ids: Sequence[int]):
        """
        Resample orientation commands for the specified environment IDs.

        Args:
            env_ids (Sequence[int]): The IDs of the environments to resample commands for.
        """
        r_ori = torch.empty(len(env_ids), device=self.device)
        roll_orient = r_ori.uniform_(*self.cfg.ranges.roll).clone()
        pitch_orient = r_ori.uniform_(*self.cfg.ranges.pitch).clone()
        yaw_orient = r_ori.uniform_(*self.cfg.ranges.yaw).clone()
        self.command_orient_RPY_b[env_ids, :] = self._calculate_sampled_command_RPY_in_b(
            env_ids=env_ids,
            roll_orient=roll_orient,
            pitch_orient=pitch_orient,
            yaw_orient=yaw_orient,
        )
        self.command_orient_quat_b[env_ids, :] = self._get_command_quat_b(env_ids=env_ids)

    def _resample_pos_command(self, env_ids: Sequence[int]):
        """
        Resample position commands for the specified environment IDs.

        Args:
            env_ids (Sequence[int]): The IDs of the environments to resample commands for.
        """
        r_pos = torch.empty(len(env_ids), device=self.device)
        x_pos = r_pos.uniform_(*self.cfg.ranges.pos_x).clone()
        y_pos = r_pos.uniform_(*self.cfg.ranges.pos_y).clone()
        z_pos = r_pos.uniform_(*self.cfg.ranges.pos_z).clone()
        self.command_pos_b[env_ids, :] = self._calculate_sampled_command_pos_in_b(
            env_ids=env_ids,
            x_pos=x_pos,
            y_pos=y_pos,
            z_pos=z_pos,
        )

    def _resample_command(self, env_ids: Sequence[int]):
        """
        Resample both position and orientation commands for the specified environment IDs.

        Args:
            env_ids (Sequence[int]): The IDs of the environments to resample commands for.
        """
        super()._resample_command(env_ids=env_ids)
        self._resample_orient_command(env_ids=env_ids)
        self._resample_pos_command(env_ids=env_ids)
