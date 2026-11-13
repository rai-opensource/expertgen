from isaaclab.utils import configclass
from isaaclab.managers import CommandTermCfg
from dataclasses import MISSING
from typing import TYPE_CHECKING
import math
from enum import Enum

from .commands import GenSuccessCommand, UniformLinkPoseCommand
from isaaclab.managers.command_manager import CommandTerm

# if TYPE_CHECKING:
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg


@configclass
class GenSuccessCommandCfg(CommandTermCfg):
    """Configuration for the generated success command."""

    class_type: type[CommandTerm] = GenSuccessCommand
    """The associated command term class to use.

    The class should inherit from :class:`isaaclab.managers.command_manager.CommandTerm`.
    """
    resampling_time_range: tuple[float, float] = 1000000., 10000000.  # this is a dummy value
    """Time before commands are changed [s]."""
    debug_vis: bool = False
    """Whether to visualize debug information. Defaults to False."""


@configclass
class LinkPoseCommandCfg(CommandTermCfg):
    """
    Base configuration class for end-effector pose commands.
    This class provides the base configuration for commands that deal with
    the pose of end-effectors in a scene. It includes settings for the scene entity,
    offset configuration, visual representation of commands, and ranges for pose parameters.

    """

    class_type: type = MISSING
    """The type of command associated with this configuration."""

    asset: SceneEntityCfg = MISSING
    """Configuration for a scene entity to a body that is tracked by the policy command."""

    offset: OffsetCfg | None = None
    """Offset configuration to adjust the published value relative to the link value.
    The offset calculation is as follows:
        offset_link_pos_w = link_pos_w + torch.matmul(link_rot_w, offset.pos)
        offset_link_orient_w = math_utils.quat_mul(offset.rot, link_orient_w)
    where link_orient_w and link_rot_w are the quaternion and rotation matrix
    representation of the link's orientation w.r.t. the world frame.
    """

    cmd_arrow_size: float = 0.35
    """Scalar to define the size of the arrow visual representation. Defaults to 0.35."""

    body_name: str | None = None
    """Name of the rigid body link with respect to which the offset is calculated.
    """

    max_terrain_height: float = 20
    """It is used to initialized the ray-caster.
    """

    stand_still_threshold: float = 0.1
    """ Threshold distance in meters used to determine if the root of the robot has reach the desired pose in the X-Y plane and hence it should considered stationary.
        Used only in is_standing_env().
    """

    @configclass
    class OrientationRanges:
        """
        Configuration for orientation ranges in radians.
        Attributes:
            roll: Range for roll orientation in radians.
            pitch: Range for pitch orientation in radians.
            yaw: Range for yaw orientation in radians.
        """

        roll: tuple[float, float] = (-math.pi, math.pi)  # Rad
        pitch: tuple[float, float] = (-math.pi, math.pi)  # Rad
        yaw: tuple[float, float] = (-math.pi, math.pi)  # Rad

    @configclass
    class PositionRanges:
        """
        Configuration for position ranges in meters.
        Attributes:
            pos_x: Range for x position in meters.
            pos_y: Range for y position in meters.
            pos_z: Range for z position in meters.
        """

        pos_x: tuple[float, float] = (-float("inf"), float("inf"))  # m
        pos_y: tuple[float, float] = (-float("inf"), float("inf"))  # m
        pos_z: tuple[float, float] = (-float("inf"), float("inf"))  # m

    # Helper function to combine position and orientation ranges for pose
    @configclass
    class PoseRanges(PositionRanges, OrientationRanges):
        """Combined configuration for both position and orientation ranges."""

        pass

    ranges: PoseRanges = PoseRanges()
    """Defines the range of possible values for pose parameters."""

    class CommandFrame(Enum):
        ENV_ORIGIN = "env_origin"
        INITIAL_BASE = "initial_robot_base"
        BASE = "robot_base"

    """There are three supported options; either the command is generated with respect to : "env_origin", "robot_base" or "initial_robot_base"
    In case "env_origin" or "initial_robot_base" are chosen, the generated command is fixed throughout the sampled value.
    If "robot_base" is chosen, the command pose is updated with respect to the base pose."""
    frame: CommandFrame = CommandFrame.ENV_ORIGIN

    resampling_time_range: tuple[float, float] = 1000000., 10000000.  # this is a dummy value


@configclass
class UniformLinkPoseCommandCfg(LinkPoseCommandCfg):
    """
    Configuration for uniform pose commands.

    This class extends the base pose command configuration to specify parameters
    for uniform pose commands.

    Attributes:
        class_type: The type of command associated with this configuration.
    """

    class_type: type = UniformLinkPoseCommand
    """The associated command term class to use, inheriting from CommandTerm."""
