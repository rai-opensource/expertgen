from isaaclab.utils import configclass
from isaaclab.envs.mdp import ActionTerm, BinaryJointActionCfg, binary_joint_actions


@configclass
class FrankaBinaryJointPositionActionCfg(BinaryJointActionCfg):
    """Configuration for the binary joint position action term.

    See :class:`BinaryJointPositionAction` for more details.
    """

    class_type: type[ActionTerm] = binary_joint_actions.BinaryJointPositionAction
    flip_actions: bool = False  # whether to flip the meaning of open/close actions
