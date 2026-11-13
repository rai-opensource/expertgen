from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def modify_reward_weight_lin_interp(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    term_name: str,
    weight: tuple[float, float],
    num_steps: tuple[int, int],
):
    """Curriculum that linearly interpolated and modifies a reward weight. The ervolution of the weight as a function of the learning iterations is as follows:

             weight
                ^
                |
     weight[1]  +          ----------
                |         /
                |        /
     weight[0]  +       /
                |
                +-------+--+----------> steps
                        |  |num_steps[1]
                        |
                  num_steps[0]


    Notice that the weight is is not altered below num_steps[0], hold constant above num_steps[1] and lienarly interpolated in between.

    Args:
        env: The learning environment.
        env_ids: Not used since all environments are affected.
        term_name: The name of the reward term.
        weight: the weight is interpolated between weight[0] and weight[1]
        num_steps: num_steps[i] indicates the number of steps for which weight=weight[i], for i=[0,1]. The weight is linearly interpolated in between these steps.
    """
    if env.common_step_counter >= num_steps[0] and env.common_step_counter <= num_steps[1]:
        # obtain term settings
        term_cfg = env.reward_manager.get_term_cfg(term_name)
        # update term settings
        s = (env.common_step_counter - num_steps[0]) / (num_steps[1] - num_steps[0])
        term_cfg.weight = (1.0 - s) * weight[0] + s * weight[1]
        env.reward_manager.set_term_cfg(term_name, term_cfg)
        print(f"Updated reward term {term_name} weight to {term_cfg.weight:.4f} at step {env.common_step_counter}")
