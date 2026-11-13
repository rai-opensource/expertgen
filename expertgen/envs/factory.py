"""Create only the requested benchmark, after Isaac Sim has started."""

from expertgen.paths import ANYTASK_ASSETS

ANYTASK_NAMES = (
    "lift_banana", "lift_brick", "open_drawer", "stack_banana_on_can",
    "lift_peach", "put_object_in_closed_drawer", "push_pear_to_center", "place_strawberry_in_bowl",
)


def make_env(benchmark, task, num_envs=16, device="cuda:0", seed=42):
    if benchmark == "anytask":
        if not 0 <= int(task) < len(ANYTASK_NAMES):
            raise ValueError("AnyTask task index must be in [0, 7]")
        if not ANYTASK_ASSETS.is_dir():
            raise FileNotFoundError(f"Missing AnyTask assets: {ANYTASK_ASSETS}. See README.md asset setup.")
        from .anytask.envs.manager_based import FrankaGenMPEnv
        from .anytask.tasks.task_env_cfg import MTBCEightTasksRobotiqEnvCfg
        from .anytask.utils.config import update_scene_cfg_by_task_cfg

        cfg = MTBCEightTasksRobotiqEnvCfg()
        cfg.action_type = "eef_pose_9d"
        cfg.sparse_reward = True
        cfg.episode_length_s = 20.0
        update_scene_cfg_by_task_cfg(cfg, task_type="mtbc_test", task_index=int(task),
                                    replicate_physics=True, add_fence=False, env_spacing=5.0)
        cfg.__post_init__()
        cls = FrankaGenMPEnv
    elif benchmark == "automate":
        from .automate.assembly_dsrl_env import AssemblyDSRLEnv
        from .automate.assembly_env_cfg import AssemblyDSRLEnvCfg

        cfg = AssemblyDSRLEnvCfg()
        cfg.assembly_id = str(task).zfill(5)
        cls = AssemblyDSRLEnv
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    cfg.scene.num_envs = num_envs
    cfg.sim.device = device
    cfg.seed = seed
    return cls(cfg)
