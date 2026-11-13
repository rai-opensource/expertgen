"""Train, evaluate, or smoke-test either benchmark with a local diffusion prior."""

import argparse
import json
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", choices=("automate", "anytask"), required=True)
    p.add_argument("--task", required=True, help="AutoMate assembly ID or AnyTask index (0–7)")
    p.add_argument("--mode", choices=("train", "eval", "smoke"), default="train")
    p.add_argument("--prior", type=Path, help="Exported frozen diffusion prior (.pt)")
    p.add_argument("--checkpoint", type=Path, help="FastTD3 steering checkpoint for evaluation")
    p.add_argument("--base-policy", action="store_true", help="Evaluate Gaussian noise without a steering actor")
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--action-horizon", type=int, default=8)
    p.add_argument("--skip-steps", type=int, default=1)
    p.add_argument("--iterations", type=int, default=100000)
    p.add_argument("--episodes", type=int, default=256)
    p.add_argument("--steps", type=int, default=32, help="Smoke-test control steps")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=Path("outputs/run"))
    p.add_argument("--batch-size", type=int, default=16384)
    p.add_argument("--buffer-size", type=int, default=16384, help="Replay capacity in vector environment steps")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--wandb", action="store_true", help="Opt in to W&B logging using your configured account")
    return p


def main():
    p = parser()
    # --help works on machines without Isaac Sim.
    import sys
    if "--help" in sys.argv or "-h" in sys.argv:
        p.add_argument("--headless", action="store_true", help="Run Isaac Sim without a GUI")
        p.add_argument("--device", default="cuda:0")
        p.parse_args()
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if min(args.num_envs, args.episodes, args.iterations, args.steps) < 1:
        p.error("Environment, episode, iteration and step counts must be positive")
    if args.mode != "smoke" and args.prior is None:
        p.error("--prior is required for training and evaluation")
    if args.mode == "eval" and not args.base_policy and args.checkpoint is None:
        p.error("Evaluation requires --checkpoint or --base-policy")
    if args.checkpoint and args.mode != "eval":
        p.error("--checkpoint is for evaluation; exact training resume is not supported")
    if args.base_policy and args.mode != "eval":
        p.error("--base-policy is an evaluation option")
    for path in (args.prior, args.checkpoint):
        if path is not None and not path.is_file():
            p.error(f"File not found: {path}")
    launcher = AppLauncher(args)
    env = None
    try:
        import torch
        from .envs.factory import make_env
        from .priors import DiffusionPrior
        from .wrapper import SteeringEnv

        torch.manual_seed(args.seed)
        base = make_env(args.benchmark, args.task, args.num_envs, args.device, args.seed)
        env = SteeringEnv(base, DiffusionPrior(args.prior, args.device) if args.prior else None,
                          args.action_horizon, args.skip_steps)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "run.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
        if args.mode == "smoke":
            env.reset(seed=args.seed)
            for _ in range(args.steps):
                actions = torch.randn(args.num_envs, env.num_actions, device=env.device) if env.prior else env.hold_actions()
                obs, rewards, _, _ = env.step(actions)
                if not torch.isfinite(obs["policy"]).all() or not torch.isfinite(rewards).all():
                    raise RuntimeError("Simulation produced non-finite observations or rewards")
            result = {"benchmark": args.benchmark, "task": args.task, "steps": args.steps, "num_envs": args.num_envs}
        else:
            from .rl.config import TrainConfig
            from .rl.runner import Runner

            cfg = TrainConfig(seed=args.seed, checkpoint=str(args.checkpoint or ""), num_envs=args.num_envs,
                              max_iterations=args.iterations, rl_device=args.device, wandb=args.wandb,
                              wandb_runname=f"{args.benchmark}_{args.task}", save_dir=str(args.output))
            cfg.alg_cfgs.device_rank = torch.device(args.device).index or 0
            cfg.alg_cfgs.cuda = torch.device(args.device).type == "cuda"
            cfg.alg_cfgs.compile = not args.no_compile
            cfg.alg_cfgs.amp = not args.no_amp
            cfg.alg_cfgs.buffer_size = args.buffer_size
            cfg.alg_cfgs.batch_size = args.batch_size
            cfg.alg_cfgs.disable_bootstrap = True
            runner = None if args.base_policy else Runner(env, cfg, test=args.mode == "eval")
            if args.mode == "train":
                from .rl.recorder import Recorder
                recorder = Recorder(cfg, env.num_envs)
                try:
                    runner.train(recorder, init_at_random_ep_length=False)
                finally:
                    recorder.writer.close()
                result = {"benchmark": args.benchmark, "task": args.task, "iterations": args.iterations}
            else:
                obs, _ = env.reset(seed=args.seed)
                completed = successes = 0
                while completed < args.episodes:
                    with torch.inference_mode():
                        action = (torch.randn(env.num_envs, env.num_actions, device=env.device)
                                  if args.base_policy else runner.inference(obs["policy"]))
                        obs, _, done, info = env.step(action)
                    ids = done.nonzero().flatten()[:args.episodes - completed]
                    completed += len(ids)
                    successes += int(info["episode_success"][ids].sum().item())
                    if len(ids):
                        print(f"Evaluated {completed}/{args.episodes} episodes; successes={successes}", flush=True)
                result = {"benchmark": args.benchmark, "task": args.task, "seed": args.seed,
                          "episodes": completed, "successes": successes, "success_rate": successes / completed}
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
    finally:
        if env is not None:
            env.close()
        # Kit can terminate Python with status 0 during close(); preserve an
        # exception and its traceback instead of silently masking a failed run.
        if sys.exc_info()[0] is None:
            launcher.app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # SimulationApp's destructor can replace a failing exit status with 0.
        # Report and preserve CLI failures for launchers and smoke-test scripts.
        import os
        import sys
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
