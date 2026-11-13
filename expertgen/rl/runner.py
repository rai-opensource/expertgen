import os

os.environ["TORCHDYNAMO_INLINE_INBUILT_NN_MODULES"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import random
import time
import math
from typing import Dict

import tqdm
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import autocast, GradScaler

from tensordict import TensorDict
from omegaconf import OmegaConf

from .fast_td3_utils import (
    EmpiricalNormalization,
    RewardNormalizer,
    SimpleReplayBuffer,
    save_params,
    mark_step,
)
from expertgen.wrapper import SteeringEnv
from .config import TrainConfig

torch.set_float32_matmul_precision("high")


class Runner:
    def __init__(self, envs: SteeringEnv, cfg: TrainConfig, test=False):
        self.envs = envs
        self.args = args = cfg.alg_cfgs
        self.cfg = cfg

        self.amp_enabled = args.amp and args.cuda and torch.cuda.is_available()
        self.amp_device_type = (
            "cuda"
            if args.cuda and torch.cuda.is_available()
            else "mps" if args.cuda and torch.backends.mps.is_available() else "cpu"
        )
        self.amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16

        self.scaler = GradScaler(enabled=self.amp_enabled and self.amp_dtype == torch.float16)

        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        torch.backends.cudnn.deterministic = args.torch_deterministic

        if not args.cuda:
            device = torch.device("cpu")
        else:
            if torch.cuda.is_available():
                device = torch.device(f"cuda:{args.device_rank}")
            elif torch.backends.mps.is_available():
                device = torch.device(f"mps:{args.device_rank}")
            else:
                raise ValueError("No GPU available")
        print(f"Using device: {device}")
        self.device = device

        n_act = envs.num_actions
        n_obs = envs.num_obs if type(envs.num_obs) == int else envs.num_obs[0]

        self.asymmetric_obs = ASYMMETRIC_OBS = False
        if self.asymmetric_obs:
            n_critic_obs = (
                envs.num_privileged_obs
                if type(envs.num_privileged_obs) == int
                else envs.num_privileged_obs[0]
            )
        else:
            n_critic_obs = n_obs
        self.action_low, self.action_high = -1.0, 1.0

        if args.obs_normalization:
            self.obs_normalizer = EmpiricalNormalization(shape=n_obs, device=device)
            self.critic_obs_normalizer = EmpiricalNormalization(
                shape=n_critic_obs, device=device
            )
        else:
            self.obs_normalizer = nn.Identity()
            self.critic_obs_normalizer = nn.Identity()

        if args.reward_normalization:
            self.reward_normalizer = RewardNormalizer(
                gamma=args.gamma,
                device=device,
                g_max=min(abs(args.v_min), abs(args.v_max)),
            )
            self.update_stats = self.reward_normalizer.update_stats
        else:
            self.reward_normalizer = nn.Identity()

        actor_kwargs = {
            "n_obs": n_obs,
            "n_act": n_act,
            "num_envs": envs.num_envs,
            "device": device,
            "init_scale": args.init_scale,
            "hidden_dim": args.actor_hidden_dim,
            "std_min": args.std_min,
            "std_max": args.std_max,
            "use_sem": args.use_sem,
        }
        critic_kwargs = {
            "n_obs": n_critic_obs,
            "n_act": n_act,
            "num_atoms": args.num_atoms,
            "v_min": args.v_min,
            "v_max": args.v_max,
            "hidden_dim": args.critic_hidden_dim,
            "use_sem": args.use_sem,
            "device": device,
        }

        from .fast_td3 import Actor, Critic
        actor_cls, critic_cls = Actor, Critic
        actor_kwargs["action_scale"] = args.action_bounds

        self.actor = actor = actor_cls(**actor_kwargs)

        # from tensordict import from_module

        # actor_detach = actor_cls(**actor_kwargs)
        # # Copy params to actor_detach without grad
        # from_module(actor).data.to_module(actor_detach)
        self.policy = actor.explore

        self.qnet = qnet = critic_cls(**critic_kwargs)
        self.qnet_target = qnet_target = critic_cls(**critic_kwargs)
        self.qnet_target.load_state_dict(self.qnet.state_dict())

        if self.cfg.checkpoint:
            # Load checkpoint if specified
            torch_checkpoint = torch.load(
                f"{self.cfg.checkpoint}", map_location=self.device, weights_only=False
            )

            if "noise_scales" in torch_checkpoint["actor_state_dict"] and torch_checkpoint["actor_state_dict"]["noise_scales"].shape == actor.noise_scales.shape:
                actor.noise_scales.copy_(torch_checkpoint["actor_state_dict"]["noise_scales"])

            torch_checkpoint["actor_state_dict"].pop("noise_scales", None)

            incompatible = self.actor.load_state_dict(torch_checkpoint["actor_state_dict"], strict=False)
            if set(incompatible.missing_keys) - {"noise_scales"} or incompatible.unexpected_keys:
                raise ValueError(f"Incompatible steering checkpoint: {incompatible}")
            self.obs_normalizer.load_state_dict(torch_checkpoint["obs_normalizer_state"])
            self.critic_obs_normalizer.load_state_dict(
                torch_checkpoint["critic_obs_normalizer_state"]
            )
            # self.qnet.load_state_dict(torch_checkpoint["qnet_state_dict"])
            # self.qnet_target.load_state_dict(torch_checkpoint["qnet_target_state_dict"])
            self.global_step = torch_checkpoint["global_step"]
        else:
            self.global_step = 0

        if test:
            self.actor.eval()
            self.obs_normalizer.eval()
            self.critic_obs_normalizer.eval()
            # if test, we do not initialize optimizers and replay buffer to save the memory
            return

        self.q_optimizer = optim.AdamW(
            list(qnet.parameters()),
            lr=torch.tensor(args.critic_learning_rate, device=device),
            weight_decay=args.weight_decay,
        )
        self.actor_optimizer = optim.AdamW(
            list(actor.parameters()),
            lr=torch.tensor(args.actor_learning_rate, device=device),
            weight_decay=args.weight_decay,
        )

        # Add learning rate schedulers
        self.q_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.q_optimizer,
            T_max=cfg.max_iterations,
            eta_min=torch.tensor(args.critic_learning_rate_end, device=device),
        )
        self.actor_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.actor_optimizer,
            T_max=cfg.max_iterations,
            eta_min=torch.tensor(args.actor_learning_rate_end, device=device),
        )

        self.rb = SimpleReplayBuffer(
            n_env=envs.num_envs,
            buffer_size=args.buffer_size,
            n_obs=n_obs,
            n_act=n_act,
            n_critic_obs=n_critic_obs,
            asymmetric_obs=self.asymmetric_obs,
            playground_mode=False,
            n_steps=args.num_steps,
            gamma=args.gamma,
            device=device,
        )

        self.policy_noise = args.policy_noise
        self.noise_clip = args.noise_clip

        # optionally initialize last layer of the actor to zeros
        if self.args.zero_init:
            with torch.no_grad():
                self.actor.fc_mu[0].weight.fill_(0.0)
                self.actor.fc_mu[0].bias.fill_(0.0)

    def update_main(self, data, logs_dict):
        with autocast(
            device_type=self.amp_device_type, dtype=self.amp_dtype, enabled=self.amp_enabled
        ):
            observations = data["observations"]
            next_observations = data["next"]["observations"]
            if self.asymmetric_obs:
                critic_observations = data["critic_observations"]
                next_critic_observations = data["next"]["critic_observations"]
            else:
                critic_observations = observations
                next_critic_observations = next_observations
            actions = data["actions"]
            rewards = data["next"]["rewards"]
            dones = data["next"]["dones"].bool()
            truncations = data["next"]["truncations"].bool()
            if self.args.disable_bootstrap:
                bootstrap = (~dones).float()
            else:
                bootstrap = (truncations | ~dones).float()

            clipped_noise = torch.randn_like(actions)
            clipped_noise = clipped_noise.mul(self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )

            next_state_actions = (self.actor(next_observations) + clipped_noise).clamp(
                self.action_low, self.action_high
            )
            discount = self.args.gamma ** data["next"]["effective_n_steps"]

            with torch.no_grad():
                qf1_next_target_projected, qf2_next_target_projected = (
                    self.qnet_target.projection(
                        next_critic_observations,
                        next_state_actions,
                        rewards,
                        bootstrap,
                        discount,
                    )
                )
                qf1_next_target_value = self.qnet_target.get_value(qf1_next_target_projected)
                qf2_next_target_value = self.qnet_target.get_value(qf2_next_target_projected)
                if self.args.use_cdq:
                    qf_next_target_dist = torch.where(
                        qf1_next_target_value.unsqueeze(1)
                        < qf2_next_target_value.unsqueeze(1),
                        qf1_next_target_projected,
                        qf2_next_target_projected,
                    )
                    qf1_next_target_dist = qf2_next_target_dist = qf_next_target_dist
                else:
                    qf1_next_target_dist, qf2_next_target_dist = (
                        qf1_next_target_projected,
                        qf2_next_target_projected,
                    )

            qf1, qf2 = self.qnet(critic_observations, actions)
            qf1_loss = -torch.sum(
                qf1_next_target_dist * F.log_softmax(qf1, dim=1), dim=1
            ).mean()
            qf2_loss = -torch.sum(
                qf2_next_target_dist * F.log_softmax(qf2, dim=1), dim=1
            ).mean()
            qf_loss = qf1_loss + qf2_loss

        self.q_optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(qf_loss).backward()
        self.scaler.unscale_(self.q_optimizer)

        if self.args.use_grad_norm_clipping:
            critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.qnet.parameters(),
                max_norm=self.args.max_grad_norm if self.args.max_grad_norm > 0 else float("inf"),
            )
        else:
            critic_grad_norm = torch.tensor(0.0, device=self.device)
        self.scaler.step(self.q_optimizer)
        self.scaler.update()

        logs_dict["critic_grad_norm"] = critic_grad_norm.detach()
        logs_dict["qf_loss"] = qf_loss.detach()
        logs_dict["qf_max"] = qf1_next_target_value.max().detach()
        logs_dict["qf_min"] = qf1_next_target_value.min().detach()
        return logs_dict

    def update_pol(self, data, logs_dict):
        with autocast(
            device_type=self.amp_device_type, dtype=self.amp_dtype, enabled=self.amp_enabled
        ):
            critic_observations = (
                data["critic_observations"]
                if self.asymmetric_obs
                else data["observations"]
            )

            qf1, qf2 = self.qnet(critic_observations, self.actor(data["observations"]))
            qf1_value = self.qnet.get_value(F.softmax(qf1, dim=1))
            qf2_value = self.qnet.get_value(F.softmax(qf2, dim=1))
            if self.args.use_cdq:
                qf_value = torch.minimum(qf1_value, qf2_value)
            else:
                qf_value = (qf1_value + qf2_value) / 2.0
            actor_loss = -qf_value.mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(actor_loss).backward()
        self.scaler.unscale_(self.actor_optimizer)
        if self.args.use_grad_norm_clipping:
            actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(),
                max_norm=self.args.max_grad_norm if self.args.max_grad_norm > 0 else float("inf"),
            )
        else:
            actor_grad_norm = torch.tensor(0.0, device=self.device)
        self.scaler.step(self.actor_optimizer)
        self.scaler.update()
        logs_dict["actor_grad_norm"] = actor_grad_norm.detach()
        logs_dict["actor_loss"] = actor_loss.detach()
        return logs_dict

    @torch.no_grad()
    def soft_update(self, src, tgt, tau: float):
        src_ps = [p.data for p in src.parameters()]
        tgt_ps = [p.data for p in tgt.parameters()]

        torch._foreach_mul_(tgt_ps, 1.0 - tau)
        torch._foreach_add_(tgt_ps, src_ps, alpha=tau)

    def step_env(self, obs, actions, infos):
        next_obs_dict, rewards, dones, infos = self.envs.step(actions.float())
        truncations = infos["time_outs"]
        next_obs = next_obs_dict["policy"]

        if self.args.reward_normalization:
            self.update_stats(rewards, dones.float())

        if self.asymmetric_obs:
            next_critic_obs = infos["observations"]["critic"]
        else:
            next_critic_obs = next_obs
        # The adapter supplies the last observation from the action chunk.
        # Terminal transitions do not bootstrap in the released configuration.
        if "raw_next_obs" not in infos:
            true_next_obs = torch.where(
                dones[:, None] > 0, obs, next_obs
            )
        else:
            true_next_obs = torch.where(
                dones[:, None] > 0, infos["raw_next_obs"], next_obs
            )

        if self.asymmetric_obs:
            true_next_critic_obs = torch.where(
                dones[:, None] > 0,
                infos["observations"]["raw"]["critic_obs"],
                next_critic_obs,
            )
        else:
            true_next_critic_obs = true_next_obs
        return true_next_obs, next_obs, \
               true_next_critic_obs, next_critic_obs, \
               rewards, dones, truncations, infos

    def train(self, recorder, init_at_random_ep_length=False):
        self.recorder = recorder
        if self.args.compile:
            compile_mode = self.args.compile_mode
            update_main = torch.compile(self.update_main, mode=compile_mode, backend="aot_eager")
            update_pol = torch.compile(self.update_pol, mode=compile_mode, backend="aot_eager")
            policy = torch.compile(self.policy, mode=None, backend="aot_eager")
            normalize_obs = torch.compile(self.obs_normalizer.forward, mode=None, backend="aot_eager")
            normalize_critic_obs = torch.compile(self.critic_obs_normalizer.forward, mode=None, backend="aot_eager")
            if self.args.reward_normalization:
                self.update_stats = torch.compile(self.reward_normalizer.update_stats, mode=None, backend="aot_eager")
            normalize_reward = torch.compile(self.reward_normalizer.forward, mode=None, backend="aot_eager")
        else:
            update_main = self.update_main
            update_pol = self.update_pol
            normalize_obs = self.obs_normalizer.forward
            normalize_critic_obs = self.critic_obs_normalizer.forward
            if self.args.reward_normalization:
                self.update_stats = self.reward_normalizer.update_stats
            normalize_reward = self.reward_normalizer.forward
            policy = self.policy

        if self.asymmetric_obs:
            obs, critic_obs = self.envs.reset_with_critic_obs()
            critic_obs = torch.as_tensor(critic_obs, device=self.device, dtype=torch.float)
        else:
            obs_dict, infos = self.envs.reset()
            obs = obs_dict["policy"]

        if init_at_random_ep_length:
            self.envs.unwrapped.episode_length_buf = torch.randint_like(
                self.envs.unwrapped.episode_length_buf, high=int(self.envs.unwrapped.max_episode_length)
            )

        global_step = self.global_step
        dones = None
        pbar = tqdm.tqdm(total=self.cfg.max_iterations, initial=global_step)
        start_time = None
        desc = ""

        while global_step < self.cfg.max_iterations:
            mark_step()
            logs_dict = TensorDict()
            if (
                start_time is None
                and global_step >= self.args.measure_burnin + self.args.learning_starts
            ):
                start_time = time.time()
                measure_burnin = global_step

            with torch.no_grad(), autocast(
                device_type=self.amp_device_type, dtype=self.amp_dtype, enabled=self.amp_enabled
            ):
                norm_obs = normalize_obs(obs)
                actions = policy(obs=norm_obs, dones=dones)

            true_next_obs, next_obs, true_next_critic_obs, \
                next_critic_obs, rewards, dones, truncations, infos = self.step_env(obs, actions, infos)

            transition = TensorDict(
                {
                    "observations": obs,
                    "actions": torch.as_tensor(actions, device=self.device, dtype=torch.float),
                    "next": {
                        "observations": true_next_obs,
                        "rewards": torch.as_tensor(
                            rewards, device=self.device, dtype=torch.float
                        ),
                        "truncations": truncations.long(),
                        "dones": dones.long(),
                    },
                },
                batch_size=(self.envs.num_envs,),
                device=self.device,
            )
            if self.asymmetric_obs:
                transition["critic_observations"] = critic_obs
                transition["next"]["critic_observations"] = true_next_critic_obs
            self.rb.extend(transition)

            obs = next_obs
            if self.asymmetric_obs:
                critic_obs = next_critic_obs

            ep_info = {"reward": rewards}
            self.recorder.record_episode_statistics(dones, ep_info, global_step, True)
            self.recorder.record_statistics(infos["log"], global_step)

            if global_step > self.args.learning_starts:
                for i in range(self.args.num_updates):
                    data = self.rb.sample(max(1, self.args.batch_size // self.envs.num_envs))
                    data["observations"] = normalize_obs(data["observations"])
                    data["next"]["observations"] = normalize_obs(
                        data["next"]["observations"]
                    )
                    if self.asymmetric_obs:
                        data["critic_observations"] = normalize_critic_obs(
                            data["critic_observations"]
                        )
                        data["next"]["critic_observations"] = normalize_critic_obs(
                            data["next"]["critic_observations"]
                        )
                    raw_rewards = data["next"]["rewards"]
                    data["next"]["rewards"] = normalize_reward(raw_rewards)

                    logs_dict = update_main(data, logs_dict)
                    if global_step > self.args.policy_learning_starts:
                        if self.args.num_updates > 1:
                            if i % self.args.policy_frequency == 1:
                                logs_dict = update_pol(data, logs_dict)
                        else:
                            if global_step % self.args.policy_frequency == 0:
                                logs_dict = update_pol(data, logs_dict)

                    self.soft_update(self.qnet, self.qnet_target, self.args.tau)

                if global_step % 100 == 0 and start_time is not None:
                    speed = (global_step - measure_burnin) / (time.time() - start_time)
                    pbar.set_description(f"{speed: 4.4f} sps, " + desc)
                    with torch.no_grad():
                        logs = {
                            "qf_loss": logs_dict["qf_loss"].mean(),
                            "qf_max": logs_dict["qf_max"].mean(),
                            "qf_min": logs_dict["qf_min"].mean(),
                            "critic_grad_norm": logs_dict["critic_grad_norm"].mean(),
                            "env_rewards": rewards.mean(),
                            "buffer_rewards": raw_rewards.mean(),
                        }
                        if global_step > self.args.policy_learning_starts:
                            logs.update({
                                "actor_loss": logs_dict["actor_loss"].mean(),
                                "actor_grad_norm": logs_dict["actor_grad_norm"].mean(),
                            })
                    logs.update(infos["log"])
                    self.recorder.record_statistics(logs, global_step)

                if (
                    self.args.save_interval > 0
                    and global_step % self.args.save_interval == 0
                ):
                    print(f"Saving model at global step {global_step}")
                    save_params(
                        global_step,
                        self.actor,
                        self.qnet,
                        self.qnet_target,
                        self.obs_normalizer,
                        self.critic_obs_normalizer,
                        self.args,
                        self.recorder.model_dir + f"/{global_step}.pt",
                    )
                    # save jit script
                    self.save_jit_policy(
                        self.recorder.model_dir + f"/{global_step}_jit.pt"
                    )
                    # save to wandb artifact
                    if self.cfg.wandb:
                        import wandb
                        artifact = wandb.Artifact(
                            name=self.cfg.wandb_runname,
                            type="model",
                            description=f"Model at {self.recorder.model_dir} at {global_step}",
                        )
                        artifact.add_file(
                            self.recorder.model_dir + f"/{global_step}.pt",
                            name="model.pt",
                        )
                        artifact.add_file(
                            self.recorder.model_dir + f"/{global_step}_jit.pt",
                            name="model_jit.pt",
                        )
                        wandb.log_artifact(artifact)

            global_step += 1
            self.actor_scheduler.step()
            self.q_scheduler.step()
            pbar.update(1)

        save_params(
            global_step,
            self.actor,
            self.qnet,
            self.qnet_target,
            self.obs_normalizer,
            self.critic_obs_normalizer,
            self.args,
            self.recorder.model_dir + f"/final.pt",
        )
        # save jit script
        self.save_jit_policy(
            self.recorder.model_dir + f"/final_jit.pt"
        )
        # save to wandb artifact
        if self.cfg.wandb:
            import wandb
            artifact = wandb.Artifact(
                name=self.cfg.wandb_runname,
                type="model",
                description=f"Model at {self.recorder.model_dir} at final step",
            )
            artifact.add_file(
                self.recorder.model_dir + "/final.pt",
                name="model.pt",
            )
            artifact.add_file(
                self.recorder.model_dir + "/final_jit.pt",
                name="model_jit.pt",
            )
            wandb.log_artifact(artifact)

    def inference(self, obs):
        normalize_obs = self.obs_normalizer.forward

        with torch.no_grad(), autocast(
            device_type=self.amp_device_type, dtype=self.amp_dtype, enabled=self.amp_enabled
        ):
            norm_obs = normalize_obs(obs)
            actions = self.actor(obs=norm_obs)
        return actions

    def save_jit_policy(self, save_path: str, example_obs=None):
        """Export a CPU actor without changing the live learner's training mode."""
        import copy
        import json
        from pathlib import Path

        policy = nn.Sequential(copy.deepcopy(self.obs_normalizer), copy.deepcopy(self.actor)).cpu().float().eval()
        example = torch.zeros(2, self.envs.num_obs)
        with torch.no_grad():
            exported = torch.jit.freeze(torch.jit.trace(policy, example))
            torch.testing.assert_close(exported(example), policy(example))
        exported.save(save_path)
        Path(save_path).with_suffix(".json").write_text(json.dumps({
            "observation_dim": self.envs.num_obs,
            "noise_dim": self.envs.num_actions,
            "format": "expertgen-steering-actor-v1",
        }, indent=2) + "\n")
        return exported
