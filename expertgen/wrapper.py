"""Vector environment adapter and frozen-prior action chunking."""

import torch


class SteeringEnv:
    def __init__(self, env, prior=None, action_horizon=8, skip_steps=1):
        self.env = env
        self.unwrapped = env.unwrapped
        self.device = env.unwrapped.device
        self.num_envs = env.unwrapped.num_envs
        self.num_obs = env.unwrapped.single_observation_space["policy"].shape[0]
        self.num_privileged_obs = 0
        self.action_dim = env.unwrapped.single_action_space.shape[0]
        self.prior = prior
        self.action_horizon = action_horizon if prior else 1
        self.skip_steps = skip_steps
        if self.action_horizon < 1 or skip_steps < 1:
            raise ValueError("Action horizon and skip steps must be positive")
        if prior and (prior.action_dim != self.action_dim or (action_horizon - 1) * skip_steps >= prior.horizon):
            raise ValueError("Prior action dimension/horizon does not match the environment")
        self.num_actions = prior.horizon * prior.action_dim if prior else self.action_dim
        self._observations = None
        self._success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    @property
    def episode_length_buf(self):
        return self.unwrapped.episode_length_buf

    @property
    def max_episode_length(self):
        return self.unwrapped.max_episode_length

    def _split(self, observations, extras):
        extras = dict(extras)
        prior_obs = observations.get("vpl", extras.get("vpl", {}))
        prior_obs = {k: v.clone() for k, v in prior_obs.items()}
        if "task_index" in prior_obs:
            prior_obs["task_index"] = prior_obs["task_index"].reshape(self.num_envs, -1)
        self._observations = prior_obs
        extras["vpl"] = prior_obs
        extras.setdefault("log", {})
        return {"policy": observations["policy"]}, extras

    def reset(self, **kwargs):
        self._success.zero_()
        return self._split(*self.env.reset(**kwargs))

    def hold_actions(self):
        """Hold the current pose after an automatic reset within an action chunk."""
        pose = self._observations["eef_pose"].reshape(self.num_envs, 4, 4)
        action = torch.cat((pose[:, :3, 3], pose[:, :2, :3].reshape(self.num_envs, 6)), dim=-1)
        if self.action_dim == 10:
            # The two knuckle joints have opposite signs. The action is their
            # positive angular magnitude (radians), with zero meaning open.
            gripper = self._observations["joint_pos"][:, 0, -2:].abs().mean(dim=-1, keepdim=True)
            action = torch.cat((action, gripper), dim=-1)
        return action

    @torch.no_grad()
    def step(self, actions):
        if self.prior:
            chunk = self.prior(self._observations, actions.reshape(self.num_envs, self.prior.horizon, -1))
        else:
            chunk = actions[:, None, :]
        reward = torch.zeros(self.num_envs, device=self.device)
        done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        timeout = torch.zeros_like(done)
        episode_success = torch.zeros_like(done)
        terminal_obs = None
        for i in range(self.action_horizon):
            step_actions = chunk[:, i * self.skip_steps].float().clone()
            step_actions[done] = self.hold_actions()[done]
            # Snapshot before the step; reset hooks additionally capture success
            # on the final physics step before Isaac Lab automatically resets.
            self._success |= self.unwrapped.get_success().bool()
            observations, step_reward, terminated, truncated, extras = self.env.step(step_actions)
            observations, extras = self._split(observations, extras)
            finished = terminated | truncated
            self._success |= self.unwrapped.get_success().bool() & ~finished
            reset_success = getattr(self.unwrapped, "last_episode_success", torch.zeros_like(done))
            self._success |= reset_success & finished
            newly_done = finished & ~done
            episode_success[newly_done] = self._success[newly_done]
            reward[~done] += step_reward[~done]
            if terminal_obs is None:
                terminal_obs = observations["policy"].clone()
            terminal_obs[~done] = observations["policy"][~done]
            self._success[finished] = False
            timeout |= truncated & ~done
            done |= finished
        extras["time_outs"] = timeout
        extras["episode_success"] = episode_success
        # Sparse benchmark runs disable timeout bootstrapping: Isaac Lab returns
        # post-reset observations at termination, not terminal observations.
        extras["raw_next_obs"] = terminal_obs
        return observations, reward, done, extras

    def close(self):
        self.env.close()
