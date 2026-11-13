import torch
from torch.utils.tensorboard import SummaryWriter
import os
import yaml
from collections import defaultdict
import numpy as np

from .config import TrainConfig


class Recorder:

    def __init__(self, cfg: TrainConfig, num_envs):
        self.cfg = cfg
        self.num_envs = num_envs
        self.save_dir = cfg.save_dir
        self.model_dir = os.path.join(self.cfg.save_dir, "nn")
        os.makedirs(self.model_dir, exist_ok=True)
        self.writer = SummaryWriter(os.path.join(self.cfg.save_dir, "summaries"))
        if self.cfg.wandb:
            import wandb
            self.wandb = wandb
            try:
                run = wandb.init(
                    project=self.cfg.wandb_project,
                    dir=self.cfg.save_dir,
                    name=self.cfg.wandb_runname,
                    config=self.cfg.to_dict(),
                )
            except Exception as e:
                print(f"[Recorder] wandb.init FAILED: {e}")
                raise
            print(f"[Recorder] wandb run URL: {run.url}")

        self.episode_statistics = defaultdict(lambda: np.zeros(self.num_envs))
        self.last_episode = defaultdict(list)
        self.last_episode["steps"] = []
        self.episode_steps = np.zeros(self.num_envs, dtype=int)

        with open(os.path.join(self.save_dir, "config.yaml"), "w") as file:
            yaml.safe_dump(self.cfg.to_dict(), file)

    def record_episode_statistics(self, done, ep_info, it, write_record=False):
        done = done.detach().cpu().numpy().astype(bool)
        self.episode_steps += 1
        self.last_episode["steps"].extend(self.episode_steps[done].tolist())
        self.episode_steps[done] = 0

        for key, value in ep_info.items():
            self.episode_statistics[key] += value.detach().cpu().numpy()
            self.last_episode[key].extend(self.episode_statistics[key][done].tolist())
            self.episode_statistics[key][done] = 0

        if write_record and done.sum() > 0:
            for key in self.last_episode.keys():
                path = key
                value = self._mean(self.last_episode[key])
                self.writer.add_scalar(path, value, it)
                if self.cfg.wandb:
                    self.wandb.log({path: value}, step=it)
                self.last_episode[key].clear()

    def record_statistics(self, statistics, it):
        for key, value in statistics.items():
            self.writer.add_scalar(key, float(value), it)
            if self.cfg.wandb:
                self.wandb.log({key: float(value)}, step=it)

    def save(self, model_dict, it):
        path = os.path.join(self.model_dir, "model_{}.pth".format(it))
        print("Saving model to {}".format(path))
        torch.save(model_dict, path)

    def _mean(self, data):
        if len(data) == 0:
            return 0.0
        else:
            return sum(data) / len(data)
