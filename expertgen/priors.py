"""Frozen diffusion inference. Requires only PyTorch and an exported prior."""

import json
from pathlib import Path

import torch


class DiffusionPrior:
    """A portable TorchScript decoder mapping (state, initial noise) to actions.

    Normalization, state encoding, DDIM sampling, and action unnormalization are
    part of the exported graph. No training repository or artifact service is used.
    """

    def __init__(self, path, device="cpu"):
        self.device = torch.device(device)
        metadata = {"metadata.json": ""}
        self.module = torch.jit.load(str(Path(path).expanduser()), map_location=self.device, _extra_files=metadata)
        self.metadata = json.loads(metadata["metadata.json"])
        if self.metadata.get("format_version") != 1:
            raise ValueError("Unsupported ExpertGen prior format")
        self.horizon = int(self.metadata["horizon"])
        self.action_dim = int(self.metadata["action_dim"])
        self.observation_shapes = self.metadata["observation_shapes"]
        self.module.eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, observations, noise):
        if noise.ndim != 3 or tuple(noise.shape[1:]) != (self.horizon, self.action_dim):
            raise ValueError(f"Expected noise [batch, {self.horizon}, {self.action_dim}], got {tuple(noise.shape)}")
        inputs = {}
        for key, shape in self.observation_shapes.items():
            value = observations[key]
            if tuple(value.shape) != (noise.shape[0], *shape):
                raise ValueError(f"Observation {key}: expected {(noise.shape[0], *shape)}, got {tuple(value.shape)}")
            dtype = torch.long if key == "task_index" else torch.float32
            inputs[key] = value.to(device=self.device, dtype=dtype)
        return self.module(inputs, noise.to(device=self.device, dtype=torch.float32))
