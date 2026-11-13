"""One-time export in the original checkpoint's training environment.

The output contains the frozen state encoder, DDIM sampler and normalizer.
Only this conversion tool imports visuomotor; release inference uses PyTorch.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

import torch


class ExportDecoder(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        # Register tensor-bearing children without Lightning's trainer properties.
        for name, module in policy.named_children():
            self.add_module(name, module)
        object.__setattr__(self, "policy", policy)

    def forward(self, observations, noise):
        features = self.policy.encode(self.policy.prepare_inputs(dict(observations)))
        action = self.policy.head.predict_action(features, trajectory=noise)
        if self.policy.normalizer is not None:
            action = self.policy.normalizer["action"].unnormalize(action)
        return action


def portable_devices(module):
    """Replace trace-time device constants with the initial noise's device.

    The model is frozen first so all subgraphs are inlined. This permits a CPU
    export to run on any CUDA index through torch.jit.load(map_location=...).
    """
    graph = module.graph
    noise = list(graph.inputs())[-1]
    device = graph.create("prim::device", [noise])
    device.output().setType(torch._C.DeviceObjType.get())
    device.insertBefore(next(graph.nodes()))

    def rewrite(block):
        for node in list(block.nodes()):
            for child in node.blocks():
                rewrite(child)
            if node.kind() == "prim::Constant" and str(node.output().type()) == "Device":
                node.output().replaceAllUsesWith(device.output())
                node.destroy()
    rewrite(graph)
    graph.lint()
    return module


def export(checkpoint_path, output, source):
    from omegaconf import OmegaConf
    from visuomotor.models.model_registry import REGISTRY, ModelType

    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = OmegaConf.create(checkpoint["hyper_parameters"])
    if config.data.obs_keys.visual:
        raise ValueError("This exporter supports state-based diffusion priors only")
    config.action_head.use_cuda_graph = False
    config.action_head.compile_model = False
    policy = REGISTRY.create_model(config=config, model_type=ModelType.POLICY)
    policy.load_state_dict(checkpoint["state_dict"])
    policy.cpu().eval().requires_grad_(False)
    decoder = ExportDecoder(policy).eval()
    shapes = {k: [int(config.data.n_obs_history_state), *list(v.shape)] for k, v in config.data.obs_keys.state.items()}
    if config.get("task_encoder") is not None:
        shapes["task_index"] = [1]
    horizon, action_dim = int(config.action_head.horizon), int(config.action_head.action_dim)

    def inputs(batch, device="cpu"):
        observations = {k: torch.randn(batch, *shape, device=device) for k, shape in shapes.items()}
        if "task_index" in observations:
            observations["task_index"] = (torch.arange(batch, device=device) % int(config.task_encoder.num_datasets))[:, None]
        noise = torch.randn(batch, horizon, action_dim, device=device)
        return observations, noise

    with torch.no_grad():
        traced = torch.jit.trace(decoder, inputs(2), strict=False, check_trace=False)
        traced = portable_devices(torch.jit.freeze(traced))
        serialized = io.BytesIO()
        torch.jit.save(traced, serialized)
        errors = {}
        for device in ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []):
            decoder.to(device)
            policy.to(device)
            # Frozen tensor constants relocate on load, rather than Module.to().
            runtime = torch.jit.load(io.BytesIO(serialized.getvalue()), map_location=device)
            for batch in (1, 3, 8):
                obs, noise = inputs(batch, device)
                expected = policy.predict_action(dict(obs), batched=True, trajectory=noise).reshape(batch, horizon, action_dim)
                actual = runtime(obs, noise)
                print(f"Parity {device}, batch={batch}: max abs error={float((actual - expected).abs().max()):.8g}", flush=True)
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
                errors[f"{device}/batch_{batch}"] = float((actual - expected).abs().max())
        metadata = {
            "format_version": 1, "horizon": horizon, "action_dim": action_dim,
            "observation_shapes": shapes, "source": source,
            "source_sha256": hashlib.file_digest(open(checkpoint_path, "rb"), "sha256").hexdigest(),
            "torch_version": torch.__version__, "parity_max_absolute_errors": errors,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        # Save CPU tensors for a portable, self-contained artifact.
        traced.cpu().save(str(output), _extra_files={"metadata.json": json.dumps(metadata)})
        output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--source", default="local checkpoint", help="Checkpoint provenance, recorded in metadata")
    args = p.parse_args()
    export(args.checkpoint, args.output, args.source)
