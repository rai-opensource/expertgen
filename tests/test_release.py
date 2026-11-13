"""CPU checks for the release boundaries and action chunk bookkeeping."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from expertgen.envs.factory import ANYTASK_NAMES
from expertgen.paths import DATA_DIR
from expertgen.priors import DiffusionPrior
from expertgen.wrapper import SteeringEnv


class FakeEnv:
    """Two asynchronous environments; env 0 finishes during the first action."""
    device = "cpu"
    num_envs = 2
    single_observation_space = {"policy": SimpleNamespace(shape=(2,))}
    single_action_space = SimpleNamespace(shape=(9,))

    def __init__(self):
        self.unwrapped = self
        self.last_episode_success = torch.zeros(2, dtype=torch.bool)
        self.actions = []

    def get_success(self):
        return torch.zeros(2, dtype=torch.bool)

    def observations(self):
        pose = torch.eye(4).reshape(1, 1, 16).repeat(2, 1, 1)
        return {"policy": torch.ones(2, 2) * self.t, "vpl": {"eef_pose": pose}}

    def reset(self, **kwargs):
        self.t = 0
        return self.observations(), {}

    def step(self, actions):
        self.actions.append(actions.clone())
        self.t += 1
        done = torch.tensor([self.t == 1, self.t == 3])
        self.last_episode_success[done] = torch.tensor([True, False])[done]
        return self.observations(), torch.ones(2), done, torch.zeros_like(done), {}


class FakePrior:
    horizon = 4
    action_dim = 9

    def __call__(self, obs, noise):
        return noise


def test_chunk_stops_reward_and_actions_after_reset():
    base = FakeEnv()
    env = SteeringEnv(base, FakePrior(), action_horizon=4)
    env.reset()
    _, reward, done, info = env.step(torch.full((2, 36), 0.5))
    torch.testing.assert_close(reward, torch.tensor([1.0, 3.0]))
    assert done.tolist() == [True, True]
    assert info["episode_success"].tolist() == [True, False]
    # Subsequent controls hold the new episode's pose, not the old action chunk.
    torch.testing.assert_close(base.actions[1][0], torch.tensor([0., 0., 0., 1., 0., 0., 0., 1., 0.]))
    env.reset()
    assert not env._success.any()


def test_invalid_action_chunk_rejected():
    with pytest.raises(ValueError):
        SteeringEnv(FakeEnv(), FakePrior(), action_horizon=5)
    with pytest.raises(ValueError):
        SteeringEnv(FakeEnv(), FakePrior(), action_horizon=2, skip_steps=0)


def test_hold_preserves_gripper_angle_with_opposite_joint_signs():
    env = SteeringEnv(FakeEnv())
    env.reset()
    env.action_dim = 10
    env._observations["joint_pos"] = torch.tensor([[[0.] * 7 + [0.4, -0.4]]]).repeat(2, 1, 1)
    torch.testing.assert_close(env.hold_actions()[:, -1], torch.full((2,), 0.4))


def test_all_eight_task_definitions_are_packaged():
    files = sorted((DATA_DIR / "anytask").glob("*.json"))
    assert len(files) == len(ANYTASK_NAMES) == 8
    for file in files:
        task = json.loads(file.read_text())
        assert task["objects"] and len(task["tasks"]) == 1
        assert "check_success" in task["tasks"][0]


def test_runtime_has_no_training_repository_imports():
    root = Path(__file__).resolve().parents[1] / "expertgen"
    forbidden = ("visuomotor", "rai", "isaaclab_tasks", "isaaclab_rl")
    for file in root.rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            assert not any(name.split(".")[0] in forbidden for name in names), file


class TinyDecoder(torch.nn.Module):
    def forward(self, observations: dict[str, torch.Tensor], noise: torch.Tensor):
        return noise + observations["state"].unsqueeze(1)


def test_prior_loads_without_training_repo_and_validates_shapes(tmp_path):
    path = tmp_path / "prior.pt"
    module = torch.jit.script(TinyDecoder())
    metadata = {"format_version": 1, "horizon": 4, "action_dim": 3, "observation_shapes": {"state": [3]}}
    module.save(str(path), _extra_files={"metadata.json": json.dumps(metadata)})
    prior = DiffusionPrior(path)
    for batch in (1, 3):
        actual = prior({"state": torch.ones(batch, 3)}, torch.zeros(batch, 4, 3))
        assert actual.shape == (batch, 4, 3) and torch.all(actual == 1)
    with pytest.raises(ValueError, match="Expected noise"):
        prior({"state": torch.ones(1, 3)}, torch.zeros(1, 2, 3))
    with pytest.raises(ValueError, match="Observation state"):
        prior({"state": torch.ones(2, 3)}, torch.zeros(1, 4, 3))
