# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Numerical contracts and trainer behavior without simulator/model assets."""

import copy
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from smolvla_backend import GRPOTrainer, LiberoTask, SmolVLABackend
from smolvla_backend.flow import log_density, sample, transition
from smolvla_backend.libero import (
    Episode,
    RolloutChunk,
    RolloutGroup,
    assert_same_scene,
    load_tasks,
)
from smolvla_backend.loss import flow_grpo_loss
from torch import nn


class TinyVendorVLM(nn.Module):
    """Small external policy fixture with the LeRobot prefix-cache contract."""

    def __init__(self):
        super().__init__()
        self.vlm = nn.Linear(32, 32).requires_grad_(False)

    def forward(self, inputs_embeds, **kwargs):
        return None, self.vlm(inputs_embeds[0])


class TinyVendorFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.vlm_with_expert = TinyVendorVLM()
        self.state_proj = nn.Linear(8, 32)
        self.action_out_proj = nn.Linear(32, 32)

    def embed_prefix(self, images, masks, tokens, language_mask, state):
        values = self.state_proj(state)[:, None]
        mask = torch.ones(values.shape[:2], dtype=torch.bool)
        return values, mask, mask

    def sample_noise(self, shape, device):
        return torch.randn(shape, device=device)

    def denoise_step(self, x_t, past_key_values, **kwargs):
        return self.action_out_proj(x_t + past_key_values)


class TinyVendorPolicy(nn.Module):
    """A real small flow model standing in for the optional external LeRobot SDK."""

    def __init__(self):
        super().__init__()
        self.model = TinyVendorFlow()
        self.config = SimpleNamespace(num_steps=2, chunk_size=50, max_action_dim=32)

    def _prepare_batch(self, batch):
        return batch

    def prepare_images(self, batch):
        return [], []

    def prepare_state(self, batch):
        return batch["observation.state"]


def backend():
    torch.manual_seed(10)
    return SmolVLABackend(TinyVendorPolicy(), None, None, 0.4, None)


def chunk(model, executed=3):
    batch = {
        "observation.state": torch.ones(1, 8),
        "observation.language.tokens": torch.ones(1, 2),
        "observation.language.attention_mask": torch.ones(1, 2, dtype=torch.bool),
    }
    states, density = sample(model.policy, batch, 0.4)
    return RolloutChunk(
        {"batch": batch, "chains": states},
        density[:, :, :10, :7].permute(0, 2, 1, 3),
        executed,
        model.version,
    )


def group(model, successes=(True, False)):
    task = LiberoTask("libero_spatial", 0)
    return RolloutGroup(
        task,
        "scene",
        [
            Episode(task, success, 3, index, [chunk(model)])
            for index, success in enumerate(successes)
        ],
    )


def test_import_does_not_load_rlinf_ray_or_lerobot():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import smolvla_backend,sys; assert not {'rlinf','ray','lerobot'} & sys.modules.keys()",
        ],
        check=True,
    )


def test_reverse_sde_density_derivative():
    x = torch.tensor([0.2, -0.7])
    velocity = torch.tensor([0.5, -0.3], requires_grad=True)
    mean, std = transition(x, velocity, 0.6, 0.1, 0.4)
    score = -(x + 0.4 * velocity) / 0.6
    torch.testing.assert_close(mean, x - 0.1 * (velocity - 0.5 * 0.4**2 * 0.6 * score))
    assert std**2 == pytest.approx(0.4**2 * 0.6 * 0.1)
    sample_value = torch.tensor([0.1, -0.5])
    derivative = torch.autograd.grad(
        log_density(sample_value, mean, std).sum(), velocity
    )[0]
    epsilon = 1e-4
    plus = log_density(
        sample_value, transition(x, velocity.detach() + epsilon, 0.6, 0.1, 0.4)[0], std
    ).sum()
    minus = log_density(
        sample_value, transition(x, velocity.detach() - epsilon, 0.6, 0.1, 0.4)[0], std
    ).sum()
    assert derivative.sum().item() == pytest.approx(
        ((plus - minus) / (2 * epsilon)).item(), rel=0.003
    )


@pytest.mark.parametrize("time,dt,eta", [(0, 0.1, 0.4), (0.2, 0.3, 0.4), (1, 0.1, 0)])
def test_invalid_sde_parameters(time, dt, eta):
    with pytest.raises(ValueError, match="Expected"):
        transition(torch.zeros(1), torch.zeros(1), time, dt, eta)


def test_density_masks_and_separate_denoising_ratios():
    current = torch.zeros(1, 3, 2, 7, requires_grad=True)
    old = torch.zeros_like(current)
    mask = torch.tensor([[True, True, False]])
    loss, metrics = flow_grpo_loss(
        current, old, old, torch.tensor([0.5]), mask, torch.ones(1)
    )
    assert loss.item() == pytest.approx(-0.5)
    assert metrics["actor/ratio"].item() == 1
    loss.backward()
    assert current.grad[:, :2].abs().sum() > 0
    assert current.grad[:, 2].count_nonzero() == 0
    changed = old.clone()
    changed[:, 2] = 100
    same, _ = flow_grpo_loss(
        current, changed, old, torch.tensor([0.5]), mask, torch.ones(1)
    )
    torch.testing.assert_close(loss, same)
    perturbation = torch.zeros_like(current)
    perturbation[:, 0, 0, 0], perturbation[:, 0, 1, 0] = 0.3, -0.3
    altered, _ = flow_grpo_loss(
        current + perturbation, old, old, torch.tensor([0.5]), mask, torch.ones(1)
    )
    assert not torch.isclose(altered, loss)


def test_replay_updates_state_projector_and_preserves_reference():
    model = backend()
    trainer = GRPOTrainer(model)
    reference = {
        key: value.clone() for key, value in trainer.reference.state_dict().items()
    }
    before = model.policy.model.state_proj.weight.clone()
    result = trainer.update([group(model)])
    assert result["max_logp_drift"] == 0
    assert result["updates"] == 1
    assert model.version == 1
    assert not torch.equal(before, model.policy.model.state_proj.weight)
    for key, value in trainer.reference.state_dict().items():
        torch.testing.assert_close(value, reference[key], atol=0, rtol=0)


def test_uniform_reward_group_skips_optimizer_and_counts_rollouts():
    model = backend()
    trainer = GRPOTrainer(model)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    result = trainer.update([group(model, (False, False))])
    assert result["zero_learning_signal"] == 1
    assert (trainer.groups, trainer.episodes, trainer.updates, model.version) == (
        1,
        2,
        0,
        0,
    )
    assert not trainer.optimizer.state
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], atol=0, rtol=0)


def test_host_supplied_rewards_override_binary_success():
    model = backend()
    trainer = GRPOTrainer(model)
    collected = group(model, (False, False))
    collected.episodes[0].reward = 0.75
    collected.episodes[1].reward = -0.25
    result = trainer.update([collected])
    assert result["updates"] == 1
    assert result["zero_learning_signal"] == 0


def test_invalid_rewards_and_cross_task_groups_rejected():
    model = backend()
    trainer = GRPOTrainer(model)
    collected = group(model)
    collected.episodes[0].reward = float("nan")
    with pytest.raises(ValueError, match="finite"):
        trainer.update([collected])
    collected.episodes[0].reward = None
    collected.episodes[0].task = LiberoTask("libero_object", 1)
    with pytest.raises(ValueError, match="same task/start"):
        trainer.update([collected])


def test_stale_or_drifted_replay_rejected_before_update():
    model = backend()
    trainer = GRPOTrainer(model)
    collected = group(model)
    collected.episodes[0].chunks[0].policy_version += 1
    with pytest.raises(ValueError, match="policy version"):
        trainer.update([collected])
    collected.episodes[0].chunks[0].policy_version = 0
    collected.episodes[0].chunks[0].old_logprobs += 1
    with pytest.raises(RuntimeError, match="density drift"):
        trainer.update([collected])
    assert (trainer.groups, trainer.episodes, trainer.updates, model.version) == (
        0,
        0,
        0,
        0,
    )


def test_episode_balancing_is_independent_of_chunk_count():
    first = backend()
    second = copy.deepcopy(first)
    collected = group(first)
    repeated = copy.deepcopy(collected)
    repeated.episodes[0].chunks *= 3
    GRPOTrainer(first).update([collected])
    GRPOTrainer(second).update([repeated])
    for p, q in zip(first.parameters(), second.parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=1e-7, rtol=1e-6)


def test_task_manifest_has_complete_source_identity(tmp_path):
    path = tmp_path / "tasks.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "tasks": [
                    {"suite": "libero_spatial", "task_id": 1, "initial_state_index": 2}
                ],
            }
        )
    )
    tasks = load_tasks(path)
    assert tasks[0].task_id == 1
    assert tasks[0].source_id.startswith("manifest:")
    assert len(tasks[0].source_id) == 73


@pytest.mark.parametrize("task_id,state_id", [(10, 0), (0, 50), (-1, 0), (True, 0)])
def test_invalid_task_states_rejected(task_id, state_id):
    with pytest.raises(ValueError):
        LiberoTask("libero_spatial", task_id, state_id)


def test_group_scene_verification():
    observation = {
        "pixels": np.zeros((20, 20, 3), dtype=np.uint8),
        "state": np.zeros(8),
    }
    assert_same_scene(observation, observation)
    with pytest.raises(RuntimeError, match="differs"):
        assert_same_scene(observation, {**observation, "state": np.ones(8)})


def test_processor_identity_changes_when_normalization_changes(tmp_path):
    from smolvla_backend.checkpoint import processor_digest

    (tmp_path / "config.json").write_text('{"type":"smolvla"}')
    statistics = tmp_path / "policy_preprocessor_normalizer.safetensors"
    statistics.write_bytes(b"first normalization")
    first = processor_digest(tmp_path)
    statistics.write_bytes(b"second normalization")
    assert processor_digest(tmp_path) != first
