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

"""Reverse-time SDE sampling and replay for the SmolVLA flow expert.

The masked transition-density surrogate follows SmolVLA-reproduce and
FlowVLA-RL (https://github.com/BlackMirean/FlowVLA-RL, MIT).
It is not a marginal likelihood for the executed final action.
"""

import math
from typing import Any

import torch


def transition(
    x: torch.Tensor, velocity: torch.Tensor, time: float, dt: float, eta: float
) -> tuple[torch.Tensor, float]:
    """Return the reverse SDE Gaussian mean and standard deviation."""
    if not (0 < time <= 1 and 0 < dt <= time + 1e-7 and eta > 0):
        raise ValueError("Expected 0 < dt <= time <= 1 and eta > 0.")
    x, velocity = x.float(), velocity.float()
    mean = x - dt * (velocity + 0.5 * eta**2 * (x + (1 - time) * velocity))
    return mean, eta * math.sqrt(time * dt)


def log_density(sample: torch.Tensor, mean: torch.Tensor, std: float) -> torch.Tensor:
    """Return FP32 elementwise Gaussian transition log densities."""
    return -0.5 * (
        ((sample.detach().float() - mean.float()) / std) ** 2
        + 2 * math.log(std)
        + math.log(2 * math.pi)
    )


def prefix(
    policy: Any, batch: dict[str, torch.Tensor], model: Any = None
) -> tuple[torch.Tensor, Any]:
    """Encode observations without detaching the trainable state projector."""
    batch = policy._prepare_batch(dict(batch))
    images, masks = policy.prepare_images(batch)
    model = policy.model if model is None else model
    embeddings, padding, attention = model.embed_prefix(
        images,
        masks,
        batch["observation.language.tokens"],
        batch["observation.language.attention_mask"],
        state=policy.prepare_state(batch),
    )
    cumulative = attention.cumsum(1)
    attention = (cumulative[:, None, :] <= cumulative[:, :, None]) & (
        padding[:, None, :] & padding[:, :, None]
    )
    _, cache = model.vlm_with_expert.forward(
        attention_mask=attention,
        position_ids=padding.cumsum(1) - 1,
        past_key_values=None,
        inputs_embeds=[embeddings, None],
        use_cache=True,
        fill_kv_cache=True,
    )
    return padding, cache


@torch.no_grad()
def sample(
    policy: Any, batch: dict[str, torch.Tensor], eta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return full padded chains [B,K+1,H,D] and densities [B,K,H,D]."""
    padding, cache = prefix(policy, batch)
    cfg, model = policy.config, policy.model
    device = padding.device
    x = model.sample_noise(
        (padding.shape[0], cfg.chunk_size, cfg.max_action_dim), device
    ).float()
    states, densities = [x], []
    for index in range(cfg.num_steps):
        time, dt = 1 - index / cfg.num_steps, 1 / cfg.num_steps
        velocity = model.denoise_step(
            x_t=x,
            prefix_pad_masks=padding,
            past_key_values=cache,
            timestep=torch.full((x.shape[0],), time, device=device),
        )
        mean, std = transition(x, velocity, time, dt, eta)
        x = mean + std * torch.randn_like(mean)
        densities.append(log_density(x, mean, std))
        states.append(x)
    return torch.stack(states, 1), torch.stack(densities, 1)


def replay(
    policy: Any,
    batch: dict[str, torch.Tensor],
    states: torch.Tensor,
    eta: float,
    model: Any = None,
) -> torch.Tensor:
    """Rescore fixed sampled transitions, retaining the denoising-step axis."""
    model = policy.model if model is None else model
    padding, cache = prefix(policy, batch, model)
    steps = policy.config.num_steps
    densities = []
    for index in range(steps):
        time, dt = 1 - index / steps, 1 / steps
        velocity = model.denoise_step(
            x_t=states[:, index],
            prefix_pad_masks=padding,
            past_key_values=cache,
            timestep=torch.full((states.shape[0],), time, device=states.device),
        )
        mean, std = transition(states[:, index], velocity, time, dt, eta)
        densities.append(log_density(states[:, index + 1], mean, std))
    return torch.stack(densities, 1)
