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

"""GRPO over joint physical-coordinate densities for each SDE transition."""

import torch


def flow_grpo_loss(
    current: torch.Tensor,
    old: torch.Tensor,
    reference: torch.Tensor,
    advantages: torch.Tensor,
    executed_mask: torch.Tensor,
    row_weights: torch.Tensor,
    clip: float = 0.2,
    beta: float = 0.01,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Reduce [B,C,K,D] densities to a clipped surrogate per denoising step.

    row_weights supply episode balancing independently of micro-batch slicing.
    Padding and unexecuted actions contribute neither probability nor gradient.
    """
    mask = executed_mask[:, :, None, None]
    current = current.masked_fill(~mask, 0).sum((1, 3))
    old = old.detach().masked_fill(~mask, 0).sum((1, 3))
    reference = reference.detach().masked_fill(~mask, 0).sum((1, 3))
    log_ratio = current - old
    ratio = log_ratio.exp()
    advantage = advantages.reshape(-1, 1)
    pg = -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    delta = reference - current
    kl = delta.clamp(max=60).exp() - 1 - delta
    weights = row_weights.reshape(-1)
    loss = ((pg + beta * kl).mean(-1) * weights).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Expected a finite SDE GRPO objective.")
    return loss, {
        "actor/policy_loss": (pg.mean(-1) * weights).mean().detach(),
        "actor/reference_kl": (kl.mean(-1) * weights).mean().detach(),
        "actor/ratio": ratio.detach().mean(),
        "actor/clip_fraction": ((ratio - 1).abs() > clip).float().mean().detach(),
        "actor/logp_drift": log_ratio.detach().abs().max(),
    }
