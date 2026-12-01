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

"""Local SFT and episode-balanced GRPO updates, independent of a runner."""

import copy
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .backend import SmolVLABackend
from .checkpoint import load_training_state, save_training_state
from .loss import flow_grpo_loss


def move(value: Any, device: torch.device | str) -> Any:
    """Move a tensor tree without retaining rollout autograd graphs."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, dict):
        return {key: move(item, device) for key, item in value.items()}
    return value


def rng_state() -> dict[str, Any]:
    """Capture policy/data RNGs for training checkpoint recovery."""
    state = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict[str, Any]) -> None:
    """Restore RNGs after rebuilding model, optimizer, and data iterator."""
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


@dataclass(frozen=True)
class GRPOConfig:
    """Fixed SDE-GRPO settings; group rewards are centered without std scaling."""

    lr: float = 1e-6
    clip: float = 0.2
    beta: float = 0.01
    eta: float = 0.4
    max_grad_norm: float = 1.0
    max_logp_drift: float = 0.05

    def __post_init__(self) -> None:
        if self.lr <= 0 or not 0 < self.clip < 1 or self.beta < 0 or self.eta <= 0:
            raise ValueError("GRPO requires lr>0, 0<clip<1, beta>=0, eta>0.")
        if self.max_grad_norm <= 0 or self.max_logp_drift <= 0:
            raise ValueError("GRPO gradient and log-density limits must be positive.")


class GRPOTrainer:
    """Own an optimizer and frozen initial reference; accept caller-owned groups."""

    def __init__(self, backend: SmolVLABackend, config: GRPOConfig = GRPOConfig()):
        if backend.eta != config.eta:
            raise ValueError("Backend sampling eta must match GRPOConfig.eta.")
        self.backend, self.config = backend, config
        model = backend.policy.model
        vlm = model.vlm_with_expert.vlm
        if any(parameter.requires_grad for parameter in vlm.parameters()):
            raise ValueError("GRPO requires a frozen vision/language backbone.")
        # Share only immutable VLM tensors; retain original expert and state_proj.
        self.reference = (
            copy.deepcopy(model, {id(vlm): vlm}).requires_grad_(False).eval()
        )
        self.optimizer = torch.optim.AdamW(
            [p for p in backend.parameters() if p.requires_grad], lr=config.lr
        )
        self.updates, self.episodes, self.groups = 0, 0, 0

    def update(self, groups: list[Any]) -> dict[str, float]:
        """Apply one on-policy update; count and skip batches with uniform rewards."""
        if not groups or any(len(group.episodes) < 2 for group in groups):
            raise ValueError(
                "GRPO requires nonempty groups with at least two episodes."
            )
        episodes = [episode for group in groups for episode in group.episodes]
        if any(not episode.chunks for episode in episodes):
            raise ValueError(
                "Every training episode must contain executed action chunks."
            )
        if any(
            chunk.policy_version != self.backend.version
            for episode in episodes
            for chunk in episode.chunks
        ):
            raise ValueError(
                "Collected trajectories belong to a different policy version."
            )
        advantages = []
        for group in groups:
            if any(episode.task != group.task for episode in group.episodes):
                raise ValueError(
                    "A GRPO group must contain episodes of the same task/start."
                )
            rewards = [
                float(episode.success)
                if episode.reward is None
                else float(episode.reward)
                for episode in group.episodes
            ]
            if not np.isfinite(rewards).all():
                raise ValueError("GRPO episode rewards must be finite.")
            mean = sum(rewards) / len(rewards)
            advantages.extend(reward - mean for reward in rewards)
        if not any(advantages):
            self.episodes += len(episodes)
            self.groups += len(groups)
            return {
                "updates": float(self.updates),
                "episodes": float(self.episodes),
                "zero_learning_signal": 1.0,
            }
        self.backend.eval()
        self.reference.eval()
        self.optimizer.zero_grad(set_to_none=True)
        totals = {
            "loss": 0.0,
            "pg": 0.0,
            "kl": 0.0,
            "ratio": 0.0,
            "clip_fraction": 0.0,
            "max_logp_drift": 0.0,
        }
        try:
            for episode, advantage in zip(episodes, advantages, strict=True):
                for chunk in episode.chunks:
                    if not 1 <= chunk.executed <= 10:
                        raise ValueError(
                            f"Expected 1..10 executed actions, got {chunk.executed}."
                        )
                    inputs = move(chunk.inputs, self.backend.device)
                    mask = (
                        torch.arange(10, device=self.backend.device)[None]
                        < chunk.executed
                    )
                    inputs["executed_mask"] = mask
                    old = chunk.old_logprobs.to(self.backend.device)
                    with torch.autocast(
                        self.backend.device.type,
                        dtype=torch.bfloat16,
                        enabled=self.backend.device.type == "cuda",
                    ):
                        with torch.no_grad():
                            reference = self.backend.score(
                                inputs, reference_model=self.reference
                            )
                        current = self.backend.score(inputs)
                    drift = (
                        (current.detach() - old)
                        .masked_fill(~mask[:, :, None, None], 0)
                        .sum((1, 3))
                        .abs()
                        .max()
                        .item()
                    )
                    if drift > self.config.max_logp_drift:
                        raise RuntimeError(
                            f"On-policy density drift {drift} exceeds {self.config.max_logp_drift}."
                        )
                    loss, metrics = flow_grpo_loss(
                        current,
                        old,
                        reference,
                        torch.tensor([advantage], device=self.backend.device),
                        mask,
                        torch.ones(1, device=self.backend.device),
                        self.config.clip,
                        self.config.beta,
                    )
                    weight = 1 / (len(episodes) * len(episode.chunks))
                    (loss * weight).backward()
                    for target, source in (
                        ("pg", "actor/policy_loss"),
                        ("kl", "actor/reference_kl"),
                        ("ratio", "actor/ratio"),
                        ("clip_fraction", "actor/clip_fraction"),
                    ):
                        totals[target] += metrics[source].item() * weight
                    totals["loss"] += loss.item() * weight
                    totals["max_logp_drift"] = max(totals["max_logp_drift"], drift)
            norm = torch.nn.utils.clip_grad_norm_(
                [p for p in self.backend.parameters() if p.requires_grad],
                self.config.max_grad_norm,
                error_if_nonfinite=True,
            )
            self.optimizer.step()
        except Exception:
            self.optimizer.zero_grad(set_to_none=True)
            raise
        self.optimizer.zero_grad(set_to_none=True)
        self.backend.version += 1
        self.updates += 1
        self.episodes += len(episodes)
        self.groups += len(groups)
        return {
            **totals,
            "grad_norm": float(norm),
            "updates": float(self.updates),
            "episodes": float(self.episodes),
            "zero_learning_signal": 0.0,
        }

    def save(
        self, path: str | Path, *, experiment: dict[str, Any] | None = None
    ) -> None:
        """Save policy, reference, optimizer, counters, RNGs and optional experiment metadata."""
        reference = {
            key: value.cpu()
            for key, value in self.reference.state_dict().items()
            if not key.startswith("vlm_with_expert.vlm.")
        }
        save_training_state(
            self.backend,
            path,
            {
                "kind": "grpo",
                "config": asdict(self.config),
                "optimizer": self.optimizer.state_dict(),
                "reference": reference,
                "updates": self.updates,
                "episodes": self.episodes,
                "groups": self.groups,
                "rng": rng_state(),
            },
            experiment=experiment,
        )

    @classmethod
    def restore(cls, path: str | Path, device: str = "cuda") -> "GRPOTrainer":
        """Restore the original reference even after training checkpoint reload."""
        state = load_training_state(path, "grpo")
        backend = SmolVLABackend.load(
            Path(path) / "pretrained_model", device, eta=state["config"]["eta"]
        )
        trainer = cls(backend, GRPOConfig(**state["config"]))
        expected = {
            key
            for key in trainer.reference.state_dict()
            if not key.startswith("vlm_with_expert.vlm.")
        }
        if set(state["reference"]) != expected:
            raise ValueError(
                "Checkpoint does not contain a complete original expert reference."
            )
        trainer.reference.load_state_dict(state["reference"], strict=False)
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.updates, trainer.episodes, trainer.groups = (
            state["updates"],
            state["episodes"],
            state["groups"],
        )
        backend.version = state["policy_version"]
        restore_rng(state["rng"])
        return trainer


class SFTTrainer:
    """Use LeRobot's original optimizer and cosine schedule in a caller's loop."""

    def __init__(self, backend: SmolVLABackend, total_steps: int = 100000):
        if total_steps <= 0:
            raise ValueError("SFT total_steps must be positive.")
        self.backend, self.total_steps, self.steps = backend, total_steps, 0
        self.optimizer = backend.policy.config.get_optimizer_preset().build(
            backend.policy.get_optim_params()
        )
        self.scheduler = backend.policy.config.get_scheduler_preset().build(
            self.optimizer, num_training_steps=total_steps
        )

    def step(self, batch: dict[str, Any]) -> dict[str, float]:
        """Apply one supervised update to a raw collated demonstration batch."""
        self.backend.train()
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            self.backend.device.type,
            dtype=torch.bfloat16,
            enabled=self.backend.device.type == "cuda",
        ):
            loss = self.backend(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("Expected a finite supervised flow loss.")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.backend.parameters(),
            self.backend.policy.config.optimizer_grad_clip_norm,
            error_if_nonfinite=True,
        )
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.steps += 1
        self.backend.version += 1
        return {
            "loss": loss.item(),
            "grad_norm": float(norm),
            "lr": self.optimizer.param_groups[0]["lr"],
            "steps": float(self.steps),
        }

    def save(
        self,
        path: str | Path,
        *,
        data_loader: Any = None,
        experiment: dict[str, Any] | None = None,
    ) -> None:
        """Save optimizer, scheduler, RNGs, and optional data order and experiment metadata."""
        save_training_state(
            self.backend,
            path,
            {
                "kind": "sft",
                "total_steps": self.total_steps,
                "steps": self.steps,
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "data_loader": data_loader.state_dict()
                if data_loader is not None
                else None,
                "rng": rng_state(),
            },
            experiment=experiment,
        )

    @classmethod
    def restore(
        cls, path: str | Path, device: str = "cuda", *, data_loader: Any = None
    ) -> "SFTTrainer":
        """Restore data order before restoring the next policy RNG state."""
        state = load_training_state(path, "sft")
        if state["data_loader"] is not None and data_loader is None:
            raise ValueError(
                "SFT checkpoint contains data order; pass the matching StatefulDataLoader."
            )
        trainer = cls(
            SmolVLABackend.load(Path(path) / "pretrained_model", device),
            state["total_steps"],
        )
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.scheduler.load_state_dict(state["scheduler"])
        trainer.steps = state["steps"]
        trainer.backend.version = state["policy_version"]
        if data_loader is not None and state["data_loader"] is not None:
            data_loader.load_state_dict(state["data_loader"])
        restore_rng(state["rng"])
        return trainer
