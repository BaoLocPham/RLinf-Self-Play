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

"""Direct SmolVLA policy backend with no RLinf runtime dependency."""

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from . import flow


class SmolVLABackend(nn.Module):
    """Own a LeRobot policy and its checkpoint-specific processor pipelines."""

    def __init__(
        self,
        policy: nn.Module,
        preprocessor: Any,
        postprocessor: Any,
        eta: float,
        env_preprocessor: Any,
    ):
        super().__init__()
        self.policy = policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.eta = eta
        self.env_preprocessor = env_preprocessor
        self.version = 0

    @classmethod
    def _from_checkpoint(cls, cfg: dict[str, Any]) -> "SmolVLABackend":
        """Strictly restore complete weights and saved normalization statistics."""
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.envs.configs import LiberoEnv
        from lerobot.envs.factory import make_env_pre_post_processors
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla import processor_smolvla  # noqa: F401
        from lerobot.policies.smolvla.modeling_smolvla import (
            SmolVLAPolicy as LeRobotSmolVLA,
        )

        path = str(cfg["model_path"])
        config = PreTrainedConfig.from_pretrained(path)
        config.device = "cpu"
        config.freeze_vision_encoder = True
        config.train_expert_only = True
        config.train_state_proj = True
        config.load_vlm_weights = True
        if cfg.get("vlm_model_path"):
            config.vlm_model_name = str(cfg["vlm_model_path"])
        contract = (
            config.n_obs_steps,
            config.chunk_size,
            config.n_action_steps,
            config.num_steps,
            config.action_feature.shape[0],
            config.adapt_to_pi_aloha,
        )
        if contract != (1, 50, 10, 10, 7, False):
            raise ValueError(
                f"Expected SmolVLA LIBERO contract (1,50,10,10,7,False), got {contract}."
            )
        initialization = cfg.get("initialization", "checkpoint")
        if initialization == "checkpoint":
            policy = LeRobotSmolVLA.from_pretrained(path, config=config, strict=True)
        elif initialization == "vlm_only":
            config.load_vlm_weights = True
            policy = LeRobotSmolVLA(config)
        else:
            raise ValueError(
                f"Expected initialization checkpoint or vlm_only, got {initialization}."
            )
        pre, post = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=path,
            preprocessor_overrides={
                "device_processor": {"device": "cpu"},
                "tokenizer_processor": {"tokenizer_name": config.vlm_model_name},
            },
        )
        env_pre, _ = make_env_pre_post_processors(
            env_cfg=LiberoEnv(), policy_cfg=config
        )
        return cls(policy, pre, post, float(cfg.get("sde_eta", 0.4)), env_pre)

    @property
    def device(self) -> torch.device:
        return next(self.policy.parameters()).device

    def prepare_batch(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Apply saved processors once and move model inputs to the policy device."""
        processed = self.preprocessor(batch)
        return {
            key: value.to(self.device)
            for key, value in processed.items()
            if torch.is_tensor(value)
        }

    def prepare_observation(self, env_obs: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Convert RLinf's oriented LIBERO images and state to LeRobot features."""
        state = env_obs["states"]
        if "robot_state" in env_obs:
            state = self.env_preprocessor(
                {"observation.robot_state": env_obs["robot_state"]}
            )["observation.state"]
        batch = {
            "observation.state": state,
            "task": list(env_obs["task_descriptions"]),
        }
        for source, target in (("main_images", "image"), ("wrist_images", "image2")):
            pixels = torch.as_tensor(env_obs[source])
            if pixels.ndim != 4 or pixels.shape[-1] != 3:
                raise ValueError(f"Expected {source} in [B,H,W,3], got {pixels.shape}.")
            batch[f"observation.images.{target}"] = (
                pixels.permute(0, 3, 1, 2).contiguous().float() / 255
            )
        return self.prepare_batch(batch)

    def forward(self, data: dict[str, Any]) -> torch.Tensor:
        """Compute the original supervised flow loss on an unprocessed batch."""
        loss, _ = self.policy(self.prepare_batch(data))
        return loss

    @classmethod
    def load(
        cls,
        checkpoint: str | Path,
        device: str = "cuda",
        *,
        vlm_model_path: str | None = None,
        initialization: str = "checkpoint",
        eta: float = 0.4,
    ) -> "SmolVLABackend":
        """Load complete weights/processors, or initialize a fresh action expert."""
        backend = cls._from_checkpoint(
            {
                "model_path": str(checkpoint),
                "vlm_model_path": vlm_model_path,
                "initialization": initialization,
                "sde_eta": eta,
            }
        )
        return backend.to(device).eval()

    def predict(
        self, observation: dict[str, Any], *, noise: torch.Tensor | None = None
    ) -> np.ndarray:
        """Generate [B,10,7] simulator actions with the original ODE sampler."""
        actions, _ = self.predict_action_batch(observation, noise=noise)
        return actions

    @torch.no_grad()
    def predict_action_batch(
        self, env_obs: dict[str, Any], mode: str = "eval", **kwargs: Any
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Return ten simulator actions and tensor-only SDE replay inputs."""
        self.policy.eval()
        batch = self.prepare_observation(env_obs)
        if mode == "train":
            with torch.autocast(
                self.device.type,
                dtype=torch.bfloat16,
                enabled=self.device.type != "cpu",
            ):
                states, densities = flow.sample(self.policy, batch, self.eta)
            normalized = states[:, -1, :, :7]
            # The leading chunk dimension is required by EnvTransition's mask.
            old = densities[:, :, :10, :7].permute(0, 2, 1, 3).contiguous()
            inputs = {"batch": batch, "chains": states.detach()}
            if "task_ids" in env_obs:
                inputs.update(
                    {
                        key: env_obs[key].to(self.device)
                        for key in (
                            "task_ids",
                            "initial_state_indices",
                            "task_manifest_digest",
                        )
                    }
                )
        else:
            normalized = self.policy.predict_action_chunk(
                batch, noise=kwargs.get("noise")
            )
            old, inputs = None, {}
        actions = torch.stack(
            [self.postprocessor(normalized[:, index]) for index in range(10)], 1
        )
        return actions.cpu().numpy().astype(np.float32), {
            "prev_logprobs": old,
            "prev_values": None,
            "forward_inputs": inputs,
        }

    def score(
        self,
        forward_inputs: dict[str, Any],
        *,
        reference_model: nn.Module | None = None,
    ) -> torch.Tensor:
        """Replay [B,K+1,50,32] chains and mask unexecuted action positions."""
        # eval disables dropout; autograd remains enabled through state_proj.
        self.policy.eval()
        density = flow.replay(
            self.policy,
            forward_inputs["batch"],
            forward_inputs["chains"],
            self.eta,
            model=reference_model,
        )
        logprobs = density[:, :, :10, :7].permute(0, 2, 1, 3).contiguous()
        if "executed_mask" in forward_inputs:
            logprobs = logprobs.masked_fill(
                ~forward_inputs["executed_mask"][:, :, None, None], 0
            )
        return logprobs.float()

    def save_pretrained(self, path: str | Path) -> None:
        """Export a checkpoint consumable by the original LeRobot evaluator."""
        path = Path(path)
        self.policy.save_pretrained(path)
        self.preprocessor.save_pretrained(
            path, config_filename="policy_preprocessor.json"
        )
        self.postprocessor.save_pretrained(
            path, config_filename="policy_postprocessor.json"
        )
