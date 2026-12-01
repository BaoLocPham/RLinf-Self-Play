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

"""Validate real SmolVLA preprocessing, inference, SFT and SDE replay."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from .backend import SmolVLABackend
from .loss import flow_grpo_loss

logger = logging.getLogger(__name__)


def main() -> None:
    """Run checks on real model weights and LIBERO rendered observations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dataset")
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--training-recovery", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    model = SmolVLABackend.load(args.checkpoint, args.device)
    report = {
        "device": args.device,
        "torch": torch.__version__,
        "checkpoint": args.checkpoint,
    }
    from lerobot.envs.configs import LiberoEnv as LiberoConfig
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.envs.libero import LiberoEnv
    from lerobot.envs.utils import preprocess_observation
    from libero.libero import benchmark

    env = LiberoEnv(
        task_suite=benchmark.get_benchmark_dict()[args.suite](),
        task_id=0,
        task_suite_name=args.suite,
        episode_length=220,
        obs_type="pixels_agent_pos",
        observation_height=256,
        observation_width=256,
        init_states=True,
        n_envs=1,
        control_mode="relative",
        num_steps_wait=10,
    )
    try:
        observation, _ = env.reset(seed=0)
        raw = env._env.env._get_observations(force_update=True)
        # Both adapters must consume the same rendered frame.
        observation = env._format_raw_obs(raw)
        native_obs = {
            "main_images": torch.from_numpy(raw["agentview_image"][::-1, ::-1].copy())[
                None
            ],
            "wrist_images": torch.from_numpy(
                raw["robot0_eye_in_hand_image"][::-1, ::-1].copy()
            )[None],
            "states": torch.zeros(1, 8),
            "task_descriptions": [env.task_description],
            "robot_state": {
                "eef": {
                    "pos": torch.tensor(raw["robot0_eef_pos"], dtype=torch.float32)[
                        None
                    ],
                    "quat": torch.tensor(raw["robot0_eef_quat"], dtype=torch.float32)[
                        None
                    ],
                },
                "gripper": {
                    "qpos": torch.tensor(
                        raw["robot0_gripper_qpos"], dtype=torch.float32
                    )[None]
                },
            },
        }

        def batched(value):
            if isinstance(value, dict):
                return {key: batched(item) for key, item in value.items()}
            return np.asarray(value)[None].copy()

        env_pre, _ = make_env_pre_post_processors(
            env_cfg=LiberoConfig(), policy_cfg=model.policy.config
        )
        original = preprocess_observation(batched(observation))
        original["task"] = [env.task_description]
        expected_batch = model.prepare_batch(env_pre(original))
        actual_batch = model.prepare_observation(native_obs)
        for key in expected_batch:
            torch.testing.assert_close(
                actual_batch[key], expected_batch[key], atol=0, rtol=0
            )
        report["preprocessing_parity"] = True
        torch.manual_seed(7)
        noise = torch.randn((1, 50, 32), device=args.device)
        expected = model.policy.predict_action_chunk(expected_batch, noise=noise)
        repeated = model.policy.predict_action_chunk(expected_batch, noise=noise)
        torch.testing.assert_close(expected, repeated, atol=0, rtol=0)
        fresh_batch = model.prepare_observation(native_obs)
        for key in expected_batch:
            torch.testing.assert_close(
                fresh_batch[key],
                expected_batch[key],
                atol=0,
                rtol=0,
                msg=lambda message: f"Repeated preprocessing changed {key}: {message}",
            )
        expected = torch.stack(
            [model.postprocessor(expected[:, index]) for index in range(10)], 1
        )
        actions, _ = model.predict_action_batch(native_obs, noise=noise)
        np.testing.assert_allclose(
            actions, expected.cpu().numpy(), atol=1e-6, rtol=1e-6
        )
        report["ode_action_parity"] = True
        for action in actions[0]:
            env.step(action)
        report["simulator_actions"] = 10

        torch.manual_seed(12)
        _, rollout = model.predict_action_batch(native_obs, mode="train")
        inputs = rollout["forward_inputs"]
        inputs["executed_mask"] = torch.ones(
            (1, 10), dtype=torch.bool, device=args.device
        )
        with torch.autocast(
            args.device, dtype=torch.bfloat16, enabled=args.device != "cpu"
        ):
            current = model.score(inputs)
        old = rollout["prev_logprobs"]
        drift = (current.detach() - old).sum((1, 3)).abs().max().item()
        if drift > 0.05:
            raise RuntimeError(f"SDE rollout/replay drift {drift} exceeds 0.05.")
        report["sde_logp_drift"] = drift
        loss, _ = flow_grpo_loss(
            current,
            old,
            old,
            torch.tensor([0.5], device=args.device),
            inputs["executed_mask"],
            torch.ones(1, device=args.device),
        )
        loss.backward()
        grad = model.policy.model.state_proj.weight.grad
        if (
            grad is None
            or not bool(grad.isfinite().all())
            or not bool(grad.abs().sum() > 0)
        ):
            raise RuntimeError(
                "Expected a finite nonzero state projector gradient from SDE replay."
            )
        report["rl_state_projector_gradient"] = grad.norm().item()
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-6
        )
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        report["rl_optimizer_update"] = True
        if args.dataset:
            from .data import make_sft_loader

            loader = make_sft_loader(args.dataset, batch_size=1, num_workers=0)
            data = next(iter(loader))
            model.train()
            with torch.autocast(
                args.device, dtype=torch.bfloat16, enabled=args.device != "cpu"
            ):
                sft_loss = model(data)
            sft_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 10.0, error_if_nonfinite=True
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            report["real_data_sft_loss"] = sft_loss.item()
        model.save_pretrained(output / "pretrained_model")
        restored = SmolVLABackend.load(output / "pretrained_model", "cpu")
        for key, value in model.state_dict().items():
            torch.testing.assert_close(
                value.cpu(), restored.state_dict()[key].cpu(), atol=0, rtol=0
            )
        report["strict_export_reload"] = True
        del restored, optimizer
        if args.training_recovery:
            if not args.dataset:
                raise ValueError("--training-recovery requires --dataset.")
            from .data import make_sft_loader
            from .training import SFTTrainer

            loader = make_sft_loader(args.dataset, batch_size=1, num_workers=0)
            iterator = iter(loader)
            trainer = SFTTrainer(model)
            trainer.step(next(iterator))
            trainer.save(output / "sft-step1", data_loader=loader)
            expected_batch = next(iterator)
            expected_metrics = trainer.step(expected_batch)
            expected_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            del trainer, model
            loader = make_sft_loader(args.dataset, batch_size=1, num_workers=0)
            recovered = SFTTrainer.restore(
                output / "sft-step1", args.device, data_loader=loader
            )
            recovered_batch = next(iter(loader))
            for key in ("index", "action", "observation.state"):
                torch.testing.assert_close(
                    expected_batch[key], recovered_batch[key], atol=0, rtol=0
                )
            actual_metrics = recovered.step(recovered_batch)
            if actual_metrics != expected_metrics:
                raise RuntimeError(
                    f"SFT resume metrics differ: {actual_metrics} versus {expected_metrics}."
                )
            for key, value in recovered.backend.state_dict().items():
                torch.testing.assert_close(
                    value.cpu(), expected_state[key], atol=0, rtol=0
                )
            report["sft_data_optimizer_rng_recovery"] = True
            report["sft_recovered_step"] = recovered.steps
        report["passed"] = True
        (output / "validation.json").write_text(json.dumps(report, indent=2))
        logger.info("SmolVLA validation passed: %s", report)
    finally:
        (output / "validation.json").write_text(json.dumps(report, indent=2))
        env.close()


if __name__ == "__main__":
    main()
