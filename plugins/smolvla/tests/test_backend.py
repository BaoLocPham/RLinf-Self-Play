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
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from smolvla_backend import (
    GRPOTrainer,
    LiberoRuntime,
    LiberoTask,
    SmolVLABackend,
    cli,
    training,
)
from smolvla_backend.flow import log_density, sample, transition
from smolvla_backend.libero import (
    DRAWER_JOINT,
    DrawerEdit,
    Episode,
    PreparedModelMismatch,
    RolloutChunk,
    RolloutGroup,
    assert_same_scene,
    load_tasks,
)
from smolvla_backend.loss import flow_grpo_loss
from torch import nn
from torchdata.stateful_dataloader import StatefulDataLoader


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
        self.config = SimpleNamespace(
            num_steps=2,
            chunk_size=50,
            max_action_dim=32,
            optimizer_grad_clip_norm=1.0,
            get_optimizer_preset=lambda: SimpleNamespace(
                build=lambda params: torch.optim.SGD(params, lr=0.01, momentum=0.9)
            ),
            get_scheduler_preset=lambda: SimpleNamespace(
                build=lambda optimizer, num_training_steps: (
                    torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, num_training_steps
                    )
                )
            ),
        )

    def get_optim_params(self):
        return self.parameters()

    def forward(self, batch):
        return self.model.state_proj(batch["observation.state"]).square().mean(), {}

    def save_pretrained(self, path):
        path.mkdir()
        torch.save(self.state_dict(), path / "model.safetensors")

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


def group(model, successes=(True, False), task=LiberoTask("libero_spatial", 0)):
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


def test_generated_start_requires_valid_offset_and_destination(tmp_path):
    task = LiberoTask("libero_object", 0)
    with LiberoRuntime() as runtime:
        with pytest.raises(ValueError, match="NPZ destination"):
            runtime.prepare_start(task, tmp_path / "invalid.json")
        with pytest.raises(ValueError, match="finite XY offset"):
            runtime.prepare_start(task, tmp_path / "start.npz", offset_xy=(np.nan, 0.0))
        with pytest.raises(ValueError, match="requires a movable object"):
            runtime.prepare_start(task, tmp_path / "start.npz", offset_xy=(0.02, 0.0))


@pytest.mark.parametrize("extension", [-0.01, float("nan"), float("inf"), True, "0.08"])
def test_drawer_edit_rejects_malformed_extension(tmp_path, extension):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        DrawerEdit(tmp_path / "drawer.npz", DRAWER_JOINT, extension)


def test_drawer_edit_restricts_joint_and_base_task(tmp_path):
    path = tmp_path / "child.npz"
    with pytest.raises(ValueError, match=DRAWER_JOINT):
        DrawerEdit(path, "wooden_cabinet_1_middle_level", 0.08)
    with pytest.raises(ValueError, match="NPZ destination"):
        DrawerEdit(path.with_suffix(".json"), DRAWER_JOINT, 0.08)
    with LiberoRuntime() as runtime:
        with pytest.raises(ValueError, match="Drawer edits require the base task"):
            runtime.prepare_drawer_starts(LiberoTask("libero_object", 0), tmp_path / "native.npz",
                                          (DrawerEdit(path, DRAWER_JOINT, 0.08),))


def test_prepared_model_retries_from_a_fresh_simulator_in_preparation_order(monkeypatch, tmp_path):
    class Simulator:
        def __init__(self):
            self.seeds = []

        def reset(self, *, seed):
            self.seeds.append(seed)

        def restore_start(self, task, path):
            if self.seeds != [31, 11]:
                raise PreparedModelMismatch(path)
            return {"seed": task.reset_seed}

        def close(self):
            pass

    original = Simulator()
    runtime = LiberoRuntime()
    runtime.env = original

    def select_task(task, *, generated):
        assert generated
        if runtime.env is None:
            runtime.env = Simulator()

    monkeypatch.setattr(runtime, "select_task", select_task)
    task = LiberoTask("libero_10", 3, reset_seed=7)
    path = tmp_path / "start.npz"
    with pytest.raises(PreparedModelMismatch):
        runtime.restore_start(task, path)
    observation = runtime.restore_start(task, path, previous_reset_seeds=(31, 11))
    assert runtime.env is not original
    assert not original.seeds
    assert observation == {"seed": 7}


def test_processor_identity_changes_when_normalization_changes(tmp_path):
    from smolvla_backend.checkpoint import processor_digest

    (tmp_path / "config.json").write_text('{"type":"smolvla"}')
    statistics = tmp_path / "policy_preprocessor_normalizer.safetensors"
    statistics.write_bytes(b"first normalization")
    first = processor_digest(tmp_path)
    statistics.write_bytes(b"second normalization")
    assert processor_digest(tmp_path) != first


class TinyVendorProcessor:
    def __call__(self, batch):
        return batch

    def save_pretrained(self, path, *, config_filename):
        (path / config_filename).write_text("{}")


class TinyLibero:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def collect_group(self, model, task, group_size):
        assert group_size == 2
        return group(model, (True, task.task_id == 1), task)


@pytest.fixture
def cli_inputs(tmp_path, monkeypatch):
    def load_vendor_checkpoint(cls, config):
        model = backend()
        model.eta = config["sde_eta"]
        model.preprocessor = model.postprocessor = TinyVendorProcessor()
        model.policy.load_state_dict(
            torch.load(
                Path(config["model_path"]) / "model.safetensors", weights_only=True
            )
        )
        return model

    def load_demonstrations(root, *, batch_size, num_workers, episodes, seed):
        return StatefulDataLoader(
            [{"observation.state": torch.full((8,), i / 8)} for i in range(8)],
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )

    monkeypatch.setattr(
        SmolVLABackend, "_from_checkpoint", classmethod(load_vendor_checkpoint)
    )
    monkeypatch.setattr(cli, "make_sft_loader", load_demonstrations)
    monkeypatch.setattr(cli, "LiberoRuntime", TinyLibero)
    initial = tmp_path / "full-data"
    backend().policy.save_pretrained(initial)
    (initial / "policy_preprocessor.json").write_text("{}")
    data = tmp_path / "dataset" / "data"
    data.mkdir(parents=True)
    (data / "file-000.parquet").write_bytes(b"original demonstrations")
    tasks = tmp_path / "tasks.json"
    tasks.write_text(
        json.dumps(
            {
                "version": 1,
                "tasks": [
                    {"suite": "libero_spatial", "task_id": task} for task in (0, 1)
                ],
            }
        )
    )
    return SimpleNamespace(
        checkpoint=str(initial),
        output=str(tmp_path / "run"),
        resume=None,
        device="cpu",
        seed=7,
        save_every=1,
        dataset=str(tmp_path / "dataset"),
        batch_size=2,
        num_workers=0,
        episodes=None,
        initialization="checkpoint",
        steps=2,
        groups=3,
        group_size=2,
        groups_per_update=1,
        lr=1e-6,
        eta=0.4,
        tasks=str(tasks),
    )


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def interrupt_checkpoint(monkeypatch, name):
    save = training.save_training_state

    def interrupt(backend, path, state, **kwargs):
        if path.name == name:
            raise InterruptedError(name)
        save(backend, path, state, **kwargs)

    monkeypatch.setattr(training, "save_training_state", interrupt)


@pytest.mark.parametrize(
    ("setting", "field"),
    [
        ("checkpoint", "initial_checkpoint_sha256"),
        ("normalization", "processors_sha256"),
        ("dataset", "dataset_root"),
        ("dataset_contents", "dataset_snapshot_sha256"),
        ("episodes", "episodes"),
        ("initialization", "initialization"),
    ],
)
def test_sft_resume_rejects_a_different_experiment_before_loading_data(
    cli_inputs, tmp_path, monkeypatch, setting, field
):
    args = cli_inputs
    args.steps = 1
    cli.sft(args)
    args.resume = str(tmp_path / "run" / "step_000001")
    args.output = str(tmp_path / "mismatched")
    one_shot = tmp_path / "one-shot"
    if setting == "checkpoint":
        model = backend()
        with torch.no_grad():
            model.policy.model.state_proj.weight.add_(1)
        model.policy.save_pretrained(one_shot)
        (one_shot / "policy_preprocessor.json").write_text("{}")
        args.checkpoint = str(one_shot)
    elif setting == "normalization":
        (tmp_path / "full-data" / "policy_preprocessor.json").write_text(
            '{"changed": true}'
        )
    elif setting == "dataset":
        args.dataset = str(tmp_path / "other-dataset")
    elif setting == "dataset_contents":
        (Path(args.dataset) / "data" / "file-000.parquet").write_bytes(b"replacement")
    elif setting == "episodes":
        selected = tmp_path / "episodes.json"
        selected.write_text("[0]")
        args.episodes = str(selected)
    else:
        args.initialization = "vlm_only"

    def forbidden(*args, **kwargs):
        pytest.fail("A mismatched resume loaded demonstrations")

    monkeypatch.setattr(cli, "make_sft_loader", forbidden)
    with pytest.raises(ValueError, match=field):
        cli.sft(args)
    assert not (tmp_path / "mismatched").exists()


@pytest.mark.parametrize("legacy", [True, False])
def test_unbound_checkpoints_remain_available_to_python_callers(
    cli_inputs, tmp_path, legacy
):
    args = cli_inputs
    args.resume = tmp_path / "python-checkpoint"
    policy = SmolVLABackend.load(args.checkpoint, "cpu")
    trainer = training.SFTTrainer(policy, args.steps)
    trainer.save(args.resume)
    if legacy:
        (args.resume / "experiment.json").unlink()
    with pytest.raises(ValueError, match="requires .*experiment identity"):
        cli.sft(args)
    assert not (tmp_path / "run").exists()
    assert training.SFTTrainer.restore(args.resume, "cpu").steps == 0


def test_grpo_resume_rejects_changed_task_manifest_before_loading_model(
    cli_inputs, tmp_path, monkeypatch
):
    args = cli_inputs
    args.groups = 1
    cli.grpo(args)
    args.resume = tmp_path / "run" / "group_000001"
    args.output = tmp_path / "mismatched"
    # Even a manifest with the same task list has different source provenance.
    manifest = tmp_path / "tasks.json"
    manifest.write_text(manifest.read_text() + "\n")

    def forbidden(*args, **kwargs):
        pytest.fail("A mismatched resume loaded model weights")

    monkeypatch.setattr(SmolVLABackend, "load", forbidden)
    with pytest.raises(ValueError, match="tasks"):
        cli.grpo(args)
    assert not args.output.exists()


def test_sft_resume_recovers_metrics_in_place_and_in_a_new_output(
    cli_inputs, tmp_path, monkeypatch
):
    args = cli_inputs
    output = tmp_path / "run"
    with monkeypatch.context() as fault:
        interrupt_checkpoint(fault, "step_000002")
        with pytest.raises(InterruptedError):
            cli.sft(args)
    interrupted = read_jsonl(output / "metrics.jsonl")
    assert [row["steps"] for row in interrupted] == [1, 2]
    args.resume = output / "step_000001"
    args.output = fork = tmp_path / "fork"
    cli.sft(args)
    assert [row["steps"] for row in read_jsonl(fork / "metrics.jsonl")] == [2]
    assert len(read_jsonl(output / "metrics.jsonl")) == 2
    assert not (output / "recovery").exists()

    args.output = output
    cli.sft(args)
    rows = read_jsonl(output / "metrics.jsonl")
    assert rows == interrupted
    assert rows[-1] == read_jsonl(fork / "metrics.jsonl")[0]
    (archived,) = (output / "recovery").glob("metrics-*.jsonl")
    assert [row["steps"] for row in read_jsonl(archived)] == [2]
    args.resume = output / "step_000002"
    cli.sft(args)
    assert read_jsonl(output / "metrics.jsonl") == rows
    assert list((output / "recovery").glob("metrics-*.jsonl")) == [archived]
    args.resume = output / "step_000001"
    with pytest.raises(ValueError, match="newer checkpoint"):
        cli.sft(args)
    assert read_jsonl(output / "metrics.jsonl") == rows


def test_grpo_resume_recovers_journals_and_counts_repeated_attempts(
    cli_inputs, tmp_path, monkeypatch
):
    args = cli_inputs
    output = tmp_path / "run"
    with monkeypatch.context() as fault:
        interrupt_checkpoint(fault, "group_000002")
        with pytest.raises(InterruptedError):
            cli.grpo(args)
    episodes = output / "episodes.jsonl"
    assert [row["group"] for row in read_jsonl(episodes)] == [0, 1]
    with episodes.open("ab") as handle:
        handle.write(b'{"group":')
    args.resume = output / "group_000001"
    args.output = fork = tmp_path / "fork"
    with monkeypatch.context() as fault:
        interrupt_checkpoint(fault, "group_000002")
        with pytest.raises(InterruptedError):
            cli.grpo(args)
    cli.grpo(args)
    assert episodes.read_bytes().endswith(b'{"group":')
    assert [row["group"] for row in read_jsonl(fork / "episodes.jsonl")] == [1, 2]
    assert json.loads((fork / "summary.json").read_text()) == {
        "committed_episodes": 6,
        "simulator_episodes_recorded": 8,
        "excluded_simulator_episodes_recorded": 2,
        "unreadable_episode_records": 0,
    }

    args.output = output
    rename = type(output).rename

    def interrupt_archive_publication(path, target):
        if path.suffix == ".pending":
            raise InterruptedError("journal recovery")
        return rename(path, target)

    with monkeypatch.context() as fault:
        fault.setattr(type(output), "rename", interrupt_archive_publication)
        with pytest.raises(InterruptedError, match="journal recovery"):
            cli.grpo(args)

    with monkeypatch.context() as fault:
        interrupt_checkpoint(fault, "group_000002")
        with pytest.raises(InterruptedError):
            cli.grpo(args)
    cli.grpo(args)
    assert [row["group"] for row in read_jsonl(episodes)] == [0, 1, 2]
    assert [row["episodes"] for row in read_jsonl(output / "metrics.jsonl")] == [
        2,
        4,
        6,
    ]
    archives = list((output / "recovery").glob("episodes-*.jsonl"))
    assert len(archives) == 2
    discarded = sorted(path.read_bytes() for path in archives)
    assert discarded[1] == discarded[0] + b'{"group":'
    assert json.loads(discarded[0])["group"] == 1
    assert len(list((output / "recovery").glob("metrics-*.jsonl"))) == 2
    assert not list((output / "recovery").glob("*.pending"))
    summary = {
        "committed_episodes": 6,
        "simulator_episodes_recorded": 10,
        "excluded_simulator_episodes_recorded": 4,
        "unreadable_episode_records": 1,
    }
    assert json.loads((output / "summary.json").read_text()) == summary
    original = GRPOTrainer.restore(args.resume, "cpu")
    args.resume = output / "group_000003"
    completed = GRPOTrainer.restore(args.resume, "cpu")
    for key, value in original.reference.state_dict().items():
        torch.testing.assert_close(value, completed.reference.state_dict()[key])
    cli.grpo(args)
    assert json.loads((output / "summary.json").read_text()) == summary
    assert sorted((output / "recovery").glob("episodes-*.jsonl")) == sorted(archives)
