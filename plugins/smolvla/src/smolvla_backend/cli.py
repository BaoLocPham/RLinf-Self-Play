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

"""Local baseline commands; orchestration and self-play remain caller-owned."""

import argparse
import hashlib
import json
import logging
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .backend import SmolVLABackend
from .checkpoint import processor_digest, verify_experiment, write_json
from .data import DATASET_REVISION, dataset_digest, make_sft_loader
from .journal import check_output_protocol, training_output
from .libero import HORIZONS, LiberoRuntime, LiberoTask, load_tasks
from .training import GRPOConfig, GRPOTrainer, SFTTrainer

logger = logging.getLogger(__name__)


def _checkpoint_digest(path: str) -> str:
    with (Path(path) / "model.safetensors").open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _evaluate_partition(
    checkpoint: str, device: str, output: Path, tasks: list[LiberoTask]
) -> list[dict]:
    logging.basicConfig(level=logging.INFO)
    backend = SmolVLABackend.load(checkpoint, device)
    records = []
    with LiberoRuntime() as runtime:
        for task in tasks:
            path = (
                output
                / "episodes"
                / f"{task.suite}-{task.task_id:02d}-{task.initial_state_index:02d}.json"
            )
            if path.exists():
                record = json.loads(path.read_text())
            else:
                record = runtime.evaluate(backend, task).record()
                write_json(path, record)
                logger.info(
                    "%s/%d/%d: success=%s",
                    task.suite,
                    task.task_id,
                    task.initial_state_index,
                    record["success"],
                )
            records.append(record)
    return records


def evaluate(args: argparse.Namespace) -> None:
    """Evaluate benchmark task/start pairs with the original ODE sampler."""
    tasks = [
        LiberoTask(suite, task, state, policy_seed=7 + state)
        for suite in args.suites
        for task in range(10)
        for state in range(args.episodes_per_task)
    ]
    output = Path(args.output)
    protocol = {
        "kind": "ode-evaluation",
        "checkpoint_sha256": _checkpoint_digest(args.checkpoint),
        "processors_sha256": processor_digest(args.checkpoint),
        "horizons": HORIZONS,
        "tasks": [asdict(task) for task in tasks],
        "settling_steps": 10,
        "action_steps": 10,
        "flow_steps": 10,
    }
    check_output_protocol(output, protocol)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "protocol.json", protocol)
    (output / "episodes").mkdir(exist_ok=True)
    partitions = [tasks[index :: args.workers] for index in range(args.workers)]
    if args.workers == 1:
        records = _evaluate_partition(args.checkpoint, args.device, output, tasks)
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = [
                pool.submit(
                    _evaluate_partition, args.checkpoint, args.device, output, part
                )
                for part in partitions
                if part
            ]
            records = [record for future in futures for record in future.result()]
    suites = {}
    for suite in args.suites:
        selected = [record for record in records if record["task"]["suite"] == suite]
        suites[suite] = {
            "episodes": len(selected),
            "success_rate": sum(record["success"] for record in selected)
            / len(selected),
        }
    summary = {
        "complete": True,
        "episodes": len(records),
        "success_rate": sum(record["success"] for record in records) / len(records),
        "suites": suites,
    }
    write_json(output / "summary.json", summary)
    logger.info("Evaluation complete: %s", summary)


def sft(args: argparse.Namespace) -> None:
    """Run ordinary demonstration training with periodic recoverable checkpoints."""
    selected = None
    if args.episodes:
        selected = json.loads(Path(args.episodes).read_text())
        if not isinstance(selected, list) or any(
            type(index) is not int or index < 0 for index in selected
        ):
            raise ValueError(
                "--episodes must contain a JSON list of nonnegative integers."
            )
    output = Path(args.output)
    dataset_root = Path(args.dataset).resolve()
    protocol = {
        "kind": "sft",
        "initial_checkpoint_sha256": _checkpoint_digest(args.checkpoint),
        "processors_sha256": processor_digest(args.checkpoint),
        "dataset_root": str(dataset_root),
        "dataset_revision": DATASET_REVISION,
        "dataset_snapshot_sha256": dataset_digest(dataset_root),
        "episodes": selected,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "total_steps": args.steps,
        "initialization": args.initialization,
        "seed": args.seed,
    }
    resume = verify_experiment(args.resume, protocol) if args.resume else None
    check_output_protocol(output, protocol)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    loader = make_sft_loader(
        dataset_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        episodes=selected,
        seed=args.seed,
    )
    if resume is None:
        # LeRobot may stage missing shards when opening a new dataset.
        protocol["dataset_snapshot_sha256"] = dataset_digest(dataset_root)
    trainer = (
        SFTTrainer.restore(args.resume, args.device, data_loader=loader)
        if args.resume
        else SFTTrainer(
            SmolVLABackend.load(
                args.checkpoint, args.device, initialization=args.initialization
            ),
            args.steps,
        )
    )
    if trainer.total_steps != args.steps:
        raise ValueError("SFT resume must retain the original total-step schedule.")
    if resume is not None and resume["position"] != trainer.steps:
        raise ValueError("SFT journal position differs from the checkpoint step count.")
    with training_output(output, protocol, resume) as journal:
        if trainer.steps == args.steps:
            return
        iterator = iter(loader)
        while trainer.steps < args.steps:
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            metrics = trainer.step(batch)
            journal.append("metrics", metrics)
            logger.info("SFT %s", metrics)
            if trainer.steps % args.save_every == 0 or trainer.steps == args.steps:
                trainer.save(
                    output / f"step_{trainer.steps:06d}",
                    data_loader=loader,
                    experiment=journal.checkpoint_experiment(trainer.steps),
                )


def grpo(args: argparse.Namespace) -> None:
    """Train on caller-selected fixed tasks; no task generator is implemented."""
    config = GRPOConfig(lr=args.lr, eta=args.eta)
    tasks = (
        load_tasks(args.tasks)
        if args.tasks
        else [
            LiberoTask(
                suite,
                task,
                state,
                policy_seed=args.seed + state * 40 + task,
                source_id="fixed-libero",
            )
            for state in range(50)
            for suite in args.suites
            for task in range(10)
        ]
    )
    output = Path(args.output)
    protocol = {
        "kind": "grpo",
        "initial_checkpoint_sha256": _checkpoint_digest(args.checkpoint),
        "processors_sha256": processor_digest(args.checkpoint),
        "tasks": [asdict(task) for task in tasks],
        "config": asdict(config),
        "group_size": args.group_size,
        "groups_per_update": args.groups_per_update,
        "seed": args.seed,
        "groups": args.groups,
    }
    resume = verify_experiment(args.resume, protocol) if args.resume else None
    check_output_protocol(output, protocol)
    trainer = (
        GRPOTrainer.restore(args.resume, args.device)
        if args.resume
        else GRPOTrainer(
            SmolVLABackend.load(args.checkpoint, args.device, eta=config.eta), config
        )
    )
    if trainer.config != config:
        raise ValueError(
            "GRPO resume must retain its original optimizer and SDE settings."
        )
    if trainer.groups > args.groups or trainer.groups % args.groups_per_update:
        raise ValueError(
            "Resume must start at a complete update boundary within the group budget."
        )
    if resume is not None and resume["position"] != trainer.groups:
        raise ValueError(
            "GRPO journal position differs from the checkpoint group count."
        )
    with training_output(output, protocol, resume) as journal:
        journal.report_grpo_cost(trainer.episodes)
        if trainer.groups == args.groups:
            return
        with LiberoRuntime() as runtime:
            while trainer.groups < args.groups:
                count = min(args.groups_per_update, args.groups - trainer.groups)
                groups = []
                for offset in range(count):
                    index = trainer.groups + offset
                    task = tasks[index % len(tasks)]
                    # Repeated tasks receive independent samples on later passes.
                    task = LiberoTask(
                        **{
                            **asdict(task),
                            "policy_seed": task.policy_seed
                            + (index // len(tasks)) * args.group_size,
                        }
                    )
                    group = runtime.collect_group(
                        trainer.backend, task, args.group_size
                    )
                    groups.append(group)
                    journal.append(
                        "episodes",
                        {
                            "group": index,
                            "scene_sha256": group.scene_sha256,
                            "episodes": [
                                episode.record() for episode in group.episodes
                            ],
                        },
                    )
                metrics = trainer.update(groups)
                journal.append("metrics", metrics)
                logger.info("GRPO %s", metrics)
                if (
                    trainer.groups % args.save_every == 0
                    or trainer.groups == args.groups
                ):
                    trainer.save(
                        output / f"group_{trainer.groups:06d}",
                        experiment=journal.checkpoint_experiment(trainer.groups),
                    )
                    journal.report_grpo_cost(trainer.episodes)


def main() -> None:
    """Dispatch standalone training and evaluation commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-libero")
    prepare.add_argument("--config-dir", required=True)
    prepare.add_argument("--assets", required=True)

    def prepare_command(args):
        from .assets import prepare_libero

        prepare_libero(args.config_dir, args.assets)

    prepare.set_defaults(function=prepare_command)
    for command in ("evaluate", "sft", "grpo"):
        sub = commands.add_parser(command)
        sub.add_argument("--checkpoint", required=True)
        sub.add_argument("--output", required=True)
        sub.add_argument("--device", default="cuda")
        sub.set_defaults(
            function={"evaluate": evaluate, "sft": sft, "grpo": grpo}[command]
        )
        if command != "sft":
            sub.add_argument(
                "--suites", nargs="+", choices=list(HORIZONS), default=list(HORIZONS)
            )
        if command != "evaluate":
            sub.add_argument("--resume")
            sub.add_argument("--seed", type=int, default=1000)
            sub.add_argument(
                "--save-every", type=int, default=40 if command == "grpo" else 10000
            )
        if command == "evaluate":
            sub.add_argument(
                "--episodes-per-task", type=int, choices=range(1, 51), default=50
            )
            sub.add_argument("--workers", type=int, default=1)
        elif command == "sft":
            sub.add_argument("--dataset", required=True)
            sub.add_argument("--steps", type=int, default=100000)
            sub.add_argument("--batch-size", type=int, default=64)
            sub.add_argument("--num-workers", type=int, default=4)
            sub.add_argument("--episodes")
            sub.add_argument(
                "--initialization",
                choices=("checkpoint", "vlm_only"),
                default="checkpoint",
            )
        else:
            sub.add_argument("--tasks")
            sub.add_argument("--groups", type=int, default=1200)
            sub.add_argument("--group-size", type=int, default=4)
            sub.add_argument("--groups-per-update", type=int, default=4)
            sub.add_argument("--lr", type=float, default=1e-6)
            sub.add_argument("--eta", type=float, default=0.4)
    args = parser.parse_args()
    for name in (
        "steps",
        "batch_size",
        "save_every",
        "groups",
        "groups_per_update",
        "workers",
    ):
        if hasattr(args, name) and getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.command == "grpo" and (
        args.group_size < 2
        or args.groups % args.groups_per_update
        or args.save_every % args.groups_per_update
    ):
        parser.error(
            "GRPO requires group-size>=2 and groups/save-every divisible by groups-per-update"
        )
    logging.basicConfig(level=logging.INFO)
    args.function(args)


if __name__ == "__main__":
    main()
