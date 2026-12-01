# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Checkpoint-aligned journals for a local CLI training output."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from .checkpoint import write_json


def check_output_protocol(output: Path, protocol: dict[str, Any]) -> None:
    """Validate the protocol already declared by an output directory."""
    path = output / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Output directory contains a different experiment protocol.")


@contextmanager
def training_output(
    output: Path, protocol: dict[str, Any], resume: dict[str, Any] | None
) -> Iterator["TrainingJournal"]:
    """Hold the output's writer lock through recovery and training."""
    import fcntl

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(
                f"Training output already has a writer: {output}"
            ) from error
        try:
            check_output_protocol(output, protocol)
            yield TrainingJournal(output, protocol, resume)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


class TrainingJournal:
    """Own journal appends, checkpoint offsets and discarded tails."""

    def __init__(
        self, output: Path, protocol: dict[str, Any], resume: dict[str, Any] | None
    ) -> None:
        self.output = output
        self.protocol = protocol
        self.archive = output / "recovery"
        self.paths = {"metrics": output / "metrics.jsonl"}
        is_grpo = protocol["kind"] == "grpo"
        if is_grpo:
            self.paths["episodes"] = output / "episodes.jsonl"

        manifest = output / "journal.json"
        source = [resume["id"], resume["position"]] if resume is not None else None
        if manifest.exists():
            lineage = json.loads(manifest.read_text())
        else:
            if any(path.exists() for path in self.paths.values()):
                raise ValueError(
                    f"Output {output} has journals without checkpoint lineage."
                )
            lineage = {"id": uuid4().hex, "base": source}
        self.id = lineage["id"]

        same_output = resume is not None and resume["id"] == self.id
        if not same_output and source != lineage["base"]:
            raise ValueError(
                "Checkpoint belongs to a different training output. Use a new output directory."
            )
        prefix = "group" if is_grpo else "step"
        local_position = resume["position"] if same_output else 0
        for candidate in output.glob(f"{prefix}_*"):
            suffix = candidate.name.removeprefix(f"{prefix}_")
            if (
                suffix.isdecimal()
                and int(suffix) > local_position
                and (candidate / "COMPLETE").is_file()
            ):
                raise ValueError(
                    f"Output contains newer checkpoint {candidate.name}. "
                    "Use a new output directory to resume an earlier checkpoint."
                )

        offsets = resume["offsets"] if same_output else dict.fromkeys(self.paths, 0)
        for name, path in self.paths.items():
            size = path.stat().st_size if path.exists() else 0
            if size < offsets[name]:
                raise ValueError(
                    f"Journal {path} is shorter than its checkpoint offset."
                )
        if not manifest.exists():
            write_json(output / "protocol.json", protocol)
            write_json(manifest, lineage)
        for name, path in self.paths.items():
            self._recover(path, offsets[name])

        self.excluded_episodes = 0
        self.unreadable_episode_records = 0
        if is_grpo:
            for tail in self.archive.glob("episodes-*.jsonl"):
                with tail.open("rb") as handle:
                    for line in handle:
                        try:
                            record = json.loads(line)
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            self.unreadable_episode_records += 1
                        else:
                            self.excluded_episodes += len(record["episodes"])

    def _finish_recovery(self, path: Path, pending: Path, offset: int) -> None:
        archive_name, saved_offset, _ = pending.name.rsplit(".", 2)
        if int(saved_offset) != offset:
            raise ValueError(
                f"Pending recovery for {path} belongs to a different checkpoint."
            )
        with path.open("r+b") as handle:
            handle.truncate(offset)
        pending.rename(pending.with_name(f"{archive_name}.jsonl"))

    def _recover(self, path: Path, offset: int) -> None:
        for pending in self.archive.glob(f"{path.stem}-*.pending"):
            self._finish_recovery(path, pending, offset)
        if not path.exists():
            return
        with path.open("rb") as handle:
            handle.seek(offset)
            tail = handle.read()
        if not tail:
            return
        self.archive.mkdir(exist_ok=True)
        pending = self.archive / f"{path.stem}-{uuid4().hex}.{offset}.pending"
        # Publish the tail before truncating so either interrupted step can be replayed.
        temporary = self.archive / f"{path.stem}.tmp"
        temporary.write_bytes(tail)
        temporary.replace(pending)
        self._finish_recovery(path, pending, offset)

    def append(self, name: str, record: dict[str, Any]) -> None:
        """Append a complete record to an active journal."""
        with self.paths[name].open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def checkpoint_experiment(self, position: int) -> dict[str, Any]:
        """Capture the experiment and offsets for the checkpoint being saved."""
        return {
            "protocol": self.protocol,
            "journal": {
                "id": self.id,
                "position": position,
                "offsets": {
                    name: path.stat().st_size if path.exists() else 0
                    for name, path in self.paths.items()
                },
            },
        }

    def report_grpo_cost(self, committed_episodes: int) -> None:
        """Report committed rollouts and additional recorded simulator work."""
        write_json(
            self.output / "summary.json",
            {
                "committed_episodes": committed_episodes,
                "simulator_episodes_recorded": committed_episodes
                + self.excluded_episodes,
                "excluded_simulator_episodes_recorded": self.excluded_episodes,
                "unreadable_episode_records": self.unreadable_episode_records,
            },
        )
