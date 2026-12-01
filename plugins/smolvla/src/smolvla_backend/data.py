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

"""Pinned LeRobot demonstration chunks for the standalone SFT trainer."""

import hashlib
import json
from pathlib import Path

import torch
from torchdata.stateful_dataloader import StatefulDataLoader

DATASET_REVISION = "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"


def dataset_digest(root: Path) -> str:
    """Identify a local dataset snapshot from metadata and shard file stats."""
    digest = hashlib.sha256()
    for section in ("meta", "data", "videos"):
        for path in sorted((root / section).rglob("*")):
            if not path.is_file():
                continue
            if section == "meta":
                with path.open("rb") as handle:
                    signature = hashlib.file_digest(handle, "sha256").hexdigest()
            else:
                stat = path.stat()
                signature = [stat.st_size, stat.st_mtime_ns]
            digest.update(
                json.dumps([path.relative_to(root).as_posix(), signature]).encode()
            )
    return digest.hexdigest()


def make_sft_loader(
    root: str | Path,
    *,
    batch_size: int = 64,
    num_workers: int = 4,
    episodes: list[int] | None = None,
    seed: int = 1000,
) -> StatefulDataLoader:
    """Load 50-action demonstration chunks with resumable data order.

    Normalization belongs to the checkpoint's processors. A selected-episode
    experiment must supply processors fitted only on that selection.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(
        "lerobot/libero", root=root, revision=DATASET_REVISION
    )
    dataset = LeRobotDataset(
        "lerobot/libero",
        root=root,
        revision=DATASET_REVISION,
        episodes=episodes,
        delta_timestamps={"action": [index / meta.fps for index in range(50)]},
        video_backend="torchcodec",
    )
    if len(dataset) < batch_size:
        raise ValueError(
            f"Dataset has {len(dataset)} frames, fewer than batch_size={batch_size}."
        )
    return StatefulDataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
    )
