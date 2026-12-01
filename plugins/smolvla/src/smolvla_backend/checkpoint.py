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

"""Atomic checkpoints shared by the local trainers."""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch


def processor_digest(path: str | Path) -> str:
    """Identify normalization and policy configuration independently of weights."""
    path = Path(path)
    digest = hashlib.sha256()
    files = sorted(
        item
        for item in path.iterdir()
        if item.name == "config.json"
        or (
            item.name.startswith("policy_") and item.suffix in (".json", ".safetensors")
        )
    )
    for item in files:
        digest.update(item.name.encode())
        digest.update(b"\0")
        digest.update(item.read_bytes())
    return digest.hexdigest()


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Replace a JSON file after its contents have been written."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def verify_experiment(path: str | Path, protocol: dict[str, Any]) -> dict[str, Any]:
    """Validate a CLI checkpoint's protocol without loading its tensors."""
    path = Path(path)
    if not (path / "COMPLETE").is_file():
        raise ValueError(f"Incomplete checkpoint: {path}")
    metadata = path / "experiment.json"
    if not metadata.is_file():
        raise ValueError(f"CLI resume requires experiment identity; missing in {path}.")
    experiment = json.loads(metadata.read_text())
    if (
        not isinstance(experiment, dict)
        or experiment.get("version") != 1
        or not isinstance(experiment.get("protocol"), dict)
        or not isinstance(experiment.get("journal"), dict)
    ):
        raise ValueError(
            f"CLI resume requires a supported experiment identity in {path}."
        )
    saved = experiment["protocol"]
    if saved != protocol:
        missing = object()
        differences = sorted(
            key
            for key in saved.keys() | protocol.keys()
            if saved.get(key, missing) != protocol.get(key, missing)
        )
        raise ValueError(
            f"Resume checkpoint experiment differs in: {', '.join(differences)}."
        )
    return experiment["journal"]


def save_training_state(
    backend: Any,
    path: str | Path,
    state: dict[str, Any],
    *,
    experiment: dict[str, Any] | None = None,
) -> None:
    """Publish only complete checkpoints; preserve any existing destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Checkpoint already exists: {path}")
    temporary = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
    try:
        backend.save_pretrained(temporary / "pretrained_model")
        torch.save(
            {**state, "format_version": 1, "policy_version": backend.version},
            temporary / "training_state.pt",
        )
        write_json(
            temporary / "experiment.json",
            {"version": 1, "protocol": None, "journal": None}
            if experiment is None
            else {"version": 1, **experiment},
        )
        (temporary / "COMPLETE").write_text("1\n")
        temporary.rename(path)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def load_training_state(path: str | Path, kind: str) -> dict[str, Any]:
    """Read a complete trusted local checkpoint of the requested trainer kind."""
    path = Path(path)
    if not (path / "COMPLETE").is_file():
        raise ValueError(f"Incomplete checkpoint: {path}")
    state = torch.load(
        path / "training_state.pt", map_location="cpu", weights_only=False
    )
    if state["format_version"] != 1 or state["kind"] != kind:
        raise ValueError(f"Expected {kind} checkpoint format_version=1.")
    return state
