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

"""Configure pinned local LIBERO assets before importing its simulator."""

import importlib.metadata
import json
from pathlib import Path


def prepare_libero(config_dir: str, assets: str) -> None:
    """Write local paths and link assets in a dedicated hf-libero environment.

    Existing populated asset installations are preserved. The caller exports
    LIBERO_CONFIG_PATH=config_dir before importing LIBERO in later processes.
    """
    root = Path(
        importlib.metadata.distribution("hf-libero").locate_file("libero/libero")
    ).resolve()
    assets_path = Path(assets).resolve()
    for name in ("articulated_objects", "scenes", "stable_hope_objects"):
        if not (assets_path / name).is_dir():
            raise ValueError(f"Missing LIBERO asset directory: {assets_path / name}")
    packaged = root / "assets"
    if packaged.exists() or packaged.is_symlink():
        if packaged.resolve() != assets_path:
            raise ValueError(
                "hf-libero already has different assets; use a dedicated environment."
            )
    else:
        packaged.symlink_to(assets_path, target_is_directory=True)
    destination = Path(config_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    config = {
        "benchmark_root": str(root),
        "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"),
        "datasets": str(destination / "datasets"),
        "assets": str(assets_path),
    }
    (destination / "config.yaml").write_text(json.dumps(config, indent=2))
