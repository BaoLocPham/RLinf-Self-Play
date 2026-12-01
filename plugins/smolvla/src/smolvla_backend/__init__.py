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

"""SmolVLA policy, trainers and LIBERO task interface for external drivers."""

from .backend import SmolVLABackend
from .data import make_sft_loader
from .libero import (
    Episode,
    LiberoRuntime,
    LiberoTask,
    RolloutChunk,
    RolloutGroup,
    load_tasks,
)
from .training import GRPOConfig, GRPOTrainer, SFTTrainer

__all__ = [
    "SmolVLABackend",
    "LiberoRuntime",
    "LiberoTask",
    "GRPOConfig",
    "GRPOTrainer",
    "SFTTrainer",
    "make_sft_loader",
    "load_tasks",
    "Episode",
    "RolloutChunk",
    "RolloutGroup",
]
