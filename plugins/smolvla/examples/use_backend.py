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

"""A host application calling the plugin directly, with fixed benchmark tasks."""

import argparse
import logging

from smolvla_backend import GRPOTrainer, LiberoRuntime, LiberoTask, SmolVLABackend


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    backend = SmolVLABackend.load(args.checkpoint, args.device)
    task = LiberoTask("libero_object", task_id=0, policy_seed=1000)
    with LiberoRuntime() as runtime:
        if args.train:
            trainer = GRPOTrainer(backend)
            group = runtime.collect_group(backend, task, group_size=4)
            logging.info("Update: %s", trainer.update([group]))
        else:
            logging.info("Evaluation: %s", runtime.evaluate(backend, task).record())


if __name__ == "__main__":
    main()
