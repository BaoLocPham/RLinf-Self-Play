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

"""LIBERO task boundary and grouped rollouts for an external research driver."""

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .backend import SmolVLABackend

HORIZONS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


@dataclass(frozen=True)
class LiberoTask:
    """Identify a benchmark task/start independently of the policy and trainer."""

    suite: str
    task_id: int
    initial_state_index: int = 0
    reset_seed: int = 0
    policy_seed: int = 7
    source_id: str = "fixed-libero"

    def __post_init__(self) -> None:
        if (
            self.suite not in HORIZONS
            or type(self.task_id) is not int
            or not 0 <= self.task_id < 10
        ):
            raise ValueError("Expected a standard LIBERO suite and task_id in 0..9.")
        if (
            type(self.initial_state_index) is not int
            or not 0 <= self.initial_state_index < 50
        ):
            raise ValueError("Expected initial_state_index in 0..49.")
        if not self.source_id or self.policy_seed < 0 or self.reset_seed < 0:
            raise ValueError("Task source must be named and seeds must be nonnegative.")

    @property
    def horizon(self) -> int:
        return HORIZONS[self.suite]


def load_tasks(path: str | Path) -> list[LiberoTask]:
    """Read a versioned JSON task list produced by the caller's task generator."""
    raw = Path(path).read_bytes()
    manifest = json.loads(raw)
    if manifest.get("version") != 1 or not manifest.get("tasks"):
        raise ValueError("Expected a nonempty task manifest with version=1.")
    digest = hashlib.sha256(raw).hexdigest()
    return [
        LiberoTask(**{**task, "source_id": f"manifest:{digest}"})
        for task in manifest["tasks"]
    ]


@dataclass
class RolloutChunk:
    """A replayable SDE chunk; only executed physical coordinates enter loss."""

    inputs: dict[str, Any]
    old_logprobs: torch.Tensor
    executed: int
    policy_version: int


@dataclass
class Episode:
    """Success and provenance for one complete simulator episode."""

    task: LiberoTask
    success: bool
    steps: int
    policy_seed: int
    chunks: list[RolloutChunk] = field(default_factory=list)
    reward: float | None = None

    def record(self) -> dict[str, Any]:
        """Export JSON-safe evidence without the training replay tensors."""
        return {
            "task": asdict(self.task),
            "success": self.success,
            "steps": self.steps,
            "policy_seed": self.policy_seed,
            "reward": float(self.success) if self.reward is None else self.reward,
        }


@dataclass
class RolloutGroup:
    """Independent policy samples from one verified settled simulator snapshot."""

    task: LiberoTask
    scene_sha256: str
    episodes: list[Episode]


class InvalidGeneratedStart(ValueError):
    """A proposed scene failed simulator validation."""


def assert_same_scene(reference: Any, observed: Any, path: str = "") -> None:
    """Check raw robot state and rendered images after a grouped reset."""
    if isinstance(reference, dict):
        if reference.keys() != observed.keys():
            raise RuntimeError(f"Group observation keys differ at {path}.")
        for key in reference:
            assert_same_scene(reference[key], observed[key], f"{path}.{key}")
        return
    a, b = np.asarray(reference), np.asarray(observed)
    if a.shape != b.shape:
        raise RuntimeError(f"Group observation shape differs at {path}.")
    delta = np.abs(a.astype(float) - b.astype(float))
    valid = (
        (delta.max() <= 3 and (delta > 0).mean() <= 0.02)
        if "pixels" in path
        else delta.max() <= 1e-3
    )
    if not valid:
        raise RuntimeError(
            f"Group initial observation differs at {path}: max delta={delta.max()}."
        )


def _grouped_env_class() -> type:
    from lerobot.envs.libero import LiberoEnv, get_libero_dummy_action

    class GroupedLiberoEnv(LiberoEnv):
        snapshot = None

        def reset(self, seed=None, **kwargs):
            if self.snapshot is None:
                return super().reset(seed=seed, **kwargs)
            self._env.set_init_state(self.snapshot)
            base = self._env.env
            base.done, base.timestep, base.cur_time = False, 0, 0
            self._env.sim.data.qacc_warmstart[:] = self.warmstart
            self._env.sim.data.ctrl[:] = self.control_snapshot
            for index, robot in enumerate(self._env.robots):
                robot.gripper.current_action = self.gripper_snapshot[index].copy()
                robot.controller.update(force=True)
                robot.controller.reset_goal()
                robot.controller.use_delta = True
            raw = base._get_observations(force_update=True)
            return self._format_raw_obs(raw), {"is_success": False}

        def capture_start(self):
            self.snapshot = self._env.sim.get_state().flatten().copy()
            self.warmstart = self._env.sim.data.qacc_warmstart.copy()
            self.control_snapshot = self._env.sim.data.ctrl.copy()
            self.gripper_snapshot = [
                robot.gripper.current_action.copy() for robot in self._env.robots
            ]

        def start_group(self, state_id, seed):
            self.snapshot = None
            if not 0 <= state_id < len(self._init_states):
                raise ValueError(f"Unavailable initial state {state_id}.")
            self.init_state_id = state_id
            super().reset(seed=seed)
            self.capture_start()
            return self.reset(seed=seed)[0]

        def model_digest(self):
            return hashlib.sha256(self._env.sim.model.get_xml().encode()).hexdigest()

        def prepare_start(self, task, path, object_name, offset_xy):
            seed = task.reset_seed
            self.snapshot = None
            super().reset(seed=seed)
            model_sha256 = self.model_digest()
            if object_name is not None:
                objects = self._env.env.objects_dict
                if object_name not in objects:
                    raise ValueError(
                        f"Expected a movable LIBERO object, got {object_name}."
                    )
                joint = objects[object_name].joints[-1]
                sim = self._env.sim
                pose = sim.data.get_joint_qpos(joint).copy()
                if pose.shape != (7,):
                    raise ValueError(f"Expected a free joint for {object_name}.")
                pose[:2] += offset_xy
                sim.data.set_joint_qpos(joint, pose)
                sim.forward()
                for _ in range(self.num_steps_wait):
                    self._env.step(get_libero_dummy_action())
                settled = sim.data.get_joint_qpos(joint)
                if np.max(np.abs(settled[:3] - pose[:3])) > 0.02:
                    raise InvalidGeneratedStart(
                        f"Object {object_name} moved while settling."
                    )
            self.capture_start()
            arrays = {
                "snapshot": self.snapshot,
                "warmstart": self.warmstart,
                "control": self.control_snapshot,
                "gripper": np.stack(self.gripper_snapshot),
            }
            if any(not np.isfinite(values).all() for values in arrays.values()):
                raise InvalidGeneratedStart(
                    "Generated scene has nonfinite simulator state."
                )
            self.reset(seed=seed)
            if self._env.check_success():
                raise InvalidGeneratedStart(
                    "Generated scene already satisfies its goal."
                )
            np.savez_compressed(
                path,
                model_sha256=model_sha256,
                suite=task.suite,
                task_id=task.task_id,
                reset_seed=seed,
                **arrays,
            )
            return hashlib.sha256(self.snapshot.tobytes()).hexdigest()

        def restore_start(self, task, path):
            seed = task.reset_seed
            self.snapshot = None
            super().reset(seed=seed)
            with np.load(path, allow_pickle=False) as data:
                identity = tuple(
                    data[key].item() for key in ("suite", "task_id", "reset_seed")
                )
                if (
                    identity != (task.suite, task.task_id, seed)
                    or data["model_sha256"].item() != self.model_digest()
                ):
                    raise ValueError(
                        f"Prepared start {path} does not match task, seed, and simulator model."
                    )
                self.snapshot = data["snapshot"]
                self.warmstart = data["warmstart"]
                self.control_snapshot = data["control"]
                self.gripper_snapshot = data["gripper"]
            return self.reset(seed=seed)[0]

    return GroupedLiberoEnv


def policy_observation(observation: dict[str, Any], instruction: str) -> dict[str, Any]:
    """Convert a LeRobot raw frame to the plugin's documented observation schema."""
    robot = observation["robot_state"]
    return {
        "main_images": torch.tensor(observation["pixels"]["image"][::-1, ::-1].copy())[
            None
        ],
        "wrist_images": torch.tensor(
            observation["pixels"]["image2"][::-1, ::-1].copy()
        )[None],
        "states": torch.zeros(1, 8),
        "task_descriptions": [instruction],
        "robot_state": {
            "eef": {
                key: torch.tensor(robot["eef"][key], dtype=torch.float32)[None]
                for key in ("pos", "quat")
            },
            "gripper": {
                "qpos": torch.tensor(robot["gripper"]["qpos"], dtype=torch.float32)[
                    None
                ]
            },
        },
    }


class LiberoRuntime:
    """Own one simulator; task generation and training schedules stay with caller."""

    def __init__(self) -> None:
        self.env, self.active = None, None

    def select_task(self, task: LiberoTask, *, generated: bool = False) -> None:
        """Load a task with benchmark states or seeded native resets.

        Args:
            task: LIBERO task definition.
            generated: Use the native placement sampler for generated starts.
        """
        key = (task.suite, task.task_id, generated)
        if self.active == key:
            return
        from libero.libero import benchmark

        self.close()
        self.env = _grouped_env_class()(
            task_suite=benchmark.get_benchmark_dict()[task.suite](),
            task_id=task.task_id,
            task_suite_name=task.suite,
            episode_length=task.horizon,
            observation_height=256,
            observation_width=256,
            obs_type="pixels_agent_pos",
            init_states=not generated,
            n_envs=1,
            control_mode="relative",
            num_steps_wait=10,
        )
        self.active = key

    def prepare_start(
        self,
        task: LiberoTask,
        path: Path,
        *,
        object_name: str | None = None,
        offset_xy: tuple[float, float] = (0.0, 0.0),
    ) -> str:
        """Save a validated seeded LIBERO start and return its state digest.

        Args:
            task: Base task and seed for the native reset.
            path: Destination NPZ path.
            object_name: Movable object to translate on the horizontal plane.
            offset_xy: Translation in metres relative to the native placement.

        Returns:
            SHA-256 of the captured simulator state.
        """
        if (
            path.suffix != ".npz"
            or len(offset_xy) != 2
            or not np.isfinite(offset_xy).all()
        ):
            raise ValueError("Expected an NPZ destination and a finite XY offset.")
        if object_name is None and any(offset_xy):
            raise ValueError("An XY offset requires a movable object name.")
        self.select_task(task, generated=True)
        return self.env.prepare_start(task, path, object_name, offset_xy)

    def _episode(
        self,
        backend: SmolVLABackend,
        task: LiberoTask,
        observation: dict,
        seed: int,
        training: bool,
    ) -> Episode:
        from .training import move

        torch.manual_seed(seed)
        steps, success, chunks = 0, False, []
        backend.policy.reset()
        while steps < task.horizon:
            inputs = policy_observation(observation, self.env.task_description)
            actions, trace = backend.predict_action_batch(
                inputs, mode="train" if training else "eval"
            )
            executed = 0
            for action in actions[0, : min(10, task.horizon - steps)]:
                observation, _, terminated, truncated, info = self.env.step(action)
                executed += 1
                steps += 1
                success = success or bool(info["is_success"])
                if terminated or truncated:
                    break
            if training:
                chunks.append(
                    RolloutChunk(
                        move(trace["forward_inputs"], "cpu"),
                        trace["prev_logprobs"].cpu(),
                        executed,
                        backend.version,
                    )
                )
            if success or terminated or truncated:
                break
        return Episode(task, success, steps, seed, chunks)

    def collect_group(
        self,
        backend: SmolVLABackend,
        task: LiberoTask,
        group_size: int = 4,
        *,
        prepared_start: Path | None = None,
    ) -> RolloutGroup:
        """Collect on-policy episodes from one snapshot with different policy seeds.

        Args:
            backend: Policy generating the actions and replay data.
            task: Base task, reset seed, and first policy seed.
            group_size: Number of independent rollouts.
            prepared_start: Optional snapshot from `prepare_start` for this task.
        """
        if group_size < 2:
            raise ValueError("A GRPO group requires at least two episodes.")
        self.select_task(task, generated=prepared_start is not None)
        if prepared_start is None:
            observation = self.env.start_group(
                task.initial_state_index, task.reset_seed
            )
        else:
            observation = self.env.restore_start(task, prepared_start)
        initial = copy.deepcopy(observation)
        episodes = []
        for index in range(group_size):
            observation = copy.deepcopy(self.env.reset(seed=task.reset_seed)[0])
            assert_same_scene(initial, observation)
            episodes.append(
                self._episode(
                    backend, task, observation, task.policy_seed + index, True
                )
            )
        digest = hashlib.sha256(self.env.snapshot.tobytes()).hexdigest()
        return RolloutGroup(task, digest, episodes)

    def evaluate(self, backend: SmolVLABackend, task: LiberoTask) -> Episode:
        """Run one ODE episode with benchmark reset and explicit policy seed."""
        self.select_task(task)
        self.env.snapshot = None
        self.env.init_state_id = task.initial_state_index
        observation, _ = self.env.reset(seed=task.reset_seed)
        return self._episode(backend, task, observation, task.policy_seed, False)

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
        self.env, self.active = None, None

    def __enter__(self) -> "LiberoRuntime":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
