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
import math
from contextlib import contextmanager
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
DRAWER_SUITE = "libero_goal"
DRAWER_BDDL = "open_the_top_drawer_and_put_the_bowl_inside.bddl"
DRAWER_JOINT = "wooden_cabinet_1_top_level"
DRAWER_BOWL = "akita_black_bowl_1"
DRAWER_APERTURE_TOLERANCE_M = 0.002
DRAWER_BYSTANDER_TOLERANCE_M = 0.003


def drawer_task_id() -> int:
    """Resolve the drawer task through the installed base LIBERO registry."""
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()[DRAWER_SUITE]()
    matches = [i for i in range(suite.get_num_tasks()) if suite.get_task(i).bddl_file == DRAWER_BDDL]
    if len(matches) != 1:
        raise ValueError(f"Expected one base LIBERO task for {DRAWER_BDDL}, found {len(matches)}.")
    return matches[0]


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
    drawer: dict[str, float | bool | None] | None = None

    def record(self) -> dict[str, Any]:
        """Export JSON-safe evidence without the training replay tensors."""
        record: dict[str, Any] = {
            "task": asdict(self.task),
            "success": self.success,
            "steps": self.steps,
            "policy_seed": self.policy_seed,
            "reward": float(self.success) if self.reward is None else self.reward,
        }
        if self.drawer is not None:
            record["drawer"] = self.drawer
        return record


@dataclass
class RolloutGroup:
    """Independent policy samples from one verified settled simulator snapshot."""

    task: LiberoTask
    scene_sha256: str
    episodes: list[Episode]


class InvalidGeneratedStart(ValueError):
    """A proposed scene failed simulator validation."""


class PreparedModelMismatch(ValueError):
    """A generated start needs the simulator model from its preparation reset."""


@dataclass(frozen=True)
class PlacementShift:
    path: Path
    object_name: str
    offset_xy: tuple[float, float]


@dataclass(frozen=True)
class DrawerEdit:
    """Save an absolute top-drawer extension in metres to an NPZ snapshot."""

    path: Path
    joint_name: str
    extension_m: float

    def __post_init__(self) -> None:
        if self.path.suffix != ".npz" or self.joint_name != DRAWER_JOINT:
            raise ValueError(f"Expected an NPZ destination and the joint {DRAWER_JOINT}.")
        if (
            type(self.extension_m) not in (int, float)
            or not math.isfinite(self.extension_m)
            or self.extension_m < 0
        ):
            raise ValueError("Drawer extension must be finite and nonnegative in metres.")


@dataclass(frozen=True)
class DrawerStart:
    """Measured geometry and identity of an accepted native or edited start."""

    state_sha256: str
    model_sha256: str
    extension_m: float
    max_bystander_drift_m: float
    max_robot_drift_rad: float
    extra_contact_depth_m: float
    settling_speed_m_s: float
    initial_success: bool = False


@dataclass(frozen=True)
class DrawerRejection:
    """Why a requested aperture failed simulator validation."""

    reason: str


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
        drawer_snapshot = False
        embed_snapshot_model = False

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
            if self.drawer_snapshot:
                # Elapsed sensor time changes which physics substep supplies the next frame.
                base._obs_cache.clear()
                for observable in base._observables.values():
                    observable.reset()
            raw = base._get_observations(force_update=True)
            if self.drawer_snapshot:
                # Refreshing the controller calls sim.forward(), which updates warm-start.
                self._env.sim.data.qacc_warmstart[:] = self.warmstart
            return self._format_raw_obs(raw), {"is_success": False}

        def capture_start(self):
            self.snapshot = self._env.sim.get_state().flatten().copy()
            self.warmstart = self._env.sim.data.qacc_warmstart.copy()
            self.control_snapshot = self._env.sim.data.ctrl.copy()
            self.gripper_snapshot = [
                robot.gripper.current_action.copy() for robot in self._env.robots
            ]

        def step(self, action):
            if not self.drawer_snapshot:
                return super().step(action)
            return self.drawer_step(action, render_camera=True)

        @contextmanager
        def without_drawer_cameras(self):
            observables = self._env.env._observables
            cameras = [(observables[name], observables[name].is_enabled()) for name in self.camera_name]
            for camera, _ in cameras:
                camera.set_enabled(False)
            try:
                yield
            finally:
                for camera, enabled in cameras:
                    camera.set_enabled(enabled)

        def drawer_step(self, action, *, render_camera):
            # Keep the terminal state and sample cameras only at policy decisions.
            with self.without_drawer_cameras():
                _, reward, done, info = self._env.step(action)
            base = self._env.env
            success = self._env.check_success()
            bowl = base.objects_dict[DRAWER_BOWL]
            grasp = base._check_grasp(self._env.robots[0].gripper, bowl)
            info["is_success"] = success
            info["drawer_extension_at_grasp_m"] = (
                -float(self._env.sim.data.get_joint_qpos(DRAWER_JOINT)) if grasp else None
            )
            observation = None
            if render_camera and not (done or success):
                observation = self._format_raw_obs(base._get_observations(force_update=True))
            return observation, reward, done or success, False, info

        def start_group(self, state_id, seed):
            self.snapshot = None
            self.drawer_snapshot = False
            if not 0 <= state_id < len(self._init_states):
                raise ValueError(f"Unavailable initial state {state_id}.")
            self.init_state_id = state_id
            super().reset(seed=seed)
            self.capture_start()
            return self.reset(seed=seed)[0]

        def model_digest(self):
            return hashlib.sha256(self._env.sim.model.get_xml().encode()).hexdigest()

        def snapshot_model(self):
            import mujoco

            model = self._env.sim.model._model
            buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
            mujoco.mj_saveModel(model, buffer=buffer)
            return {"model_binary": buffer, "model_binary_sha256": hashlib.sha256(buffer).hexdigest()}

        def restore_snapshot_model(self, path, data):
            import mujoco
            from robosuite.utils.binding_utils import MjSim

            binary = data["model_binary"].tobytes()
            if hashlib.sha256(binary).hexdigest() != data["model_binary_sha256"].item():
                raise PreparedModelMismatch(f"Embedded simulator model changed in {path}.")
            model = mujoco.MjModel.from_binary_path("snapshot.mjb", assets={"snapshot.mjb": binary})
            base = self._env.env
            base.close()
            base.sim = MjSim(model)
            base.sim.forward()
            base.initialize_time(base.control_freq)
            original = base.deterministic_reset
            base.deterministic_reset = True
            try:
                base.reset()
            finally:
                base.deterministic_reset = original

        def prepare_start(self, task, path, object_name, offset_xy):
            self.snapshot = None
            self.drawer_snapshot = False
            super().reset(seed=task.reset_seed)
            return self.save_start(task, path, object_name, offset_xy)

        def save_start(self, task, path, object_name, offset_xy):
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
            return self.save_snapshot(task, path, model_sha256)

        def save_snapshot(self, task, path, model_sha256):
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
            if self.embed_snapshot_model:
                arrays.update(self.snapshot_model())
            self.reset(seed=task.reset_seed)
            if self._env.check_success():
                raise InvalidGeneratedStart(
                    "Generated scene already satisfies its goal."
                )
            if self.drawer_snapshot:
                arrays["drawer_snapshot"] = 1
            np.savez_compressed(
                path,
                model_sha256=model_sha256,
                suite=task.suite,
                task_id=task.task_id,
                reset_seed=task.reset_seed,
                **arrays,
            )
            return hashlib.sha256(self.snapshot.tobytes()).hexdigest()

        def prepare_shifted_starts(self, task, parent_path, shifts):
            parent = self.prepare_start(task, parent_path, None, (0.0, 0.0))
            initial = (self.snapshot, self.warmstart, self.control_snapshot, self.gripper_snapshot)
            children = []
            for shift in shifts:
                self.snapshot, self.warmstart, self.control_snapshot, self.gripper_snapshot = initial
                self.reset(seed=task.reset_seed)
                state = self._env.sim.get_state().flatten()
                if hashlib.sha256(state.tobytes()).hexdigest() != parent:
                    raise RuntimeError("The simulator did not restore the shared parent placement.")
                children.append(self.save_start(task, shift.path, shift.object_name, shift.offset_xy))
            return parent, children

        def drawer_contact_depth(self, drawer_body: int) -> float:
            model, data = self._env.sim.model, self._env.sim.data
            depth = 0.0
            for index in range(data.ncon):
                contact = data.contact[index]
                bodies = (model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2])
                if drawer_body not in bodies:
                    continue
                other = bodies[1] if bodies[0] == drawer_body else bodies[0]
                if not (model.body_id2name(other) or "").startswith("wooden_cabinet_1_"):
                    depth = max(depth, -float(contact.dist))
            return depth

        def prepare_drawer_starts(self, task, parent_path, edits):
            from mujoco import mjtJoint

            self.snapshot = None
            self.drawer_snapshot = True
            super().reset(seed=task.reset_seed)
            sim = self._env.sim
            joint_id = sim.model.joint_name2id(DRAWER_JOINT)
            if sim.model.jnt_type[joint_id] != mjtJoint.mjJNT_SLIDE or not sim.model.jnt_limited[joint_id]:
                raise ValueError(f"Expected {DRAWER_JOINT} to be a limited scalar slide joint.")
            lower, upper = sim.model.jnt_range[joint_id]
            body_id = sim.model.jnt_bodyid[joint_id]
            dof_id = sim.model.jnt_dofadr[joint_id]
            bystanders = [sim.model.body_name2id(obj.root_body) for obj in self._env.env.objects_dict.values()]
            robot_joints = self._env.robots[0].controller.qpos_index
            model_sha = self.model_digest()
            native_extension = -float(sim.data.get_joint_qpos(DRAWER_JOINT))
            native_speed = abs(float(sim.data.qvel[dof_id]))
            parent_sha = self.save_snapshot(task, parent_path, model_sha)
            parent = DrawerStart(parent_sha, model_sha, native_extension, 0.0, 0.0, 0.0, native_speed)
            initial = (self.snapshot, self.warmstart, self.control_snapshot, self.gripper_snapshot)

            def settle():
                contact_depth = self.drawer_contact_depth(body_id)
                with self.without_drawer_cameras():
                    for _ in range(self.num_steps_wait):
                        self._env.step(get_libero_dummy_action())
                        contact_depth = max(contact_depth, self.drawer_contact_depth(body_id))
                return contact_depth

            reference_contact = settle()
            reference_objects = sim.data.body_xpos[bystanders].copy()
            reference_robot = sim.data.qpos[robot_joints].copy()
            children = []
            for edit in edits:
                qpos = -edit.extension_m
                if not lower <= qpos <= upper:
                    children.append(DrawerRejection(
                        f"Extension {edit.extension_m:g} m gives qpos {qpos:g} outside [{lower:g}, {upper:g}] m."
                    ))
                    continue
                self.snapshot, self.warmstart, self.control_snapshot, self.gripper_snapshot = initial
                self.reset(seed=task.reset_seed)
                state = sim.get_state().flatten()
                if hashlib.sha256(state.tobytes()).hexdigest() != parent_sha:
                    raise RuntimeError("The simulator did not restore the shared drawer parent.")
                sim.data.set_joint_qpos(DRAWER_JOINT, qpos)
                sim.data.qvel[dof_id] = 0
                sim.forward()
                depth = max(0.0, settle() - reference_contact)
                extension = -float(sim.data.get_joint_qpos(DRAWER_JOINT))
                speed = abs(float(sim.data.qvel[dof_id]))
                drift = float(np.linalg.norm(sim.data.body_xpos[bystanders] - reference_objects, axis=1).max())
                robot_drift = float(np.abs(sim.data.qpos[robot_joints] - reference_robot).max())
                reason = None
                if not np.isfinite([extension, drift, robot_drift, depth, speed]).all():
                    reason = "Nonfinite drawer, object, or robot state after settling."
                elif abs(extension - edit.extension_m) > DRAWER_APERTURE_TOLERANCE_M:
                    reason = f"Drawer settled at {extension:g} m, outside 2 mm of {edit.extension_m:g} m."
                elif drift > DRAWER_BYSTANDER_TOLERANCE_M:
                    reason = f"Bystander centre moved {drift:g} m, above 3 mm."
                elif robot_drift > 0.001:
                    reason = f"Robot joints drifted {robot_drift:g} rad, above 0.001 rad."
                elif depth > DRAWER_APERTURE_TOLERANCE_M:
                    reason = f"Drawer contact penetrated {depth:g} m beyond the settled native reference."
                elif speed > 0.01:
                    reason = f"Drawer speed {speed:g} m/s exceeded 0.01 m/s after settling."
                if reason is not None:
                    children.append(DrawerRejection(reason))
                    continue
                try:
                    child_sha = self.save_snapshot(task, edit.path, model_sha)
                except InvalidGeneratedStart as error:
                    children.append(DrawerRejection(str(error)))
                else:
                    children.append(DrawerStart(child_sha, model_sha, extension, drift, robot_drift, depth, speed))
            return parent, children

        def restore_start(self, task, path):
            seed = task.reset_seed
            self.snapshot = None
            super().reset(seed=seed)
            with np.load(path, allow_pickle=False) as data:
                identity = tuple(
                    data[key].item() for key in ("suite", "task_id", "reset_seed")
                )
                if identity != (task.suite, task.task_id, seed):
                    raise ValueError(
                        f"Prepared start {path} does not match task and seed."
                    )
                if "model_binary" in data:
                    self.restore_snapshot_model(path, data)
                elif data["model_sha256"].item() != self.model_digest():
                    raise PreparedModelMismatch(
                        f"Prepared start {path} does not match the simulator model."
                    )
                self.snapshot = data["snapshot"]
                self.warmstart = data["warmstart"]
                self.control_snapshot = data["control"]
                self.gripper_snapshot = data["gripper"]
                self.drawer_snapshot = "drawer_snapshot" in data
                if self.drawer_snapshot and data["drawer_snapshot"].item() != 1:
                    raise ValueError(f"Unsupported drawer snapshot format in {path}.")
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

    def restore_start(
        self, task: LiberoTask, path: Path, *, previous_reset_seeds: tuple[int, ...] | None = None
    ) -> dict:
        """Restore a prepared start, replaying earlier native resets if needed."""
        self.select_task(task, generated=True)
        try:
            return self.env.restore_start(task, path)
        except PreparedModelMismatch:
            if previous_reset_seeds is None:
                raise

        # LIBERO can append articulated-object samplers on each hard reset.
        # Recreate the preparation order before checking the same model digest.
        self.close()
        self.select_task(task, generated=True)
        for seed in previous_reset_seeds:
            self.env.reset(seed=seed)
        return self.env.restore_start(task, path)

    def prepare_shifted_starts(
        self, task: LiberoTask, parent_path: Path, shifts: tuple[PlacementShift, ...]
    ) -> tuple[str, list[str]]:
        """Save one native parent and independent shifts of that same settled start."""
        if not shifts or parent_path.suffix != ".npz":
            raise ValueError("Expected a native NPZ destination and at least one placement shift.")
        paths = {parent_path}
        for shift in shifts:
            if (
                shift.path.suffix != ".npz" or shift.path in paths or not shift.object_name
                or len(shift.offset_xy) != 2 or not np.isfinite(shift.offset_xy).all()
                or not any(shift.offset_xy)
            ):
                raise ValueError("Expected a distinct NPZ destination, object name, and nonzero finite XY offset.")
            paths.add(shift.path)
        self.select_task(task, generated=True)
        return self.env.prepare_shifted_starts(task, parent_path, shifts)

    def prepare_drawer_starts(
        self, task: LiberoTask, parent_path: Path, edits: tuple[DrawerEdit, ...]
    ) -> tuple[DrawerStart, list[DrawerStart | DrawerRejection]]:
        """Save a native drawer parent and attempted siblings in input order.

        Args:
            task: Base drawer task and native reset seed.
            parent_path: Destination for the untouched native start.
            edits: Absolute extensions and distinct NPZ destinations.
        """
        if task.suite != DRAWER_SUITE or task.task_id != drawer_task_id():
            raise ValueError(f"Drawer edits require the base task {DRAWER_SUITE}/{DRAWER_BDDL}.")
        paths = {parent_path.resolve(), *(edit.path.resolve() for edit in edits)}
        if parent_path.suffix != ".npz" or not edits or len(paths) != len(edits) + 1:
            raise ValueError("Expected distinct NPZ destinations for a drawer parent and its edits.")
        # Articulated samplers accumulate across hard resets. Each parent needs fresh model history.
        self.close()
        self.select_task(task, generated=True)
        return self.env.prepare_drawer_starts(task, parent_path, edits)

    def check_drawer_replay(self, task: LiberoTask, paths: tuple[Path, ...]) -> dict[Path, dict]:
        """Verify saved controls, observations and a short action prefix across restores.

        Args:
            task: Task and native reset seed shared by the snapshots.
            paths: Ordered restores, with repeats to exercise interleaved starts.
        """
        from lerobot.envs.libero import get_libero_dummy_action

        reference = {}
        actions = []
        for step in range(3):
            action = np.asarray(get_libero_dummy_action()).copy()
            action[0] = 0.05 * (step + 1)
            actions.append(action)
        for path in paths:
            initial = copy.deepcopy(self.restore_start(task, path, previous_reset_seeds=()))
            if not self.env.drawer_snapshot:
                raise ValueError(f"Expected a saved drawer snapshot at {path}.")
            sim = self.env._env.sim
            state = sim.get_state().flatten()
            with np.load(path, allow_pickle=False) as saved:
                if (not np.array_equal(state, saved["snapshot"])
                        or not np.array_equal(sim.data.qacc_warmstart, saved["warmstart"])
                        or not np.array_equal(sim.data.ctrl, saved["control"])
                        or not np.array_equal(np.stack([r.gripper.current_action for r in self.env._env.robots]), saved["gripper"])):
                    raise RuntimeError(f"Restored physics or controls differ from {path}.")
            digest = hashlib.sha256(state.tobytes()).hexdigest()
            prefix = []
            for index, action in enumerate(actions):
                render = path not in reference or index == len(actions) - 1
                observation, _, done, truncated, _ = self.env.drawer_step(action, render_camera=render)
                if done or truncated:
                    raise RuntimeError(f"Short replay unexpectedly ended an episode at {path}.")
                prefix.append((copy.deepcopy(observation), sim.get_state().flatten().copy()))
            if path in reference:
                same = reference[path]
                assert_same_scene(same["initial"], initial)
                for (old_observation, old_state), (observation, state) in zip(same["prefix"], prefix, strict=True):
                    if observation is not None:
                        assert_same_scene(old_observation, observation)
                    np.testing.assert_allclose(old_state, state, rtol=0, atol=1e-8)
            else:
                reference[path] = {"initial": initial, "prefix": prefix, "state_sha256": digest,
                                   "model_sha256": self.env.model_digest()}
        return reference

    def _episode(
        self,
        backend: SmolVLABackend,
        task: LiberoTask,
        observation: dict,
        seed: int,
        training: bool,
        *,
        retain_replay: bool = True,
    ) -> Episode:
        from .training import move

        torch.manual_seed(seed)
        steps, success, chunks = 0, False, []
        first_grasp = None
        backend.policy.reset()
        while steps < task.horizon:
            inputs = policy_observation(observation, self.env.task_description)
            actions, trace = backend.predict_action_batch(
                inputs, mode="train" if training else "eval"
            )
            executed = 0
            actions_chunk = actions[0, : min(10, task.horizon - steps)]
            for index, action in enumerate(actions_chunk):
                if self.env.drawer_snapshot:
                    render = index == len(actions_chunk) - 1 and steps + 1 < task.horizon
                    observation, _, terminated, truncated, info = self.env.drawer_step(action, render_camera=render)
                else:
                    observation, _, terminated, truncated, info = self.env.step(action)
                executed += 1
                steps += 1
                success = success or bool(info["is_success"])
                if self.env.drawer_snapshot and first_grasp is None:
                    first_grasp = info["drawer_extension_at_grasp_m"]
                if terminated or truncated:
                    break
            if training and retain_replay:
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
        drawer = {"first_bowl_grasp_extension_m": first_grasp, "contained_at_end": success} if self.env.drawer_snapshot else None
        return Episode(task, success, steps, seed, chunks, drawer=drawer)

    def collect_group(
        self,
        backend: SmolVLABackend,
        task: LiberoTask,
        group_size: int = 4,
        *,
        prepared_start: Path | None = None,
        previous_reset_seeds: tuple[int, ...] | None = None,
        retain_replay: bool = True,
    ) -> RolloutGroup:
        """Collect on-policy episodes from one snapshot with different policy seeds.

        Args:
            backend: Policy generating the actions and replay data.
            task: Base task, reset seed, and first policy seed.
            group_size: Number of independent rollouts.
            prepared_start: Optional snapshot from `prepare_start` for this task.
            previous_reset_seeds: Earlier preparation resets for the same task.
            retain_replay: Keep on-policy traces for GRPO training.
        """
        if group_size < 2:
            raise ValueError("A GRPO group requires at least two episodes.")
        if prepared_start is None:
            self.select_task(task)
            observation = self.env.start_group(
                task.initial_state_index, task.reset_seed
            )
        else:
            observation = self.restore_start(
                task, prepared_start, previous_reset_seeds=previous_reset_seeds
            )
        initial = copy.deepcopy(observation)
        episodes = []
        for index in range(group_size):
            observation = copy.deepcopy(self.env.reset(seed=task.reset_seed)[0])
            assert_same_scene(initial, observation)
            episodes.append(
                self._episode(
                    backend, task, observation, task.policy_seed + index, True,
                    retain_replay=retain_replay,
                )
            )
        digest = hashlib.sha256(self.env.snapshot.tobytes()).hexdigest()
        return RolloutGroup(task, digest, episodes)

    def evaluate(
        self, backend: SmolVLABackend, task: LiberoTask, *, prepared_start: Path | None = None,
        previous_reset_seeds: tuple[int, ...] | None = None,
    ) -> Episode:
        """Run one ODE episode from a published or prepared start."""
        if prepared_start is None:
            self.select_task(task)
            self.env.snapshot = None
            self.env.init_state_id = task.initial_state_index
            observation, _ = self.env.reset(seed=task.reset_seed)
        else:
            observation = self.restore_start(task, prepared_start, previous_reset_seeds=previous_reset_seeds)
        return self._episode(backend, task, observation, task.policy_seed, False)

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
        self.env, self.active = None, None

    def __enter__(self) -> "LiberoRuntime":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
