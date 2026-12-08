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

"""Validated scene edits and frozen rollout telemetry for the LIBERO discovery pilot."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .backend import SmolVLABackend
from .libero import InvalidGeneratedStart, LiberoRuntime, LiberoTask, assert_same_scene, policy_observation

BOWL = "akita_black_bowl_1"
OTHER_BOWL = "akita_black_bowl_2"
RAMEKIN = "glazed_rim_porcelain_ramekin_1"
MILK = "milk_1"
TASKS = {
    "bowl": ("libero_spatial", "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate.bddl"),
    "milk": ("libero_object", "pick_up_the_milk_and_place_it_in_the_basket.bddl"),
}
NATIVE_TARGET = {"bowl": BOWL, "milk": MILK}
DESTINATION = {"bowl": "plate_1", "milk": "basket_1"}
NATIVE_GOAL = {"bowl": ("on", BOWL, "plate_1"), "milk": ("in", MILK, "basket_1_contain_region")}
IDLE = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)


def discovery_task(name: str, seed: int) -> LiberoTask:
    """Resolve the declared BDDL in the installed base-LIBERO task registry."""
    from libero.libero import benchmark

    suite, bddl = TASKS[name]
    registry = benchmark.get_benchmark_dict()[suite]()
    matches = [i for i in range(registry.get_num_tasks()) if registry.get_task(i).bddl_file == bddl]
    if len(matches) != 1:
        raise ValueError(f"Expected one {bddl} task in {suite}, found {matches}.")
    return LiberoTask(suite, matches[0], reset_seed=seed)


class DiscoveryRuntime(LiberoRuntime):
    """Edit and replay base-LIBERO scenes with a frozen SmolVLA policy."""

    def prepare_parent(self, task: LiberoTask, path: Path) -> str:
        """Save a native reset using the same sampler as edited starts."""
        return self.prepare_start(task, path)

    def _restore_objects(self, task, path):
        self.close()
        self.restore_start(task, path, previous_reset_seeds=())
        env = self.env._env
        self.base, self.sim = env.env, env.sim
        self.robot = env.robots[0]
        self.objects = self.base.objects_dict
        self.bodies = {key: self.sim.model.body_name2id(obj.root_body) for key, obj in self.objects.items()}

    def _setup(self, task, path, name, target):
        self._restore_objects(task, path)
        self.destination = self.bodies[DESTINATION[name]]
        self.instruction = self.env.task_description
        goal = list(NATIVE_GOAL[name])
        if self.base.parsed_problem["goal_state"] != [goal]:
            raise ValueError(f"Expected the original {name} goal {goal}.")
        # LIBERO's native predicate evaluates the bowl now denoted by the same instruction.
        if target != NATIVE_TARGET[name]:
            goal[1] = target
            self.base.parsed_problem["goal_state"] = [goal]
            self.base.obj_of_interest = [target, DESTINATION[name]]
        return goal

    def _positions(self):
        return {key: self.sim.data.body_xpos[index].copy() for key, index in self.bodies.items()}

    def _hand(self):
        return self.sim.data.site_xpos[self.robot.eef_site_id].copy()

    def _raw_step(self, action):
        with self.env.without_drawer_cameras():
            return self.env._env.step(action)

    def _bowl_edit(self, before, seed):
        offset = before[RAMEKIN][:2] - before[BOWL][:2]
        if self._distance(before, RAMEKIN, BOWL) + .05 >= self._distance(before, RAMEKIN, OTHER_BOWL):
            raise InvalidGeneratedStart("The native pair does not have an unambiguous referenced bowl.")
        angle = np.deg2rad(np.random.default_rng(seed).uniform(-15, 15))
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        xy = before[OTHER_BOWL][:2] - rotation @ offset
        joint = self.objects[RAMEKIN].joints[-1]
        qpos = self.sim.data.get_joint_qpos(joint).copy()
        qpos[:2] = xy
        self.sim.data.set_joint_qpos(joint, qpos)
        self.sim.data.set_joint_qvel(joint, np.zeros(6))
        self.sim.forward()
        for _ in range(8):
            self._raw_step(IDLE)
        return xy

    @staticmethod
    def _distance(positions, a, b):
        return float(np.linalg.norm(positions[a][:2] - positions[b][:2]))

    def _milk_edit(self, hand, seed):
        rng = np.random.default_rng(seed)
        shift = float(rng.choice([-1, 1]) * rng.uniform(.04, .07))
        goal = hand.copy()
        goal[1] += shift
        for _ in range(30):
            error = goal - self._hand()
            action = IDLE.copy()
            action[:3] = np.clip(12 * error, -.35, .35)
            self._raw_step(action)
        return goal

    def edit(
        self, task: LiberoTask, source: Path, destination: Path, name: str, seed: int
    ) -> dict:
        """Create one child and validate its displacement, bystanders and native goal."""
        target = OTHER_BOWL if name == "bowl" else MILK
        goal = self._setup(task, source, name, target)
        before, hand_before = self._positions(), self._hand()
        requested = self._bowl_edit(before, seed) if name == "bowl" else self._milk_edit(hand_before, seed)
        after, hand_after = self._positions(), self._hand()
        edited = RAMEKIN if name == "bowl" else None
        drift = max(float(np.linalg.norm(after[key] - before[key])) for key in before if key != edited)
        if drift > .003:
            raise InvalidGeneratedStart(f"Unedited object moved {drift:.4f} m.")
        if any(self.base._check_grasp(self.robot.gripper, obj) for obj in self.objects.values()):
            raise InvalidGeneratedStart("Child starts with a grasped object.")
        if name == "bowl":
            if (np.linalg.norm(after[RAMEKIN][:2] - requested) > .004
                    or abs(after[RAMEKIN][2] - before[RAMEKIN][2]) > .006
                    or self._distance(after, RAMEKIN, target) + .05 >= self._distance(after, RAMEKIN, BOWL)):
                raise InvalidGeneratedStart("Ramekin did not settle beside the other bowl.")
            edit_pose = after[RAMEKIN][:2]
        else:
            if np.linalg.norm(hand_after - requested) > .014 or abs(hand_after[1] - hand_before[1]) < .025:
                raise InvalidGeneratedStart("Empty hand did not reach the requested sideways start.")
            edit_pose = hand_after
        state = self.env.save_snapshot(task, destination, self.env.model_digest())
        geometry = {"requested_m": requested.tolist(), "max_bystander_drift_m": drift,
                    "hand_before_m": hand_before.tolist(), "hand_after_m": hand_after.tolist(),
                    "edited_pose_m": edit_pose.tolist(), "goal": goal}
        if name == "bowl":
            geometry["ramekin_distances_m"] = {
                "before": [self._distance(before, RAMEKIN, bowl) for bowl in (BOWL, OTHER_BOWL)],
                "after": [self._distance(after, RAMEKIN, bowl) for bowl in (BOWL, OTHER_BOWL)],
            }
        self._setup(task, destination, name, target)
        restored = sha256(self.sim.get_state().flatten().tobytes()).hexdigest()
        if restored != state or self.env._env.check_success():
            raise RuntimeError("Child replay did not restore the validated unsolved start.")
        return {"state_sha256": state, "target": target, "geometry": geometry}

    def _read_initial(self, task):
        self.env.reset(seed=task.reset_seed)
        self.base._obs_cache.clear()
        for observable in self.base._observables.values():
            observable.reset()
        observation = self.env._format_raw_obs(self.base._get_observations(force_update=True))
        self.sim.data.qacc_warmstart[:] = self.env.warmstart
        return observation

    def prepare_probe(self, task: LiberoTask, path: Path, name: str, target: str, state: str) -> None:
        """Verify the saved state and establish the common reset observation."""
        self._setup(task, path, name, target)
        self.initial = self._read_initial(task)
        restored = sha256(self.sim.get_state().flatten().tobytes()).hexdigest()
        if restored != state or self.env._env.check_success():
            raise ValueError("Probe start differs from the unsolved saved state.")

    def attempt(self, solver: SmolVLABackend, task: LiberoTask, name: str, target: str, seed: int,
                *, observe_step=None) -> dict:
        """Run one frozen SDE attempt and record value features and failure phases."""
        torch.manual_seed(seed)
        solver.policy.reset()
        obs = self._read_initial(task)
        assert_same_scene(self.initial, obs)
        body = self.bodies[target]
        destination = self.destination
        start_z = self.sim.data.body_xpos[body, 2]
        steps, first_grasp, target_grasp, lift, success = 0, None, None, None, False
        features, rewards = [], []
        done = False
        while steps < task.horizon and not done:
            target_pos = self.sim.data.body_xpos[body]
            hand = self._hand()
            target_to_goal = target_pos - self.sim.data.body_xpos[destination]
            features.append([steps / task.horizon, *hand, *(target_pos - hand), *target_to_goal,
                             target_pos[2] - start_z, float(target_grasp is not None), float(lift is not None)])
            inputs = policy_observation(obs, self.instruction)
            actions, _ = solver.predict_action_batch(inputs, mode="train")
            for action in actions[0, :min(10, task.horizon - steps)]:
                _, _, done, _ = self._raw_step(action)
                steps += 1
                if first_grasp is None:
                    for key, obj in self.objects.items():
                        if self.base._check_grasp(self.robot.gripper, obj):
                            first_grasp = {"step": steps, "object": key}
                            break
                held = self.base._check_grasp(self.robot.gripper, self.objects[target])
                if held and target_grasp is None:
                    target_grasp = steps
                if held and lift is None and self.sim.data.body_xpos[body, 2] - start_z >= .02:
                    lift = steps
                success = bool(self.env._env.check_success())
                if observe_step is not None:
                    observe_step(steps, success)
                if done or success:
                    done = True
                    break
            rewards.append(int(success))
            if not done and steps < task.horizon:
                obs = self.env._format_raw_obs(self.base._get_observations(force_update=True))
        return {"success": success, "steps": steps, "policy_seed": seed, "first_grasp": first_grasp,
                "target_grasp_step": target_grasp, "lift_step": lift, "placement_step": steps if success else None,
                "features": features, "rewards": rewards}
