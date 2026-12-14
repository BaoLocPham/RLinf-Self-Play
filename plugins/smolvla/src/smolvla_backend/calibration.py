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

"""Base-LIBERO editors and replay for the calibrated V3 comparison."""

from collections import deque
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import random

import numpy as np

from .backend import SmolVLABackend
from .discovery import BOWL, IDLE, MILK, OTHER_BOWL, RAMEKIN, DiscoveryRuntime
from .libero import DRAWER_JOINT, DrawerEdit, DrawerRejection, InvalidGeneratedStart, LiberoTask


@dataclass(frozen=True)
class CalibrationTask:
    suite: str
    bddl: str
    target: str
    destination: str
    goals: tuple[tuple[str, ...], ...]
    settings: tuple[float | str, ...]


PLATE = ("on", BOWL, "plate_1")
BASKET = "basket_1"
MILK_GOAL = ("in", MILK, "basket_1_contain_region")
SOUP = ("in", "alphabet_soup_1", "basket_1_contain_region")
TOMATO = ("in", "tomato_sauce_1", "basket_1_contain_region")
STOVE_ON = ("turnon", "flat_stove_1")
POT = ("on", "moka_pot_1", "flat_stove_1_cook_region")
CHEESE = "cream_cheese_1"
TASKS = {
    "ramekin": CalibrationTask("libero_spatial", "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
                               BOWL, "plate_1", (PLATE,), (.02, .05)),
    "center": CalibrationTask("libero_spatial", "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
                              BOWL, "plate_1", (PLATE,), (.007, .014)),
    "milk": CalibrationTask("libero_object", "pick_up_the_milk_and_place_it_in_the_basket",
                            MILK, BASKET, (MILK_GOAL,), (.08, .11)),
    "cheese": CalibrationTask("libero_object", "pick_up_the_cream_cheese_and_place_it_in_the_basket",
                              CHEESE, BASKET, (("in", CHEESE, "basket_1_contain_region"),), ("milk-request",)),
    "drawer": CalibrationTask("libero_goal", "open_the_top_drawer_and_put_the_bowl_inside",
                              BOWL, "wooden_cabinet_1", (("in", BOWL, "wooden_cabinet_1_top_region"),), (.025, .04)),
    "plate": CalibrationTask("libero_goal", "put_the_bowl_on_the_plate",
                             BOWL, "plate_1", (PLATE,), (.025, .055)),
    "basket-two": CalibrationTask("libero_10", "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
                                  "tomato_sauce_1", BASKET, (SOUP, TOMATO), ("after", "earlier")),
    "stove-pot": CalibrationTask("libero_10", "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
                                 "moka_pot_1", "flat_stove_1", (STOVE_ON, POT), ("after", "earlier")),
}
WITNESS_TASKS = ("basket-two", "stove-pot")
MILK_REQUEST = "pick up the milk and place it in the basket"


def calibration_task(name: str, seed: int) -> LiberoTask:
    """Resolve the fixed base task identity for a calibration reset."""
    from libero.libero import benchmark

    spec = TASKS[name]
    registry = benchmark.get_benchmark_dict()[spec.suite]()
    matching = [i for i in range(registry.get_num_tasks())
                if registry.get_task(i).bddl_file == spec.bddl + ".bddl"]
    if len(matching) != 1:
        raise ValueError(f"Expected one base BDDL for {name}, found {matching}.")
    return LiberoTask(spec.suite, matching[0], reset_seed=seed, source_id=f"base-calibration:{name}")


class CalibrationRuntime(DiscoveryRuntime):
    """Replay the eight base tasks and edit only the declared calibration dimension."""

    def select_task(self, task: LiberoTask, *, generated: bool = False) -> None:
        """Seed LIBERO's model construction before its first unseeded reset."""
        numpy_state, python_state = np.random.get_state(), random.getstate()
        try:
            np.random.seed(task.reset_seed)
            random.seed(task.reset_seed)
            super().select_task(task, generated=generated)
            self.env.embed_snapshot_model = True
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)

    def _setup(self, task, path, name, target):
        self._restore_objects(task, path)
        spec = TASKS[name]
        self.instruction = self.env.task_description
        self.goal = spec.goals
        if tuple(map(tuple, self.base.parsed_problem["goal_state"])) != spec.goals:
            raise ValueError(f"The installed native goal differs for {name}.")
        if target != spec.target:
            if (name, target) != ("cheese", MILK):
                raise ValueError(f"Unexpected alternate target {target} for {name}.")
            self.goal = (MILK_GOAL,)
            self.base.parsed_problem["goal_state"] = [list(MILK_GOAL)]
            self.base.obj_of_interest = [MILK, BASKET]
            self.instruction = MILK_REQUEST
        destination = (self.objects | self.base.fixtures_dict)[spec.destination]
        self.destination = self.sim.model.body_name2id(destination.root_body)

    def _settled_translation(self, name, magnitude, sign):
        moved = {"ramekin": (BOWL, RAMEKIN), "center": (BOWL,), "plate": ("plate_1",)}[name]
        before = self._positions()
        axis = 0 if name == "center" else 1
        for key in moved:
            joint = self.objects[key].joints[-1]
            pose = self.sim.data.get_joint_qpos(joint).copy()
            pose[axis] += sign * magnitude
            self.sim.data.set_joint_qpos(joint, pose)
            self.sim.data.set_joint_qvel(joint, np.zeros(6))
        self.sim.forward()
        for _ in range(8):
            self._raw_step(IDLE)
        after = self._positions()
        drift = max(float(np.linalg.norm(after[key] - before[key])) for key in before if key not in moved)
        realized = {key: (after[key] - before[key]).tolist() for key in moved}
        if (drift > .003 or any(abs(delta[axis] - sign * magnitude) > .004
                               or abs(delta[2]) > .006 for delta in realized.values())):
            raise InvalidGeneratedStart("The translation moved other objects or did not settle as requested.")
        if name == "ramekin":
            if self._distance(after, RAMEKIN, BOWL) + .05 >= self._distance(after, RAMEKIN, OTHER_BOWL):
                raise InvalidGeneratedStart("Translation leaves the bowl reference ambiguous.")
        if name == "center":
            region = "main_table_table_center"
            if (not self.base._eval_predicate(("on", BOWL, region))
                    or self.base._eval_predicate(("on", OTHER_BOWL, region))):
                raise InvalidGeneratedStart("Exactly the target bowl must occupy the native center region.")
        return {"realized_offset_m": realized, "max_unedited_drift_m": drift}

    def _hand_offset(self, magnitude, sign):
        before, initial = self._positions(), self._hand()
        goal = initial.copy()
        goal[1] += sign * magnitude
        for _ in range(30):
            action = IDLE.copy()
            action[:3] = np.clip(12 * (goal - self._hand()), -.35, .35)
            self._raw_step(action)
        after = self._positions()
        drift = max(float(np.linalg.norm(after[key] - before[key])) for key in before)
        measured = self._hand() - initial
        if (drift > .003 or np.linalg.norm(self._hand() - goal) > .014
                or any(self.base._check_grasp(self.robot.gripper, obj) for obj in self.objects.values())):
            raise InvalidGeneratedStart("The empty hand did not reach the offset with the objects fixed.")
        return {"hand_offset_m": measured.tolist(), "max_unedited_drift_m": drift}

    def materialize(self, task: LiberoTask, name: str, parent: dict, path: Path,
                    setting: float | str, sign: int) -> dict:
        """Materialize a replayable child or reject the proposed edit."""
        target = TASKS[name].target
        if name in WITNESS_TASKS:
            if setting not in parent["witnesses"]:
                raise InvalidGeneratedStart(f"No successful donor with a replayable {setting} state.")
            return parent["witnesses"][setting]

        source = Path(parent["path"])
        if name == "drawer":
            native_path = path.with_name(path.stem + "-native.npz")
            native, (edited,) = self.prepare_drawer_starts(task, native_path, (DrawerEdit(path, DRAWER_JOINT, setting),))
            native_path.unlink()
            if native.state_sha256 != parent["state_sha256"]:
                raise ValueError("Drawer editor did not reproduce the frozen parent state.")
            if isinstance(edited, DrawerRejection):
                raise InvalidGeneratedStart(edited.reason)
            return {"state_sha256": edited.state_sha256, "target": target, "path": str(path),
                    "geometry": asdict(edited)}
        if name == "cheese":
            self.prepare_probe(task, source, name, MILK, parent["state_sha256"])
            return {"state_sha256": parent["state_sha256"], "target": MILK, "path": str(source),
                    "geometry": {"instruction": self.instruction, "goal": self.goal}}

        self._setup(task, source, name, target)
        if name == "milk":
            geometry = self._hand_offset(setting, sign)
        else:
            geometry = self._settled_translation(name, setting, sign)
        state = self.env.save_snapshot(task, path, self.env.model_digest())
        self.prepare_probe(task, path, name, target, state)
        return {"state_sha256": state, "target": target, "path": str(path), "geometry": geometry}

    def goal_status(self) -> list[bool]:
        """Read each native or edited predicate at the current simulator step."""
        return [bool(self.base._eval_predicate(term)) for term in self.goal]

    def attempt(self, solver: SmolVLABackend, task: LiberoTask, name: str, target: str,
                seed: int, *, observe_step=None) -> dict:
        """Run one frozen trial and record the final native subgoals."""
        row = super().attempt(solver, task, name, target, seed, observe_step=observe_step)
        return {**row, "goal_terms": list(self.goal), "goal_status": self.goal_status()}

    def _snapshot_arrays(self):
        return {"snapshot": self.sim.get_state().flatten().copy(),
                "warmstart": self.sim.data.qacc_warmstart.copy(), "control": self.sim.data.ctrl.copy(),
                "gripper": np.stack([robot.gripper.current_action for robot in self.env._env.robots])}

    def prepare_witnesses(self, solver: SmolVLABackend, task: LiberoTask, parent: dict,
                          folder: Path, seeds: list[int]) -> tuple[dict, list[dict]]:
        """Save partial starts from a successful native trajectory with the first subgoal done."""
        name, target = parent["name"], parent["target"]
        self.prepare_probe(task, Path(parent["path"]), name, target, parent["state_sha256"])
        proof, attempts = {}, []
        model = self.env.model_digest()
        model_record = self.env.snapshot_model()
        for seed in seeds:
            snapshots, history = {}, deque(maxlen=10)

            def observe(step, success):
                if success or snapshots:
                    return
                if step % 5 == 0:
                    history.append((step, self._snapshot_arrays()))
                first, second = self.goal_status()
                if first and not second and not any(self.base._check_grasp(self.robot.gripper, obj)
                                                    for obj in self.objects.values()):
                    snapshots["after"] = (step, self._snapshot_arrays())
                    earlier = [(i, state) for i, state in history if i <= step - 20]
                    if earlier:
                        snapshots["earlier"] = earlier[-1]

            row = self.attempt(solver, task, name, target, seed, observe_step=observe)
            attempts.append(row)
            if not row["success"] or "after" not in snapshots:
                continue
            for setting, (step, arrays) in snapshots.items():
                path = folder / f"{parent['id']}-{setting}.npz"
                state = sha256(arrays["snapshot"].tobytes()).hexdigest()
                np.savez_compressed(path, suite=task.suite, task_id=task.task_id, reset_seed=task.reset_seed,
                                    model_sha256=model, **model_record, **arrays)
                self.prepare_probe(task, path, name, target, state)
                if setting == "after" and self.goal_status() != [True, False]:
                    raise RuntimeError("The Long snapshot did not preserve its intermediate goal.")
                proof[setting] = {"state_sha256": state, "target": target, "path": str(path),
                                  "geometry": {"donor_seed": seed, "donor_step": step,
                                               "restored_goal_status": self.goal_status()}}
            break
        return proof, attempts
