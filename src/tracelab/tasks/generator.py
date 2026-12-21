"""Seeded task generation.

A task id looks like `pick_place/train/7`: family / split / scene seed.
The same id always produces the same scene, instruction and goal (determinism).
"""

from __future__ import annotations

import random
from pathlib import Path

import yaml
from pydantic import BaseModel

from tracelab.analysis.predicates import Goal, goal_satisfied
from tracelab.envs.base import ContainerState, ObjectState, State

CUBE_COLORS = ["red", "blue", "green", "yellow", "purple", "orange"]
BOX_COLORS = ["gray", "brown", "white"]
LOCATIONS = ["left_pad", "center_pad", "right_pad", "back_pad"]

FAMILIES = ["pick_place", "container_lid"]  # F2, F3, F5 come next
SPLITS = ["train", "val", "test"]

_DEFAULT_SPLIT_STARTS = {"train": 0, "val": 100_000, "test": 200_000}
_SPLITS_FILE = Path(__file__).resolve().parents[3] / "tasks" / "splits.yaml"


class TaskSpec(BaseModel):
    task_id: str
    family: str
    split: str
    seed: int
    instruction: str
    goal: Goal
    initial_state: State


def split_seed_start(split: str) -> int:
    starts = _DEFAULT_SPLIT_STARTS
    if _SPLITS_FILE.exists():
        data = yaml.safe_load(_SPLITS_FILE.read_text()) or {}
        starts = {k: int(v["seed_start"]) for k, v in data.get("splits", {}).items()}
    if split not in starts:
        raise ValueError(f"Unknown split '{split}'.")
    return starts[split]


def task_ids(family: str, split: str, n: int) -> list[str]:
    """The first n task ids of a family in a split (fixed, reproducible)."""
    start = split_seed_start(split)
    return [f"{family}/{split}/{start + i}" for i in range(n)]


def build_task_from_id(task_id: str) -> TaskSpec:
    try:
        family, split, seed = task_id.split("/")
        return build_task(family, split, int(seed))
    except ValueError as e:
        raise ValueError(f"Bad task id '{task_id}' (expected family/split/seed).") from e


def build_task(family: str, split: str, seed: int) -> TaskSpec:
    if family not in FAMILIES:
        raise ValueError(f"Unknown family '{family}'. Known: {FAMILIES}")
    if split not in SPLITS:
        raise ValueError(f"Unknown split '{split}'.")
    rng = random.Random(f"{family}:{seed}")  # string seed: stable across Python runs
    builder = {"pick_place": _pick_place, "container_lid": _container_lid}[family]
    state, goal, instruction = builder(rng)
    if goal_satisfied(state, goal):  # a task must not start already solved
        raise AssertionError(f"Generated a pre-solved task: {family}/{split}/{seed}")
    return TaskSpec(
        task_id=f"{family}/{split}/{seed}",
        family=family,
        split=split,
        seed=seed,
        instruction=instruction,
        goal=goal,
        initial_state=state,
    )


# ---------- families ----------


def _cubes(rng: random.Random, n: int) -> dict[str, ObjectState]:
    colors = rng.sample(CUBE_COLORS, n)
    return {
        f"cube_{c}": ObjectState(
            id=f"cube_{c}",
            type="cube",
            color=c,
            support_kind="location",
            support_id=rng.choice(LOCATIONS),
        )
        for c in colors
    }


def _pick_place(rng: random.Random) -> tuple[State, Goal, str]:
    """F1: put one cube on a given pad."""
    objects = _cubes(rng, rng.randint(2, 4))
    target_obj = rng.choice(sorted(objects))
    current = objects[target_obj].support_id
    target_loc = rng.choice([loc for loc in LOCATIONS if loc != current])
    state = State(locations=list(LOCATIONS), objects=objects, containers={})
    goal = Goal(type="on_location", object=target_obj, target=target_loc)
    color = objects[target_obj].color
    instruction = f"Put the {color} cube on the {_pretty(target_loc)}."
    return state, goal, instruction


def _container_lid(rng: random.Random) -> tuple[State, Goal, str]:
    """F4: open a box, put a cube inside, close the lid."""
    objects = _cubes(rng, rng.randint(2, 3))
    box_colors = rng.sample(BOX_COLORS, rng.randint(1, 2))
    box_locs = rng.sample(LOCATIONS, len(box_colors))
    containers = {
        f"box_{c}": ContainerState(
            id=f"box_{c}", type="box", color=c, location=loc, is_open=False
        )
        for c, loc in zip(box_colors, box_locs, strict=True)
    }
    target_obj = rng.choice(sorted(objects))
    target_box = rng.choice(sorted(containers))
    state = State(locations=list(LOCATIONS), objects=objects, containers=containers)
    goal = Goal(type="in_closed_container", object=target_obj, target=target_box)
    instruction = (
        f"Put the {objects[target_obj].color} cube in the "
        f"{containers[target_box].color} box and close the lid."
    )
    return state, goal, instruction


def _pretty(location_id: str) -> str:
    return location_id.replace("_", " ")
