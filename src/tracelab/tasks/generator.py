"""Seeded task generation with splits that cannot overlap.

A task id looks like `stack/val/7`: family / split / index. The same id always gives the same
scene, instruction and goals. How the splits are kept apart:

- Each candidate task gets a fingerprint (instruction + start scene, ignoring object ids). A hash
  of the fingerprint decides its split, so the same task can never be in two splits.
- `test_ood` is different in kind: longer than any normal task of its family AND containing a
  held-out combination, such as a purple cube going into a box. Other splits never contain those.
"""

from __future__ import annotations

import hashlib
import json
import random
from functools import lru_cache

from pydantic import BaseModel

from tracelab.analysis.predicates import Goal
from tracelab.envs.base import State
from tracelab.envs.dynamics import object_on_top_of
from tracelab.tasks.families import FAMILY_BUILDERS, Candidate
from tracelab.tasks.planner import plan_length

FAMILIES = list(FAMILY_BUILDERS)
SPLITS = ["train", "val", "test_iid", "test_ood"]

# Share of normal tasks per split, in percent of the hash space.
_SPLIT_BUCKETS = {"train": range(0, 70), "val": range(70, 80), "test_iid": range(80, 100)}

# (cube color, kind of destination) pairs that appear only in test_ood.
HELD_OUT_COMBOS = {("purple", "box"), ("orange", "pad"), ("yellow", "cube")}

# Normal tasks need between 3 steps and this many, spread evenly. test_ood tasks are longer.
MIN_STEPS = 3
MAX_NORMAL_STEPS = {
    "pick_place": 6,
    "sort_by_color": 10,
    "stack": 8,
    "container_lid": 8,
    "multi_step": 10,
}
_MAX_STEPS = 24  # upper limit for any task


class TaskSpec(BaseModel):
    task_id: str
    family: str
    split: str
    seed: int  # the index in the task id
    instruction: str
    goals: list[Goal]
    initial_state: State
    oracle_steps: int  # planner actions needed, without the final `done`

    @property
    def step_budget(self) -> int:
        """Enough for a careful agent under `high` faults: the scripted careful policy finishes
        99%+ of episodes within it (see ADR 0004)."""
        return 4 * self.oracle_steps + 10


def task_ids(family: str, split: str, n: int) -> list[str]:
    """The first n task ids of a family in a split (fixed, reproducible)."""
    return [f"{family}/{split}/{i}" for i in range(n)]


def build_task_from_id(task_id: str) -> TaskSpec:
    parts = task_id.split("/")
    if len(parts) != 3 or not parts[2].isdigit():
        raise ValueError(f"Bad task id '{task_id}' (expected family/split/index).")
    return build_task(parts[0], parts[1], int(parts[2]))


def build_task(family: str, split: str, seed: int) -> TaskSpec:
    if family not in FAMILIES:
        raise ValueError(f"Unknown family '{family}'. Known: {FAMILIES}")
    if split not in SPLITS:
        raise ValueError(f"Unknown split '{split}'. Known: {SPLITS}")
    return _build(family, split, seed).model_copy(deep=True)  # callers may change the state


@lru_cache(maxsize=4096)
def _build(family: str, split: str, seed: int) -> TaskSpec:
    # String seeds are stable across Python runs. Try candidates until one fits the split.
    rng = random.Random(f"{family}:{split}:{seed}")
    # Pick the length first: random scenes alone would give almost only short tasks.
    length = None if split == "test_ood" else rng.randint(MIN_STEPS, MAX_NORMAL_STEPS[family])
    for _ in range(50_000):
        cand = FAMILY_BUILDERS[family](rng, hard=split == "test_ood")
        if cand is None or not _belongs_to(cand, split):  # cheap checks before planning
            continue
        steps = plan_length(cand.state, cand.goals)
        if steps is None:
            continue
        if steps == length or (length is None and MAX_NORMAL_STEPS[family] < steps <= _MAX_STEPS):
            return TaskSpec(
                task_id=f"{family}/{split}/{seed}",
                family=family,
                split=split,
                seed=seed,
                instruction=cand.instruction,
                goals=cand.goals,
                initial_state=cand.state,
                oracle_steps=steps,
            )
    raise RuntimeError(f"No task found for {family}/{split}/{seed}")


def _belongs_to(cand: Candidate, split: str) -> bool:
    held_out = bool(combos(cand.state, cand.goals) & HELD_OUT_COMBOS)
    if split == "test_ood" or held_out:
        return held_out and split == "test_ood"
    digest = hashlib.sha256(fingerprint(cand.instruction, cand.state).encode()).hexdigest()
    return int(digest, 16) % 100 in _SPLIT_BUCKETS[split]


def combos(state: State, goals: list[Goal]) -> set[tuple[str, str]]:
    """Which (cube color, destination kind) pairs a task asks for."""
    kind = {"on_location": "pad", "on_object": "cube"}
    return {(state.objects[g.object].color, kind.get(g.type, "box")) for g in goals}


def fingerprint(instruction: str, state: State) -> str:
    """Identifies a task regardless of how its objects happen to be numbered."""

    def column(object_id: str) -> list[str]:  # colors from this cube upwards
        above = object_on_top_of(state, object_id)
        return [state.objects[object_id].color] + (column(above) if above else [])

    def columns_on(kind: str, support_id: str) -> list[list[str]]:
        return sorted(
            column(o.id)
            for o in state.objects.values()
            if o.support_kind == kind and o.support_id == support_id
        )

    scene = {
        "pads": {loc: columns_on("location", loc) for loc in state.locations},
        "boxes": sorted(
            [c.color, c.location, c.is_open, columns_on("container", c.id)]
            for c in state.containers.values()
        ),
    }
    return json.dumps([instruction, scene], sort_keys=True)
