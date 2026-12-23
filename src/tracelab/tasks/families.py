"""The five task families. Each builder makes one random candidate task, or None if the random
draw did not work out (the generator then tries again).

Object ids are neutral (`obj_3`), so the agent must observe to learn which cube is red.
Objects may be stacked or start inside closed boxes. `hard=True` makes longer tasks (test_ood).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from tracelab.analysis.predicates import Goal, goal_satisfied
from tracelab.envs.base import ContainerState, ObjectState, State
from tracelab.envs.dynamics import base_location, enclosing_container, object_on_top_of

CUBE_COLORS = ["red", "blue", "green", "yellow", "purple", "orange"]
BOX_COLORS = ["gray", "brown", "white"]
LOCATIONS = ["left_pad", "center_pad", "right_pad", "back_pad"]


@dataclass
class Candidate:
    state: State
    goals: list[Goal]
    instruction: str


def pick_place(rng: random.Random, hard: bool) -> Candidate | None:
    """F1: put one cube on a pad."""
    s = _scene(rng, _colors(rng, rng.randint(6, 8) if hard else rng.randint(3, 6)), hard=hard)
    obj = _most_buried(s) if hard else rng.choice(sorted(s.objects))
    return _combine(s, [_move_to_pad(rng, s, obj)])


def sort_by_color(rng: random.Random, hard: bool) -> Candidate | None:
    """F2: all cubes of color A in one box, all of color B in another."""
    a, b, *others = rng.sample(CUBE_COLORS, len(CUBE_COLORS))
    n = (lambda: rng.randint(3, 4)) if hard else (lambda: rng.randint(1, 2))
    colors = [a] * n() + [b] * n() + others[: rng.randint(0, 2)]
    s = _scene(rng, colors, n_boxes=2, hard=hard)
    box_a, box_b = rng.sample(sorted(s.containers), 2)
    goals = [
        Goal(type="in_container", object=o.id, target=box)
        for color, box in ((a, box_a), (b, box_b))
        for o in s.objects.values()
        if o.color == color
    ]
    text = f"Put every {a} cube in the {_box(s, box_a)} and every {b} cube in the {_box(s, box_b)}."
    return Candidate(s, goals, text)


def stack(rng: random.Random, hard: bool) -> Candidate | None:
    """F3: build a tower in a given order."""
    height = rng.randint(4, 5) if hard else rng.randint(2, 3)
    colors = rng.sample(CUBE_COLORS, min(6, height + rng.randint(0, 2)))
    s = _scene(rng, colors, hard=hard)
    tower = rng.sample(sorted(s.objects), height)  # bottom first
    return _combine(s, [_build_tower(s, tower)])


def container_lid(rng: random.Random, hard: bool) -> Candidate | None:
    """F4: put a cube in a box and close the lid."""
    colors = _colors(rng, rng.randint(6, 8) if hard else rng.randint(2, 5))
    s = _scene(rng, colors, n_boxes=2 if hard else rng.randint(1, 2), hard=hard)
    obj = _most_buried(s) if hard else rng.choice(sorted(s.objects))
    return _combine(s, [_put_away(rng, s, obj)])


def multi_step(rng: random.Random, hard: bool) -> Candidate | None:
    """F5: two or three (hard: four) different jobs in one instruction."""
    colors = _colors(rng, rng.randint(6, 8) if hard else rng.randint(4, 6))
    s = _scene(rng, colors, n_boxes=2, hard=hard)
    free = rng.sample(sorted(s.objects), len(s.objects))  # each cube is used in one job only
    parts = []
    for job in rng.choices(["pad", "box", "tower"], k=4 if hard else rng.randint(2, 3)):
        need = 2 if job == "tower" else 1
        if len(free) < need:
            return None
        objs = [free.pop() for _ in range(need)]
        if job == "pad":
            parts.append(_move_to_pad(rng, s, objs[0]))
        elif job == "box":
            parts.append(_put_away(rng, s, objs[0]))
        else:
            parts.append(_build_tower(s, objs))
    return _combine(s, parts)


FAMILY_BUILDERS = {
    "pick_place": pick_place,
    "sort_by_color": sort_by_color,
    "stack": stack,
    "container_lid": container_lid,
    "multi_step": multi_step,
}


# ---------- jobs: goals + the sentence that asks for them ----------

Job = tuple[list[Goal], str] | None


def _move_to_pad(rng: random.Random, s: State, obj: str) -> Job:
    pad = rng.choice(s.locations)
    goal = Goal(type="on_location", object=obj, target=pad)
    name = _describe(rng, s, obj, target=pad)
    if name is None or goal_satisfied(s, goal):  # nothing to do is not a job
        return None
    # A cube on top of a cube on this pad also counts as "on the pad" in everyday language.
    text = f"put {name} directly on the {pretty(pad)} (not on another cube)"
    return [goal], text


def _put_away(rng: random.Random, s: State, obj: str) -> Job:
    box = rng.choice(sorted(s.containers))
    goal = Goal(type="in_closed_container", object=obj, target=box)
    name = _describe(rng, s, obj, target=box)
    if name is None or goal_satisfied(s, goal):
        return None
    # Not "close the lid": with two boxes it would be unclear which one.
    text = f"put {name} in the {_box(s, box)} and close the {_box(s, box)}"
    return [goal], text


def _build_tower(s: State, tower: list[str]) -> Job:
    names = [_unique_color(s, o) for o in tower]
    if not all(names):
        return None
    goals = [
        Goal(type="on_object", object=above, target=below)
        for below, above in zip(tower, tower[1:], strict=False)
    ]
    text = "stack " + " and ".join(
        f"{above} directly on {below}" for below, above in zip(names, names[1:], strict=False)
    )
    return goals, text


def _combine(s: State, jobs: list[Job]) -> Candidate | None:
    if any(j is None for j in jobs):
        return None
    goals = [g for j in jobs for g in j[0]]  # type: ignore[index]
    texts = [j[1] for j in jobs]  # type: ignore[index]
    if len(texts) == 1:
        text = texts[0][0].upper() + texts[0][1:] + "."
    else:
        text = "Do all of these: " + "; ".join(f"({i}) {t}" for i, t in enumerate(texts, 1)) + "."
    return Candidate(s, goals, text)


# ---------- naming things ----------


def pretty(location_id: str) -> str:
    return location_id.replace("_", " ")


def _box(s: State, box_id: str) -> str:
    return f"{s.containers[box_id].color} box"  # box colors are unique in a scene


def _unique_color(s: State, obj_id: str) -> str | None:
    color = s.objects[obj_id].color
    same = [o for o in s.objects.values() if o.color == color]
    return f"the {color} cube" if len(same) == 1 else None


def _describe(rng: random.Random, s: State, obj_id: str, target: str) -> str | None:
    """A phrase that fits exactly one cube in the start scene, or None.

    Never names the target as the starting place ("put the cube that starts in the box in the box").
    """
    options = []
    if by_color := _unique_color(s, obj_id):
        options.append(by_color)
    box = enclosing_container(s, obj_id)
    if box:
        if box != target and sum(enclosing_container(s, o) == box for o in s.objects) == 1:
            options.append(f"the cube that starts inside the {_box(s, box)}")
    else:
        pad = base_location(s, obj_id)
        on_pad = [
            o for o in s.objects if base_location(s, o) == pad and enclosing_container(s, o) is None
        ]
        if pad != target and len(on_pad) == 1:
            options.append(f"the cube that starts on the {pretty(pad)}")  # type: ignore[arg-type]
    return rng.choice(options) if options else None


# ---------- scenes ----------


def _colors(rng: random.Random, n: int) -> list[str]:
    return [rng.choice(CUBE_COLORS) for _ in range(n)]


def _scene(
    rng: random.Random, colors: list[str], n_boxes: int | None = None, hard: bool = False
) -> State:
    """Random scene: cubes on pads, on each other, or inside boxes (often closed)."""
    n_boxes = rng.randint(0, 2) if n_boxes is None else n_boxes
    p_stack, p_box = (0.6, 0.15) if hard else (0.45, 0.2)
    s = State(locations=list(LOCATIONS), objects={}, containers={})
    box_locations = rng.sample(LOCATIONS, n_boxes)
    for i, (color, loc) in enumerate(
        zip(rng.sample(BOX_COLORS, n_boxes), box_locations, strict=True), 1
    ):
        s.containers[f"box_{i}"] = ContainerState(
            id=f"box_{i}", type="box", color=color, location=loc, is_open=rng.random() < 0.25
        )
    colors = rng.sample(colors, len(colors))  # ids must not hint at the color
    numbers = rng.sample(range(1, len(colors) + 1), len(colors))
    for color, number in zip(colors, numbers, strict=True):
        tops = [o for o in sorted(s.objects) if object_on_top_of(s, o) is None]
        roll = rng.random()
        if tops and roll < p_stack:
            kind, support = "object", rng.choice(tops)
        elif s.containers and roll < p_stack + p_box:
            kind, support = "container", rng.choice(sorted(s.containers))
        else:
            kind, support = "location", rng.choice(LOCATIONS)
        oid = f"obj_{number}"
        s.objects[oid] = ObjectState(
            id=oid, type="cube", color=color, support_kind=kind, support_id=support
        )
    return s


def _most_buried(s: State) -> str:
    def depth(object_id: str) -> int:
        above = object_on_top_of(s, object_id)
        return 0 if above is None else 1 + depth(above)

    return max(sorted(s.objects), key=depth)
