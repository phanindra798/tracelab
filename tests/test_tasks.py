"""Tasks: repeatable, never solved at the start, and never shared between splits."""

import json
import random

import pytest

from tracelab.analysis.predicates import all_satisfied, goal_satisfied
from tracelab.tasks.generator import (
    FAMILIES,
    HELD_OUT_COMBOS,
    MAX_NORMAL_STEPS,
    MIN_STEPS,
    SPLITS,
    _build,
    build_task,
    build_task_from_id,
    combos,
    fingerprint,
    task_ids,
)

NORMAL_SPLITS = [s for s in SPLITS if s != "test_ood"]


def tasks(family, split, n=150):
    return [build_task_from_id(t) for t in task_ids(family, split, n)]


@pytest.mark.parametrize("family", FAMILIES)
def test_same_id_same_task(family):
    first = build_task(family, "train", 42)
    first.initial_state.objects.clear()  # a caller's changes must not leak into the cache
    again = build_task(family, "train", 42)
    assert again.initial_state.objects
    _build.cache_clear()
    assert build_task(family, "train", 42) == again


@pytest.mark.parametrize("family", FAMILIES)
def test_no_task_is_in_two_splits(family):
    prints = {
        s: {fingerprint(t.instruction, t.initial_state) for t in tasks(family, s)} for s in SPLITS
    }
    for a in SPLITS:
        for b in SPLITS:
            assert a == b or not prints[a] & prints[b]


def test_fingerprint_ignores_object_numbers_but_not_the_scene():
    task = build_task("multi_step", "train", 1)
    ids = list(task.initial_state.objects)
    new_ids = dict(zip(ids, random.Random(0).sample(ids, len(ids)), strict=True))
    raw = json.loads(task.initial_state.model_dump_json())
    raw["objects"] = {
        new_ids[i]: o
        | {"id": new_ids[i], "support_id": new_ids.get(o["support_id"], o["support_id"])}
        for i, o in raw["objects"].items()
    }
    renumbered = type(task.initial_state).model_validate(raw)
    original = fingerprint(task.instruction, task.initial_state)
    assert renumbered != task.initial_state
    assert fingerprint(task.instruction, renumbered) == original
    next(iter(renumbered.objects.values())).color = "pink"
    assert fingerprint(task.instruction, renumbered) != original


@pytest.mark.parametrize("family", FAMILIES)
def test_normal_and_ood_tasks_differ_in_kind(family):
    for split in NORMAL_SPLITS:
        for t in tasks(family, split, 50):
            assert MIN_STEPS <= t.oracle_steps <= MAX_NORMAL_STEPS[family]
            assert not combos(t.initial_state, t.goals) & HELD_OUT_COMBOS
    for t in tasks(family, "test_ood", 50):
        assert t.oracle_steps > MAX_NORMAL_STEPS[family]
        assert combos(t.initial_state, t.goals) & HELD_OUT_COMBOS


@pytest.mark.parametrize("family", FAMILIES)
def test_tasks_do_not_start_solved_and_ids_are_neutral(family):
    for t in tasks(family, "val", 50):
        assert not all_satisfied(t.initial_state, t.goals)
        assert all(o.id.startswith("obj_") for o in t.initial_state.objects.values())


def test_bad_task_ids_are_rejected():
    for bad in ["nope", "stack/train", "fly/train/1", "stack/holdout/1", "stack/train/x"]:
        with pytest.raises(ValueError):
            build_task_from_id(bad)


def test_instructions_leave_no_room_for_two_readings():
    # Pilot 1: "on the center pad" was read as true for a cube on top of a cube on that pad, and
    # "close the lid" did not say which box.
    for family in FAMILIES:
        for split in SPLITS:
            for task in tasks(family, split)[:100]:
                text = task.instruction
                pads = sum(g.type == "on_location" for g in task.goals)
                assert text.count("(not on another cube)") == pads
                assert "the lid" not in text
                closed = [g.target for g in task.goals if g.type == "in_closed_container"]
                for box in closed:
                    color = task.initial_state.containers[box].color
                    assert f"close the {color} box" in text


def test_every_pad_and_box_job_has_something_to_do():
    for family in ("pick_place", "container_lid", "multi_step"):
        for split in SPLITS:
            for task in tasks(family, split)[:100]:
                jobs = [g for g in task.goals if g.type in ("on_location", "in_closed_container")]
                assert not any(goal_satisfied(task.initial_state, g) for g in jobs)
                for box in task.initial_state.containers.values():
                    same = f"starts inside the {box.color} box in the {box.color} box"
                    assert same not in task.instruction
                for pad in ("left pad", "center pad", "right pad", "back pad"):
                    assert f"starts on the {pad} directly on the {pad}" not in task.instruction
