import pytest

from tracelab.analysis.predicates import goal_satisfied
from tracelab.tasks.generator import (
    FAMILIES,
    SPLITS,
    build_task,
    build_task_from_id,
    split_seed_start,
    task_ids,
)


@pytest.mark.parametrize("family", FAMILIES)
def test_same_seed_same_task(family):
    a = build_task(family, "train", 42)
    b = build_task(family, "train", 42)
    assert a.model_dump() == b.model_dump()


@pytest.mark.parametrize("family", FAMILIES)
def test_tasks_do_not_start_solved(family):
    for tid in task_ids(family, "train", 50):
        task = build_task_from_id(tid)
        assert not goal_satisfied(task.initial_state, task.goal)


def test_split_seed_ranges_do_not_overlap():
    starts = sorted(split_seed_start(s) for s in SPLITS)
    gaps = [b - a for a, b in zip(starts, starts[1:], strict=False)]
    assert all(g >= 100_000 for g in gaps)
    ids = {tid for s in SPLITS for f in FAMILIES for tid in task_ids(f, s, 100)}
    assert len(ids) == 100 * len(SPLITS) * len(FAMILIES)


def test_bad_task_ids_are_rejected():
    for bad in ["nope", "pick_place/train", "fly/train/1", "pick_place/holdout/1"]:
        with pytest.raises(ValueError):
            build_task_from_id(bad)
