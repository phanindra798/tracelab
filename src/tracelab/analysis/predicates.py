"""Success predicates. They read ONLY the true state, never the agent's claims."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from tracelab.envs.base import State
from tracelab.envs.dynamics import enclosing_container


class Goal(BaseModel):
    """One condition. A task succeeds when all of its goals hold at the same time."""

    type: Literal["on_location", "on_object", "in_container", "in_closed_container"]
    object: str
    target: str  # location, object or container id


def goal_satisfied(state: State, goal: Goal) -> bool:
    obj = state.objects.get(goal.object)
    if obj is None:
        return False
    if goal.type == "on_location":  # directly on it: not stacked, not held
        return obj.support_kind == "location" and obj.support_id == goal.target
    if goal.type == "on_object":
        return obj.support_kind == "object" and obj.support_id == goal.target
    if enclosing_container(state, goal.object) != goal.target:
        return False
    return goal.type == "in_container" or not state.containers[goal.target].is_open


def all_satisfied(state: State, goals: list[Goal]) -> bool:
    return all(goal_satisfied(state, g) for g in goals)
