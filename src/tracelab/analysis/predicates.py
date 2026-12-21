"""Success predicates. They read ONLY the true state, never the agent's claims."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from tracelab.envs.base import State


class Goal(BaseModel):
    type: Literal["on_location", "in_closed_container"]
    object: str
    target: str  # location id or container id


def base_location(state: State, object_id: str) -> str | None:
    """The location an object ultimately rests on (following stacks and containers)."""
    seen: set[str] = set()
    obj = state.objects[object_id]
    while obj.support_kind == "object":
        if obj.id in seen:  # defensive: a cycle would be an env bug
            return None
        seen.add(obj.id)
        obj = state.objects[obj.support_id]  # type: ignore[index]
    if obj.support_kind == "location":
        return obj.support_id
    if obj.support_kind == "container":
        return state.containers[obj.support_id].location  # type: ignore[index]
    return None  # in the gripper


def goal_satisfied(state: State, goal: Goal) -> bool:
    obj = state.objects.get(goal.object)
    if obj is None:
        return False
    if goal.type == "on_location":
        # Directly on the location (not stacked on something else, not held).
        return obj.support_kind == "location" and obj.support_id == goal.target
    if goal.type == "in_closed_container":
        container = state.containers.get(goal.target)
        return (
            container is not None
            and obj.support_kind == "container"
            and obj.support_id == goal.target
            and not container.is_open
        )
    return False
