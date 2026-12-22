"""A simple planner: given a full `State` and the goals, what is the next useful action?

It fixes the first goal that does not hold yet, and looks again after every action. Used by the
oracle (on the true state), by the careful policy (on what it has observed) and to measure how
many steps a task needs.
"""

from __future__ import annotations

from tracelab.analysis.predicates import Goal, goal_satisfied
from tracelab.envs.base import State
from tracelab.envs.dynamics import (
    apply_action,
    enclosing_container,
    is_hidden,
    object_on_top_of,
)
from tracelab.skills.schemas import ToolCall


def next_action(s: State, goals: list[Goal]) -> ToolCall | None:
    """The next action, or None if every goal holds."""
    goal = next((g for g in goals if not goal_satisfied(s, g)), None)
    if goal is None:
        return None
    prepare = _prepare_target(s, goal)
    if s.holding is not None:
        if s.holding == goal.object and prepare is None:
            return _place(goal.object, goal.target)
        return _place(s.holding, s.locations[0])  # put it down to free the gripper
    return prepare or _reach(s, goal.object)


def plan_length(state: State, goals: list[Goal], limit: int = 100) -> int | None:
    """Number of actions the planner needs, without the final `done`. None = not solved."""
    s = state.model_copy(deep=True)
    for n in range(limit):
        action = next_action(s, goals)
        if action is None:
            return n
        if not apply_action(s, action).ok:
            return None
    return None


def _prepare_target(s: State, goal: Goal) -> ToolCall | None:
    """What must happen before the object can go to its target (needs an empty gripper)."""
    if goal.type == "on_location":
        return None
    if goal.type == "on_object":
        if is_hidden(s, goal.target):
            return _lid("open", enclosing_container(s, goal.target))
        blocker = object_on_top_of(s, goal.target)
        return _pick_top(s, blocker) if blocker else None
    if enclosing_container(s, goal.object) == goal.target:
        return _lid("close", goal.target)
    return None if s.containers[goal.target].is_open else _lid("open", goal.target)


def _reach(s: State, object_id: str) -> ToolCall:
    if is_hidden(s, object_id):
        return _lid("open", enclosing_container(s, object_id))
    return _pick_top(s, object_id)


def _pick_top(s: State, object_id: str) -> ToolCall:
    """Pick the object, or whatever is on top of its stack."""
    top = object_id
    while (above := object_on_top_of(s, top)) is not None:
        top = above
    return ToolCall(name="pick", args={"object_id": top})


def _place(object_id: str, target: str) -> ToolCall:
    return ToolCall(name="place", args={"object_id": object_id, "target": target})


def _lid(name: str, container_id: str | None) -> ToolCall:
    return ToolCall(name=name, args={"container_id": container_id})
