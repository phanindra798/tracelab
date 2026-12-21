"""Scripted oracle: the performance CEILING.

The oracle is privileged: it reads the TRUE state, which no agent may do. Its two jobs:
1. prove every generated task is solvable (tests require 100% success),
2. give an upper bound for comparisons (and later, demonstrations for training).
"""

from __future__ import annotations

from tracelab.envs.base import State
from tracelab.envs.symbolic import SymbolicTabletop
from tracelab.policies.base import PolicyOutput
from tracelab.skills.schemas import ToolCall, ToolResult


class OraclePolicy:
    name = "oracle"
    provider = "scripted"
    model = "oracle"
    temperature = 0.0
    prompt_version = "-"

    def __init__(self, env: SymbolicTabletop) -> None:
        self.env = env

    def reset(self, instruction: str) -> None:  # the oracle reads the goal directly
        pass

    def act(self, last_results: list[ToolResult]) -> PolicyOutput:
        if self.env.is_success():
            return PolicyOutput(tool_calls=[ToolCall(name="done", args={"summary": "Goal met."})])
        state = self.env.true_state()
        return PolicyOutput(tool_calls=[_next_action(state, self.env.task.goal)])


def _next_action(s: State, goal) -> ToolCall:
    obj = s.objects[goal.object]

    # 1. Free the gripper if it holds the wrong object.
    if s.holding is not None and s.holding != goal.object:
        return _place(s.holding, _spare_location(s, avoid=goal.target))

    if goal.type == "in_closed_container":
        box = s.containers[goal.target]
        in_box = obj.support_kind == "container" and obj.support_id == goal.target
        if in_box:  # inside: just close the lid
            return ToolCall(name="close", args={"container_id": goal.target})
        if s.holding == goal.object:
            if not box.is_open:  # need a free gripper to open: put the cube down first
                return _place(goal.object, _spare_location(s, avoid=None))
            return _place(goal.object, goal.target)
        if not box.is_open:
            return ToolCall(name="open", args={"container_id": goal.target})
    else:  # on_location
        if s.holding == goal.object:
            return _place(goal.object, goal.target)

    # 2. Make the target object reachable, then pick it.
    if obj.support_kind == "container" and not s.containers[obj.support_id].is_open:
        return ToolCall(name="open", args={"container_id": obj.support_id})
    blocker = _on_top_of(s, goal.object)
    if blocker:
        return ToolCall(name="pick", args={"object_id": _top_of_stack(s, blocker)})
    return ToolCall(name="pick", args={"object_id": goal.object})


def _place(object_id: str, target: str) -> ToolCall:
    return ToolCall(name="place", args={"object_id": object_id, "target": target})


def _on_top_of(s: State, object_id: str) -> str | None:
    for o in s.objects.values():
        if o.support_kind == "object" and o.support_id == object_id:
            return o.id
    return None


def _top_of_stack(s: State, object_id: str) -> str:
    top = object_id
    while (above := _on_top_of(s, top)) is not None:
        top = above
    return top


def _spare_location(s: State, avoid: str | None) -> str:
    for loc in s.locations:
        if loc != avoid:
            return loc
    return s.locations[0]
