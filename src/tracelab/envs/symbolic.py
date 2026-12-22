"""Level 0: SymbolicTabletop.

A pure-Python tabletop world with discrete locations (pads), cubes and lidded boxes. No physics,
so it is fast and runs anywhere. It implements the same RobotEnv interface the physics env
(Level 1) will implement, so the harness does not care which one it uses. The rules of the world
are in `dynamics.py`; faults are added on top by `faults/injector.py`.
"""

from __future__ import annotations

from tracelab.analysis.predicates import all_satisfied
from tracelab.envs.base import ContainerView, ObjectView, Observation, State
from tracelab.envs.dynamics import (
    PHYSICAL_ACTIONS,
    apply_action,
    base_location,
    enclosing_container,
    err,
    is_hidden,
)
from tracelab.skills.schemas import REQUIRED_ARGS, TOOL_NAMES, ToolCall, ToolResult
from tracelab.tasks.generator import TaskSpec, build_task_from_id


class SymbolicTabletop:
    level = 0

    def __init__(self) -> None:
        self._task: TaskSpec | None = None
        self._state: State | None = None
        self._over = False

    def reset(self, task_id: str, seed: int) -> Observation:
        # `seed` is unused here: Level 0 itself is deterministic, only faults are random.
        self._task = build_task_from_id(task_id)
        self._state = self._task.initial_state.model_copy(deep=True)
        self._over = False
        return self.observation()

    @property
    def task(self) -> TaskSpec:
        if self._task is None:
            raise RuntimeError("call reset() first")
        return self._task

    def true_state(self) -> State:
        return self._require_state().model_copy(deep=True)

    def set_true_state(self, state: State) -> None:
        """For the fault injector only: make something different happen in the world."""
        self._state = state.model_copy(deep=True)

    def is_success(self) -> bool:
        return all_satisfied(self._require_state(), self.task.goals)

    def observation(self) -> Observation:
        return observe_state(self._require_state())

    def step(self, tool_call: ToolCall) -> ToolResult:
        if self._over:
            return err("episode_over", "The episode has ended.")
        bad = check_call(tool_call)
        if bad:
            return bad
        if tool_call.name == "observe":
            return ToolResult(ok=True, message="Observation.", data=self.observation().model_dump())
        if tool_call.name in PHYSICAL_ACTIONS:
            return apply_action(self._require_state(), tool_call)
        self._over = True  # done or give_up
        return ToolResult(ok=True, message="Episode ended by the agent.")

    def _require_state(self) -> State:
        if self._state is None:
            raise RuntimeError("call reset() first")
        return self._state


def observe_state(s: State) -> Observation:
    """What a perfect camera sees. Anything inside a closed box is invisible."""
    visible = [o for o in s.objects.values() if not is_hidden(s, o.id)]
    objects = [
        ObjectView(
            id=o.id,
            type=o.type,
            color=o.color,
            position=base_location(s, o.id),
            held=o.support_kind == "gripper",
            inside=enclosing_container(s, o.id),
            on_top_of=o.support_id if o.support_kind == "object" else None,
        )
        for o in visible
    ]
    containers = [
        ContainerView(
            id=c.id,
            type=c.type,
            color=c.color,
            position=c.location,
            is_open=c.is_open,
            contents=sorted(o.id for o in objects if o.inside == c.id) if c.is_open else None,
        )
        for c in s.containers.values()
    ]
    return Observation(
        locations=list(s.locations),
        objects=sorted(objects, key=lambda o: o.id),
        containers=sorted(containers, key=lambda c: c.id),
        gripper_holding=s.holding,
    )


def check_call(call: ToolCall) -> ToolResult | None:
    """An error result if the tool or its arguments are not valid, else None."""
    if call.name not in TOOL_NAMES:
        return err("unknown_tool", f"Unknown tool '{call.name}'.")
    required = REQUIRED_ARGS[call.name]
    missing = [a for a in required if a not in call.args]
    extra = [a for a in call.args if a not in required]
    if missing:
        return err("invalid_args", f"Missing argument(s) for {call.name}: {', '.join(missing)}.")
    if extra:
        return err("invalid_args", f"Unexpected argument(s) for {call.name}: {', '.join(extra)}.")
    for a in required:
        if not isinstance(call.args[a], str):
            return err("invalid_args", f"Argument '{a}' must be a string.")
    return None
