"""Level 0: SymbolicTabletop.

A pure-Python tabletop world with discrete locations (pads), cubes and lidded boxes.
No physics, so it is fast and runs anywhere. It implements the same RobotEnv interface
the physics env (Level 1) will implement, so the harness does not care which one it uses.
"""

from __future__ import annotations

import random

from tracelab.analysis.predicates import base_location, goal_satisfied
from tracelab.envs.base import ContainerView, ObjectView, Observation, State
from tracelab.skills.schemas import REQUIRED_ARGS, TOOL_NAMES, ToolCall, ToolResult
from tracelab.tasks.generator import TaskSpec, build_task_from_id


class SymbolicTabletop:
    level = 0

    def __init__(self) -> None:
        self._task: TaskSpec | None = None
        self._state: State | None = None
        self._over = False
        self.rng = random.Random(0)  # episode randomness (used by fault injection later)

    # ---------- RobotEnv interface ----------

    def reset(self, task_id: str, seed: int) -> Observation:
        self._task = build_task_from_id(task_id)
        self._state = self._task.initial_state.model_copy(deep=True)
        self._over = False
        self.rng = random.Random(seed)
        return self.observation()

    @property
    def task(self) -> TaskSpec:
        if self._task is None:
            raise RuntimeError("call reset() first")
        return self._task

    def true_state(self) -> State:
        return self._require_state().model_copy(deep=True)

    def is_success(self) -> bool:
        return goal_satisfied(self._require_state(), self.task.goal)

    def observation(self) -> Observation:
        s = self._require_state()
        objects: list[ObjectView] = []
        for obj in s.objects.values():
            if obj.support_kind == "container" and not s.containers[obj.support_id].is_open:
                continue  # hidden inside a closed box
            objects.append(
                ObjectView(
                    id=obj.id,
                    type=obj.type,
                    color=obj.color,
                    position=base_location(s, obj.id),
                    held=obj.support_kind == "gripper",
                    inside=obj.support_id if obj.support_kind == "container" else None,
                    on_top_of=obj.support_id if obj.support_kind == "object" else None,
                )
            )
        containers = [
            ContainerView(
                id=c.id,
                type=c.type,
                color=c.color,
                position=c.location,
                is_open=c.is_open,
                contents=(
                    sorted(
                        o.id
                        for o in s.objects.values()
                        if o.support_kind == "container" and o.support_id == c.id
                    )
                    if c.is_open
                    else None
                ),
            )
            for c in s.containers.values()
        ]
        return Observation(
            locations=list(s.locations),
            objects=sorted(objects, key=lambda o: o.id),
            containers=sorted(containers, key=lambda c: c.id),
            gripper_holding=s.holding,
        )

    def step(self, tool_call: ToolCall) -> ToolResult:
        if self._over:
            return _err("episode_over", "The episode has ended.")
        name, args = tool_call.name, tool_call.args
        if name not in TOOL_NAMES:
            return _err("unknown_tool", f"Unknown tool '{name}'.")
        bad = _check_args(name, args)
        if bad:
            return _err("invalid_args", bad)
        if name == "observe":
            return ToolResult(ok=True, message="Observation.", data=self.observation().model_dump())
        if name == "done":
            self._over = True
            return ToolResult(ok=True, message="Episode ended by the agent.")
        handler = {
            "pick": self._pick,
            "place": self._place,
            "open": self._open,
            "close": self._close,
        }[name]
        return handler(**args)

    # ---------- actions ----------

    def _pick(self, object_id: str) -> ToolResult:
        s = self._require_state()
        obj = s.objects.get(object_id)
        if obj is None:
            return _err("unknown_object", f"No object '{object_id}'.")
        if s.holding is not None:
            return _err("gripper_full", f"The gripper is already holding '{s.holding}'.")
        if obj.support_kind == "container" and not s.containers[obj.support_id].is_open:
            return _err("container_closed", f"'{object_id}' is inside a closed container.")
        blocker = self._object_on_top_of(object_id)
        if blocker:
            return _err("object_blocked", f"'{blocker}' is on top of '{object_id}'.")
        obj.support_kind, obj.support_id = "gripper", None
        s.holding = object_id
        return ToolResult(ok=True, message=f"Picked '{object_id}'.")

    def _place(self, object_id: str, target: str) -> ToolResult:
        s = self._require_state()
        if s.holding != object_id:
            return _err("not_holding", f"The gripper is not holding '{object_id}'.")
        obj = s.objects[object_id]
        if target in s.locations:
            obj.support_kind, obj.support_id = "location", target
        elif target in s.containers:
            if not s.containers[target].is_open:
                return _err("container_closed", f"Container '{target}' is closed.")
            obj.support_kind, obj.support_id = "container", target
        elif target in s.objects:
            if target == object_id:
                return _err("invalid_args", "Cannot place an object on itself.")
            tgt = s.objects[target]
            if tgt.support_kind == "gripper":
                return _err("target_occupied", f"'{target}' is in the gripper.")
            if tgt.support_kind == "container" and not s.containers[tgt.support_id].is_open:
                return _err("container_closed", f"'{target}' is inside a closed container.")
            if self._object_on_top_of(target):
                return _err("target_occupied", f"Something is already on top of '{target}'.")
            obj.support_kind, obj.support_id = "object", target
        else:
            return _err("unknown_target", f"No location, container or object '{target}'.")
        s.holding = None
        return ToolResult(ok=True, message=f"Placed '{object_id}' on/in '{target}'.")

    def _open(self, container_id: str) -> ToolResult:
        return self._set_lid(container_id, open_=True)

    def _close(self, container_id: str) -> ToolResult:
        return self._set_lid(container_id, open_=False)

    def _set_lid(self, container_id: str, open_: bool) -> ToolResult:
        s = self._require_state()
        c = s.containers.get(container_id)
        if c is None:
            return _err("unknown_container", f"No container '{container_id}'.")
        if s.holding is not None:
            return _err("gripper_full", "The gripper must be empty to move a lid.")
        if c.is_open == open_:
            code = "already_open" if open_ else "already_closed"
            return _err(code, f"'{container_id}' is already {'open' if open_ else 'closed'}.")
        c.is_open = open_
        return ToolResult(ok=True, message=f"{'Opened' if open_ else 'Closed'} '{container_id}'.")

    # ---------- helpers ----------

    def _object_on_top_of(self, object_id: str) -> str | None:
        for o in self._require_state().objects.values():
            if o.support_kind == "object" and o.support_id == object_id:
                return o.id
        return None

    def _require_state(self) -> State:
        if self._state is None:
            raise RuntimeError("call reset() first")
        return self._state


def _err(code: str, message: str) -> ToolResult:
    return ToolResult(ok=False, message=message, error_code=code)


def _check_args(name: str, args: dict) -> str | None:
    required = REQUIRED_ARGS[name]
    missing = [a for a in required if a not in args]
    if missing:
        return f"Missing argument(s) for {name}: {', '.join(missing)}."
    extra = [a for a in args if a not in required]
    if extra:
        return f"Unexpected argument(s) for {name}: {', '.join(extra)}."
    for a in required:
        if not isinstance(args[a], str):
            return f"Argument '{a}' must be a string."
    return None
