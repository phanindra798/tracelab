"""The rules of the tabletop world, as plain functions on a `State`.

Kept apart from the environment class so that the same rules serve the environment, the fault
injector and the planner that measures how long a task is.
"""

from __future__ import annotations

from tracelab.envs.base import State
from tracelab.skills.schemas import ToolCall, ToolResult

PHYSICAL_ACTIONS = ("pick", "place", "open", "close")


def object_on_top_of(state: State, object_id: str) -> str | None:
    for o in state.objects.values():
        if o.support_kind == "object" and o.support_id == object_id:
            return o.id
    return None


def _bottom_support(state: State, object_id: str) -> tuple[str, str | None]:
    """Follow a stack down to what carries it: a location, a container or the gripper."""
    obj = state.objects[object_id]
    for _ in range(len(state.objects)):
        if obj.support_kind != "object":
            return obj.support_kind, obj.support_id
        obj = state.objects[obj.support_id]  # type: ignore[index]
    raise ValueError(f"support cycle at '{object_id}'")  # would be an env bug


def base_location(state: State, object_id: str) -> str | None:
    """The location an object ultimately rests on (None if it is in the gripper)."""
    kind, support = _bottom_support(state, object_id)
    if kind == "location":
        return support
    return state.containers[support].location if kind == "container" else None  # type: ignore[index]


def enclosing_container(state: State, object_id: str) -> str | None:
    """The container an object is in, directly or on top of something in it."""
    kind, support = _bottom_support(state, object_id)
    return support if kind == "container" else None


def is_hidden(state: State, object_id: str) -> bool:
    box = enclosing_container(state, object_id)
    return box is not None and not state.containers[box].is_open


def apply_action(state: State, call: ToolCall) -> ToolResult:
    """Apply one physical action to `state` in place. On an error, nothing changes."""
    handler = {"pick": _pick, "place": _place, "open": _open, "close": _close}[call.name]
    return handler(state, **call.args)


def _pick(s: State, object_id: str) -> ToolResult:
    if s.holding is not None:
        return err("gripper_full", f"The gripper is already holding '{s.holding}'.")
    # Same answer for "does not exist" and "hidden in a closed box": never reveal hidden facts.
    if object_id not in s.objects or is_hidden(s, object_id):
        return err("unknown_object", f"No visible object '{object_id}'.")
    blocker = object_on_top_of(s, object_id)
    if blocker:
        return err("object_blocked", f"'{blocker}' is on top of '{object_id}'.")
    obj = s.objects[object_id]
    obj.support_kind, obj.support_id = "gripper", None
    s.holding = object_id
    return ToolResult(ok=True, message=f"Picked '{object_id}'.")


def _place(s: State, object_id: str, target: str) -> ToolResult:
    if s.holding != object_id:
        return err("not_holding", f"The gripper is not holding '{object_id}'.")
    if target == object_id:
        return err("invalid_args", "Cannot place an object on itself.")
    obj = s.objects[object_id]
    if target in s.locations:
        obj.support_kind = "location"
    elif target in s.containers:
        if not s.containers[target].is_open:
            return err("container_closed", f"Container '{target}' is closed.")
        obj.support_kind = "container"
    elif target in s.objects and not is_hidden(s, target):
        if object_on_top_of(s, target):
            return err("target_occupied", f"Something is already on top of '{target}'.")
        obj.support_kind = "object"
    else:
        return err("unknown_target", f"No visible location, container or object '{target}'.")
    obj.support_id = target
    s.holding = None
    return ToolResult(ok=True, message=f"Placed '{object_id}' on/in '{target}'.")


def _open(s: State, container_id: str) -> ToolResult:
    return _set_lid(s, container_id, open_=True)


def _close(s: State, container_id: str) -> ToolResult:
    return _set_lid(s, container_id, open_=False)


def _set_lid(s: State, container_id: str, open_: bool) -> ToolResult:
    c = s.containers.get(container_id)
    if c is None:
        return err("unknown_container", f"No container '{container_id}'.")
    if s.holding is not None:
        return err("gripper_full", "The gripper must be empty to move a lid.")
    if c.is_open == open_:
        code, word = ("already_open", "open") if open_ else ("already_closed", "closed")
        return err(code, f"'{container_id}' is already {word}.")
    c.is_open = open_
    return ToolResult(ok=True, message=f"{'Opened' if open_ else 'Closed'} '{container_id}'.")


def err(code: str, message: str) -> ToolResult:
    return ToolResult(ok=False, message=message, error_code=code)
