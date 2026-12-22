"""Shared data models and the RobotEnv interface (STABLE CONTRACT, env_api_version 1.1).

Two views of the world exist:
- `State` is the ground truth. Only the environment, success predicates, analysis and the
  privileged oracle baseline may read it. It is NEVER shown to the agent.
- `Observation` is what the agent can see. Under faults it may be stale or incomplete.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel

from tracelab.skills.schemas import ToolCall, ToolResult

if TYPE_CHECKING:  # the generator imports this module
    from tracelab.tasks.generator import TaskSpec

SupportKind = Literal["location", "container", "object", "gripper"]


# ---------- ground truth ----------


class ObjectState(BaseModel):
    id: str
    type: str  # e.g. "cube"
    color: str
    support_kind: SupportKind  # what the object rests on
    support_id: str | None  # id of that location / container / object (None if in gripper)


class ContainerState(BaseModel):
    id: str
    type: str  # e.g. "box"
    color: str
    location: str  # location id the container stands on
    is_open: bool


class State(BaseModel):
    locations: list[str]
    objects: dict[str, ObjectState]
    containers: dict[str, ContainerState]
    holding: str | None = None  # object id in the gripper


# ---------- what the agent sees ----------


class ObjectView(BaseModel):
    id: str
    type: str
    color: str
    position: str | None  # location id under the object (or under its stack / container)
    held: bool
    inside: str | None  # container id, if inside an open container
    on_top_of: str | None  # object id, if stacked


class ContainerView(BaseModel):
    id: str
    type: str
    color: str
    position: str
    is_open: bool
    contents: list[str] | None  # None when the lid is closed (you cannot see inside)


class Observation(BaseModel):
    locations: list[str]
    objects: list[ObjectView]
    containers: list[ContainerView]
    gripper_holding: str | None


# ---------- the interface every environment implements ----------


class RobotEnv(Protocol):
    level: int

    @property
    def task(self) -> TaskSpec:
        """The current task. Holds the goals and the true start state: not for agents."""

    def reset(self, task_id: str, seed: int) -> Observation:
        """Start an episode. `task_id` fixes the scene; `seed` drives episode randomness
        (e.g. fault injection), so the same task can be run several times."""

    def step(self, tool_call: ToolCall) -> ToolResult: ...

    def observation(self) -> Observation: ...

    def true_state(self) -> State: ...

    def is_success(self) -> bool: ...
