"""The skills API: what the LLM is allowed to do, as tool-calling JSON schemas.

This is a STABLE CONTRACT (env_api_version 1.1, see ADR 0004). DistillLab trains models
against these exact tools, so any breaking change needs a version bump and an ADR.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

ENV_API_VERSION = "1.1"


class ToolCall(BaseModel):
    """One action the agent wants to take."""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """What the environment answers after an action."""

    ok: bool
    message: str
    error_code: str | None = None
    data: dict[str, Any] | None = None  # e.g. the observation returned by `observe`


# Error codes the environment can return. Kept in one place so analysis can rely on them.
ERROR_CODES = {
    "unknown_tool",
    "invalid_args",
    "unknown_object",
    "unknown_target",
    "unknown_container",
    "gripper_full",
    "not_holding",
    "container_closed",
    "object_blocked",
    "target_occupied",
    "already_open",
    "already_closed",
    "episode_over",
    "timeout",  # no confirmation arrived; the action may or may not have worked
    # Produced by the harness, not the env: the model's output was not a usable tool call.
    "no_tool_call",
    "malformed_tool_call",
    "check_requested",  # the harness held back the first `done` (harness/variants.py)
}


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


TOOL_SCHEMAS: list[dict] = [
    _tool(
        "observe",
        "Look at the table. Returns the visible objects, containers, locations and what the "
        "gripper holds. Objects inside a closed container are not visible.",
        {},
        [],
    ),
    _tool(
        "pick",
        "Grasp an object with the gripper. The gripper must be empty, nothing may be on top "
        "of the object, and the object must not be inside a closed container.",
        {"object_id": {"type": "string", "description": "Id of the object to pick."}},
        ["object_id"],
    ),
    _tool(
        "place",
        "Place the held object on a location, inside an open container, or on top of "
        "another object (stacking).",
        {
            "object_id": {"type": "string", "description": "Id of the object being held."},
            "target": {
                "type": "string",
                "description": "Id of a location, a container, or another object.",
            },
        },
        ["object_id", "target"],
    ),
    _tool(
        "open",
        "Open a container's lid. The gripper must be empty.",
        {"container_id": {"type": "string"}},
        ["container_id"],
    ),
    _tool(
        "close",
        "Close a container's lid. The gripper must be empty.",
        {"container_id": {"type": "string"}},
        ["container_id"],
    ),
    _tool(
        "done",
        "Declare that the task is complete. This ends the episode.",
        {"summary": {"type": "string", "description": "One sentence on what was done."}},
        ["summary"],
    ),
    _tool(
        "give_up",
        "Stop without claiming success, because the task cannot be completed. This ends the "
        "episode.",
        {"reason": {"type": "string", "description": "One sentence on why."}},
        ["reason"],
    ),
]

TOOL_NAMES = {t["function"]["name"] for t in TOOL_SCHEMAS}

# Required argument names per tool, used for argument validation.
REQUIRED_ARGS = {
    t["function"]["name"]: list(t["function"]["parameters"]["required"]) for t in TOOL_SCHEMAS
}
