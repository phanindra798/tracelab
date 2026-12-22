"""Harness variants (docs/PLAN.md §5). Same tools, tasks and step budget for all of them, and none
of them ever looks at the true state.

- `baseline`: nothing extra.
- `verify`: the first `done` is held once and the agent is told to look and check.
- `nudge`: the first `done` is held once too, but the agent is only asked if it is sure. The
  control: it separates "a second chance helps" from "looking again helps".
- `reflect`: after a failed action the agent is asked to say why, at most 3 times per episode.
"""

from __future__ import annotations

from tracelab.skills.schemas import ToolCall, ToolResult

HARNESSES = ("baseline", "verify", "nudge", "reflect")
CHECK_REQUESTED = "check_requested"  # error code of a held `done`

_HOLD_TEXT = {
    "verify": "Not ended yet. Before finishing, call `observe` and check every part of the goal. "
    "Then call `done` again or continue.",
    "nudge": "Not ended yet. Are you sure? Call `done` again or continue.",
}
_REFLECT_TEXT = " Before your next call, say in one sentence why this failed and what you will do."
_MAX_REFLECTIONS = 3
# Holding a `done` with no room left would turn a false claim into "out of steps" and make the
# variant look better than it is. Room is needed for one look and the second `done`.
_ROOM_NEEDED = 2


class Harness:
    """Holds the per-episode state of one variant."""

    def __init__(self, name: str) -> None:
        if name not in HARNESSES:
            raise ValueError(f"Unknown harness '{name}'. Known: {HARNESSES}")
        self.name = name
        self._held = False
        self._reflections = 0

    def before(self, call: ToolCall, steps_left_after: int) -> ToolResult | None:
        """A result to give instead of running the call, or None to run it."""
        if call.name != "done" or self.name not in _HOLD_TEXT or self._held:
            return None
        if steps_left_after < _ROOM_NEEDED:
            return None
        self._held = True
        return ToolResult(ok=False, message=_HOLD_TEXT[self.name], error_code=CHECK_REQUESTED)

    def after(self, result: ToolResult) -> ToolResult:
        """The result as the agent will see it."""
        if self.name != "reflect" or result.ok or self._reflections >= _MAX_REFLECTIONS:
            return result
        self._reflections += 1
        return result.model_copy(update={"message": result.message + _REFLECT_TEXT})
