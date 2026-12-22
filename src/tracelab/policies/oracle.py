"""Scripted oracle: the performance CEILING.

The oracle is privileged: it reads the TRUE state and the goals, which no agent may do. It proves
that every generated task is solvable and gives an upper bound for comparisons. Because it plans
again from the true state before every action, it also repairs whatever a fault broke.
"""

from __future__ import annotations

from tracelab.envs.base import RobotEnv
from tracelab.policies.base import PolicyOutput
from tracelab.skills.schemas import ToolCall, ToolResult
from tracelab.tasks.planner import next_action


class OraclePolicy:
    name = "oracle"
    provider = "scripted"
    model = "oracle"
    temperature = 0.0
    prompt_version = "-"

    def __init__(self, env: RobotEnv) -> None:
        self.env = env

    def reset(self, instruction: str) -> None:  # the oracle reads the goals directly
        pass

    def act(self, last_results: list[ToolResult]) -> PolicyOutput:
        action = next_action(self.env.true_state(), self.env.task.goals)
        done = ToolCall(name="done", args={"summary": "Goal met."})
        return PolicyOutput(tool_calls=[action or done])
