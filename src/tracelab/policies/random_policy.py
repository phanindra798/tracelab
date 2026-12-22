"""Random policy: the performance FLOOR. Uses only what the agent may see."""

from __future__ import annotations

import random

from tracelab.envs.base import RobotEnv
from tracelab.policies.base import PolicyOutput
from tracelab.skills.schemas import ToolCall, ToolResult


class RandomPolicy:
    name = "random"
    provider = "scripted"
    model = "random"
    temperature = 1.0
    prompt_version = "-"

    def __init__(self, env: RobotEnv, seed: int = 0, done_p: float = 0.05) -> None:
        self.env = env
        self.seed = seed
        self.done_p = done_p

    def reset(self, instruction: str) -> None:
        # Own dice per episode, so the order of episodes does not matter.
        self.rng = random.Random(f"{self.env.task.task_id}:{self.seed}")

    def act(self, last_results: list[ToolResult]) -> PolicyOutput:
        obs = self.env.observation()  # agent-visible view only, never the true state
        if self.rng.random() < self.done_p:
            return PolicyOutput(tool_calls=[ToolCall(name="done", args={"summary": "random"})])
        object_ids = [o.id for o in obs.objects]
        container_ids = [c.id for c in obs.containers]
        targets = obs.locations + container_ids + object_ids
        options: list[ToolCall] = [ToolCall(name="observe")]
        options += [ToolCall(name="pick", args={"object_id": o}) for o in object_ids]
        if obs.gripper_holding:
            options += [
                ToolCall(name="place", args={"object_id": obs.gripper_holding, "target": t})
                for t in targets
            ]
        for c in container_ids:
            options += [
                ToolCall(name="open", args={"container_id": c}),
                ToolCall(name="close", args={"container_id": c}),
            ]
        return PolicyOutput(tool_calls=[self.rng.choice(options)])
