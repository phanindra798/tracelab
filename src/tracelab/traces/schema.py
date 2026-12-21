"""Trace schema v1 — STABLE CONTRACT (DistillLab trains on these traces).

One `Trace` = one episode. Notes on field meanings:
- `steps[].observation` is the agent-visible observation AFTER that step's action
  (useful for replay). What the agent actually saw is in the tool results of `observe`.
- `steps[].model_output` / latency / tokens belong to the model call that produced the
  step; if one model call produced several tool calls, only the first step carries them.
- `outcome.cost_usd` is None until a verified price table exists (no invented numbers).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from tracelab.skills.schemas import ToolCall, ToolResult

SCHEMA_VERSION = "1.0"


class TaskInfo(BaseModel):
    task_id: str
    family: str
    split: Literal["train", "val", "test"]
    seed: int
    instruction: str


class Faults(BaseModel):
    grasp_slip_p: float = 0.0
    stale_obs_p: float = 0.0
    pos_noise_std: float = 0.0
    lost_confirm_p: float = 0.0
    occlusion_p: float = 0.0


class EnvInfo(BaseModel):
    level: int
    env_api_version: str
    episode_seed: int
    faults: Faults = Field(default_factory=Faults)


class AgentInfo(BaseModel):
    policy: str  # oracle | random | llm
    model: str
    provider: str  # scripted | groq | ollama | vllm
    temperature: float
    harness: str = "baseline"
    max_steps: int
    prompt_version: str


class Step(BaseModel):
    t: int
    observation: dict[str, Any]
    model_output: str = ""
    tool_call: ToolCall | None  # None if the model produced no tool call
    tool_result: ToolResult
    true_state_hash: str
    fault_injected: str | None = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


class Outcome(BaseModel):
    success: bool
    claimed_success: bool
    n_steps: int
    total_tokens: int
    cost_usd: float | None = None
    wall_time_s: float
    termination: Literal["done", "max_steps", "error"]
    error: str | None = None


class Labels(BaseModel):
    failure_types: list[str] = Field(default_factory=list)
    labeler: Literal["none", "rules", "llm_judge", "human"] = "none"
    notes: str = ""


class Trace(BaseModel):
    schema_version: str = SCHEMA_VERSION
    episode_id: str
    run_id: str
    git_commit: str
    created_at: str
    task: TaskInfo
    env: EnvInfo
    agent: AgentInfo
    steps: list[Step]
    outcome: Outcome
    labels: Labels = Field(default_factory=Labels)
