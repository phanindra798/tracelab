"""Trace schema 1.1 — STABLE CONTRACT (DistillLab trains on these traces). See ADR 0004.

One `Trace` = one episode. Notes on field meanings:
- `steps[].observation` is the fault-free view AFTER that step's action (useful for replay).
  What the agent actually saw, faults included, is in the tool results of `observe`.
- `steps[].turn` groups the steps that came from one model call.
- `steps[].fault_injected` looks like `silent_failure:pick` or `occlusion:obj_3`.
- Traces written with schema 1.0 can still be read.
- `steps[].model_output` / latency / tokens belong to the model call that produced the
  step; if one model call produced several tool calls, only the first step carries them.
- `outcome.cost_usd` is None until a verified price table exists (no invented numbers).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from tracelab.skills.schemas import ToolCall, ToolResult

SCHEMA_VERSION = "1.1"


class TaskInfo(BaseModel):
    task_id: str
    family: str
    split: Literal["train", "val", "test_iid", "test_ood", "test"]  # "test": schema 1.0 only
    seed: int
    instruction: str


class Faults(BaseModel):
    silent_fail_p: float = 0.0  # reported ok, but did not work
    silent_fail_tools: list[str] = Field(default_factory=lambda: ["pick", "place", "open", "close"])
    lost_confirm_p: float = 0.0
    stale_obs_p: float = 0.0
    occlusion_p: float = 0.0
    pos_noise_std: float = 0.0  # Level 1 (physics) only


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
    turn: int | None = None  # None in schema 1.0
    observation: dict[str, Any]
    model_output: str = ""
    reasoning: str | None = None  # the model's separate reasoning text, if the provider returns it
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
    termination: Literal["done", "give_up", "max_steps", "error"]
    error: str | None = None


class Labels(BaseModel):
    ending: Literal["false_claim", "gave_up", "out_of_steps"] | None = None  # failed episodes only
    causes: list[str] = Field(default_factory=list)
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
