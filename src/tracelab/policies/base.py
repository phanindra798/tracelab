"""What every policy (oracle, careful, random, LLM) looks like to the harness."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field

from tracelab.skills.schemas import ToolCall, ToolResult


class PolicyOutput(BaseModel):
    model_output: str = ""  # raw text the model wrote (empty for scripted policies)
    reasoning: str | None = None  # separate reasoning text, if the provider returns it
    tool_calls: list[ToolCall] = Field(default_factory=list)
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    # Set when the model's output could not be turned into a tool call at all.
    error_code: str | None = None  # e.g. "malformed_tool_call"
    error_message: str | None = None


class Policy(Protocol):
    name: str  # e.g. "oracle", "random", "llm"
    provider: str  # "scripted", "groq", "ollama", ...
    model: str  # model id, or the policy name for scripted policies
    temperature: float
    prompt_version: str

    def reset(self, instruction: str) -> None: ...

    def act(self, last_results: list[ToolResult]) -> PolicyOutput:
        """Given the results of the previous tool calls, return the next tool call(s)."""
