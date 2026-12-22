"""LLM policy: an LLM chooses the next tool call through an OpenAI-compatible API."""

from __future__ import annotations

import json
import time
from typing import Any

import openai

from tracelab.harness.prompts.v2 import PROMPT_VERSION, SYSTEM_PROMPT
from tracelab.policies.base import PolicyOutput
from tracelab.skills.schemas import TOOL_SCHEMAS, ToolCall, ToolResult

# Some providers validate tool calls server-side and reject malformed ones with HTTP 400.
# That is a MODEL failure (bad output), not an infrastructure failure, so we record it.
_MALFORMED_MARKERS = ("tool call validation failed", "parsing failed", "failed_generation")
# Ollama reports the same thing as HTTP 500, with the text of its parser's error.
_MALFORMED_MARKERS_500 = (
    "error parsing tool call",
    "xml syntax error",
    "invalid character",
    "unexpected end of json",
)


class LLMPolicy:
    name = "llm"

    def __init__(
        self,
        client: Any,
        model: str,
        provider: str,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
        reasoning_effort: str | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.provider = provider
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        # Only sent when set: not every provider and model knows this option.
        self.extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
        self.prompt_version = PROMPT_VERSION
        self.messages: list[dict] = []
        self._pending_ids: list[str] = []

    def reset(self, instruction: str) -> None:
        self.messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Task: {instruction}"},
        ]
        self._pending_ids = []

    def act(self, last_results: list[ToolResult]) -> PolicyOutput:
        self._add_feedback(last_results)
        start = time.perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=self.temperature,
                max_tokens=self.max_output_tokens,
                **self.extra,
            )
        except (openai.BadRequestError, openai.InternalServerError) as e:
            if not _is_malformed_output(e):
                raise
            self._pending_ids = []
            return PolicyOutput(
                model_output=_failed_generation(e),
                error_code="malformed_tool_call",
                error_message=_error_message(e),
                latency_ms=(time.perf_counter() - start) * 1000,
            )
        latency_ms = (time.perf_counter() - start) * 1000
        msg = response.choices[0].message
        raw_calls = msg.tool_calls or []

        # Keep the assistant turn in the history exactly as the API expects it.
        assistant: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)
        if reasoning:
            # Give the model its own thoughts back. Reasoning models are built to continue them
            # between tool calls; without them we would measure our harness and not the model.
            assistant["reasoning"] = reasoning
        if raw_calls:
            assistant["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.function.name, "arguments": c.function.arguments},
                }
                for c in raw_calls
            ]
        self.messages.append(assistant)
        self._pending_ids = [c.id for c in raw_calls]

        usage = getattr(response, "usage", None)
        return PolicyOutput(
            model_output=msg.content or "",
            reasoning=reasoning,
            tool_calls=[_parse_call(c.function.name, c.function.arguments) for c in raw_calls],
            latency_ms=latency_ms,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )

    def _add_feedback(self, last_results: list[ToolResult]) -> None:
        if self._pending_ids:
            # Every tool call id must get an answer, even ones the harness did not run.
            for i, call_id in enumerate(self._pending_ids):
                if i < len(last_results):
                    content = last_results[i].model_dump_json(exclude_none=True)
                else:
                    content = json.dumps({"ok": False, "message": "Not executed."})
                self.messages.append({"role": "tool", "tool_call_id": call_id, "content": content})
        elif last_results:  # last turn produced no usable tool call
            reason = last_results[0].message
            self.messages.append(
                {
                    "role": "user",
                    "content": f"Your last response could not be used ({reason}). You must "
                    "respond by calling exactly one of the provided tools, with valid JSON "
                    "arguments.",
                }
            )


def _is_malformed_output(e: openai.APIStatusError) -> bool:
    text = f"{_error_message(e)} {json.dumps(getattr(e, 'body', None), default=str)}".lower()
    is_500 = isinstance(e, openai.InternalServerError)
    markers = _MALFORMED_MARKERS_500 if is_500 else _MALFORMED_MARKERS
    return any(marker in text for marker in markers)


def _error_body(e: openai.APIStatusError) -> dict:
    body = getattr(e, "body", None)
    if isinstance(body, dict):
        return body.get("error", body) if isinstance(body.get("error"), dict) else body
    return {}


def _error_message(e: openai.APIStatusError) -> str:
    return str(_error_body(e).get("message") or e)[:500]


def _failed_generation(e: openai.APIStatusError) -> str:
    """The raw text the model produced, if the provider returns it (Groq does)."""
    return str(_error_body(e).get("failed_generation") or "")[:4000]


def _parse_call(name: str, arguments: str | None) -> ToolCall:
    try:
        args = json.loads(arguments) if arguments else {}
        if not isinstance(args, dict):
            raise ValueError
    except (json.JSONDecodeError, ValueError):
        # Keep the bad output so the env returns `invalid_args` and analysis can see it.
        args = {"__unparsed__": arguments}
    return ToolCall(name=name, args=args)
