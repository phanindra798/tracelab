# 0002 — Separate model failures from infrastructure failures

**Status:** accepted · 2026-12-21

## Context
In the first gpt-oss-20b run, 5 of 10 episodes ended with exceptions. Most were HTTP 400s:
Groq validates tool calls server-side and rejected malformed ones (for example the tool
name `done<|channel|>commentary`, a leaked formatting token). The rest of the day's errors were
rate limits (HTTP 429, free tier: 100 requests/day per model).

## Decision
- Provider rejections whose message indicates malformed model output ("tool call validation
  failed", "parsing failed", "failed_generation") are recorded as a step with
  `error_code = malformed_tool_call`. The raw failed generation is kept in `model_output`.
  The model is told what went wrong and continues, within `max_steps`.
- All other exceptions end the episode with `termination = "error"`. These are
  infrastructure errors: excluded from rates, listed separately, and rerun.
- Error text is redacted (account ids, key-like strings) before it's stored, because
  traces will be published.

## Consequences
- Success rates reflect the model, not API reliability.
- "Malformed tool call rate" becomes a measurable model property.
- Runs must report how many episodes were excluded, and rerun them.
