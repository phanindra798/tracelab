# 0003 — Trace schema v1 as implemented

**Status:** accepted 2026-12-22, extended by ADR 0004

The code in `src/tracelab/traces/schema.py` follows PROJECT.md §8, with these additions and
clarifications. All are additive. No release has happened yet, so nothing is broken.

| Change | Why |
|---|---|
| `env.episode_seed` | `task_id` fixes the scene; `episode_seed` drives episode randomness (faults), so the same task can be repeated |
| `agent.policy` (`oracle`/`random`/`llm`) | Separates the policy type from the model id |
| `steps[].tool_call` can be `null` | When the model produced no usable tool call (`no_tool_call`, `malformed_tool_call`) |
| `steps[].observation` = agent-visible observation **after** the step | Makes replay easy; what the agent actually saw is in `observe` results |
| `outcome.cost_usd` is `null` until a verified price table exists | Never store invented numbers |
| `outcome.error` (redacted text) | Explains infrastructure failures |
| `labels.labeler` adds `"none"` (default) | Before the failure labeler exists |
| `ToolResult.data` (optional) | `observe` returns the observation here |

Answered in ADR 0004 (yes): also store the model's separate reasoning text (gpt-oss
returns it)? That would be one more optional field.
