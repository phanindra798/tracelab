# TraceLab

**LLM agents controlling a simulated robot arm: every step traced, every failure explained,
every comparison backed by statistics.**

> Status: **Week 1, Day 1.** The pipeline works end to end on the symbolic environment.
> No benchmark results yet; see `docs/PROGRESS.md` for the current state.

## Why

LLM agents that control robots fail in ways that are hard to see: wrong object, acting on
stale information, repeating a failed action, or saying "done" when the task isn't done.
TraceLab provides:

1. **Environments with programmatic success checks** judged on the true simulator state,
   never on the agent's claim.
2. **Full traces** of every step (observation, model output, tool call, result, tokens, latency).
3. **Failure analysis**: why an episode failed (in progress).
4. **Fair comparisons** across models and harness designs, with Wilson 95% confidence intervals.

## Quick start

```bash
uv sync
```
```bash
uv run tracelab tasks --n 3
```
```bash
uv run tracelab run --policy oracle --n 20
```
Run an LLM through any OpenAI-compatible API (put `GROQ_API_KEY=...` in `.env`, or use Ollama):
```bash
uv run tracelab run --policy llm --provider groq --model openai/gpt-oss-20b --n 5
```
```bash
uv run tracelab run --policy llm --provider ollama --model <local-model> --n 5
```
Each run writes `results/<run_id>/` with `config.json`, `traces.jsonl` and `summary.json`.

## What exists today

| Part | Status |
|---|---|
| Level 0 `SymbolicTabletop` (pads, cubes, lidded boxes, stacking) | ✅ |
| Skills API v1.0: `observe`, `pick`, `place`, `open`, `close`, `done` | ✅ |
| Task families: `pick_place`, `container_lid` (seeded, fixed splits) | ✅ (3 more planned) |
| Baselines: scripted oracle (ceiling), random (floor) | ✅ |
| LLM policy via OpenAI-compatible APIs (Groq, Ollama, vLLM) | ✅ |
| Trace schema v1 (Pydantic, validated JSONL) | ✅ |
| Model failures vs infrastructure failures separated | ✅ |
| Fault injection, failure labeler, dashboard, physics env (MuJoCo) | planned |

## Design

```
task id + seed → scene → RobotEnv (Level 0 symbolic · Level 1 MuJoCo later)
                              ▲ tool calls │ results
                        policy (LLM / oracle / random)
                              │
                        trace (schema v1) → metrics + CIs → reports
```

Decisions are recorded in `docs/decisions/`. Full project context: `PROJECT.md`.

## Tests

```bash
uv run pytest -q
```

Tests check the key rules: the true state never leaks into observations, success ignores
the agent's claims, the oracle solves 100% of tasks on every split, tasks are deterministic,
and traces validate against the schema.
