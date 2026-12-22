# TraceLab

**LLM agents controlling a simulated robot arm: every step traced, every failure explained,
every comparison backed by statistics.**

> Status: **Week 1, phase A done.** The pipeline works end to end on the symbolic environment, with faults.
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
How to run open models for free on Kaggle or a laptop: `docs/RUNNING.md`.

Run with faults, from a config file (free, no LLM needed):
```bash
uv run tracelab run --config experiments/fault_baselines.yaml
```
Each run writes `results/<run_id>/` with `config.json`, `traces.jsonl` and `summary.json`.

## What exists today

| Part | Status |
|---|---|
| Level 0 `SymbolicTabletop` (pads, cubes, lidded boxes, stacking) | ✅ |
| Skills API v1.1: `observe`, `pick`, `place`, `open`, `close`, `done`, `give_up` | ✅ |
| Five task families, four splits that can't share a task | ✅ |
| Fault injection: silent failures, lost confirmations, stale pictures, hidden objects | ✅ |
| Baselines: oracle (ceiling), careful (sees only what a model sees), random (floor) | ✅ |
| LLM policy via OpenAI-compatible APIs (Groq, Ollama, vLLM) | ✅ |
| Trace schema 1.1 (Pydantic, validated JSONL) | ✅ |
| Model failures vs infrastructure failures separated | ✅ |
| Harness variants: `verify`, `nudge` (control), `reflect` | ✅ |
| Rule-based failure labels, recovery rate, paired comparison of two runs | ✅ |
| Dashboard, physics env (MuJoCo) | planned |

## Design

```
task id + seed → scene → RobotEnv (Level 0 symbolic · Level 1 MuJoCo later)
                              ▲ tool calls │ results
                        policy (LLM / oracle / careful / random)
                              │
                        trace (schema 1.1) → metrics + CIs → reports
```

Decisions are recorded in `docs/decisions/`. Full project context: `PROJECT.md`.

## Tests

```bash
uv run pytest -q
```

Tests check the key rules: the true state never leaks into observations or error messages, success
ignores the agent's claims, the oracle solves 500 tasks per family with and without faults, no task is
in two splits, faults are repeatable, and traces validate against the schema.
