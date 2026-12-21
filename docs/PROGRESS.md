# PROGRESS — TraceLab

> Living status file. The AI reads this at the start of every session and after any
> compaction, and updates it at the end of every work block.

_Last updated: 2026-12-21 · Session 0 (planning)_

## Current status

- **Phase:** Week 1 (not started)
- **Env API version:** 1.0 (planned) · **Trace schema:** 1.0 (planned)
- **Blockers:** none

## Next steps (do these next, in order)

Day 1 — first slice (laptop only, no GPU):

1. Create the GitHub repo `tracelab`; add `PROJECT.md`, `docs/PROGRESS.md`.
2. `uv init`; set up `pyproject.toml`, ruff, pytest, `.gitignore`, `.env.example`
   (`GROQ_API_KEY=`, `OLLAMA_BASE_URL=`).
3. Pydantic models: `Observation`, `ToolCall`, `ToolResult`, and the trace schema v1 (PROJECT.md §8).
4. `SymbolicTabletop` (Level 0): `observe`, `pick`, `place`, `open`, `close`, `done`,
   plus `true_state()` and success predicates for F1 `pick_place` and F4 `container_lid`.
5. Task generator: 5 seeded tasks (F1 and F4).
6. Scripted oracle policy for F1 and F4 (proves the tasks are solvable).
7. Agent harness: tool-calling loop through an OpenAI-compatible client, `max_steps`,
   JSONL trace writer.
8. Tests: env rules, predicates, oracle solves 100%, every trace validates against the schema.
9. Run 1 model on the 5 tasks. Read the traces by eye. Commit. Update this file.

## Done log

| Date | What | Commit |
|---|---|---|
| 2026-12-21 | Project kit created (PROJECT.md, PROGRESS.md, prompts) | – |

## Decisions (short; full ADRs in `docs/decisions/`)

| # | Decision | Why |
|---|---|---|
| – | Build on Level 0 (symbolic) first, then Level 1 (physics) behind the same API | Fast iteration on a laptop; swappable envs |

## Results (every number needs a run_id)

| run_id | Experiment | Model | Metric | Value (95% CI) | Notes |
|---|---|---|---|---|---|
| – | – | – | – | – | – |

## Problems / open questions

- Which physics option for Level 1: MuJoCo + Menagerie arm, or robosuite? (decide with a 1-day spike in W2)

## Budget

| Item | Used | Limit |
|---|---|---|
| API cost ($) | 0 | owner sets |
| GPU hours | 0 | not needed for TraceLab |

## Session log

- **2026-12-21 · Session 0:** Planning done. Next: Day 1 steps above.
