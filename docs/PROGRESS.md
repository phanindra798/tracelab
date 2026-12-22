# PROGRESS — TraceLab

> Living status file. The AI reads this at the start of every session and after any
> compaction, and updates it at the end of every work block.

_Last updated: 2026-12-22 · Session 2 (detailed plan)_

## Current status

- **Phase:** Week 1, Day 1 done. Level 0 env, 2 of 5 task families, oracle + random
  baselines, LLM harness (Groq), trace schema v1, 35 tests passing.
- **Env API version:** 1.0 · **Trace schema:** 1.0 (implemented; see ADR 0003, needs owner OK)
- **Code location:** GitHub repo `tracelab`.
- **Owner decisions D1–D4 (`docs/PLAN.md` §12): still open.** The owner has not approved the contract changes yet.
- **Blockers:** Groq free tier = **100 requests/day per model** (about 12–15 episodes per
  model per day). Real experiments need Ollama locally or a paid tier. Owner decision.

## Next steps (do these next, in order)

**`docs/PLAN.md` is the detailed plan (proposed, needs owner OK).** It replaces the older list here.

1. **Owner:** answer decisions D1–D4 in `docs/PLAN.md` §12.
2. Phase A: fix problems P2–P12, add families F2, F3, F5 and harder tasks.
3. Phase B: faults, harness variants, rule labeler, pilot.

## Done log

| Date | What | Commit |
|---|---|---|
| 2026-12-21 | Project kit created (PROJECT.md, PROGRESS.md, prompts) | – |
| 2026-12-21 | Level 0 SymbolicTabletop env, skills API v1.0, task generator (F1 pick_place, F4 container_lid), fixed split seeds | a065d0a |
| 2026-12-21 | Oracle (ceiling) and random (floor) policies, LLM policy via OpenAI-compatible API | a065d0a |
| 2026-12-21 | Harness, trace schema v1 + JSONL writer, Wilson CIs, CLI (`tasks`, `run`, `summarize`), tests | a065d0a |
| 2026-12-21 | Provider-rejected tool calls recorded as `malformed_tool_call` (model failure) + retry | cb17498 |
| 2026-12-22 | Detailed plan v2: sharper question, 12 design problems found, sample sizes, cost, related work | (see git log) |
| 2026-12-21 | Infrastructure errors excluded from rates; account ids redacted from traces | (see git log) |

## Decisions (short; full ADRs in `docs/decisions/`)

| # | Decision | Why |
|---|---|---|
| 0001 | Build on Level 0 (symbolic) first, Level 1 (physics) later behind the same `RobotEnv` API | Fast iteration on a laptop; swappable envs |
| 0002 | Model output failures (malformed/no tool call) are recorded as steps and count against the model; infrastructure errors (rate limits, outages) are excluded from rates and rerun | Otherwise numbers mix model quality with API reliability |
| 0003 | Trace schema v1 as implemented (small additions to the PROJECT.md draft) | Needed for honest analysis; awaiting owner OK |

## Results (every number needs a run_id)

Day 1 runs are **smoke tests** that prove the pipeline works. Sample sizes are too small for
conclusions.

| run_id | Experiment | Policy / model | Episodes | Success (95% CI) | Notes |
|---|---|---|---|---|---|
| 20261221-oracle-baseline | baseline | oracle | 40 (20 F1 + 20 F4, train) | 40/40 = 100% (91–100%) | Proves all 40 tasks are solvable |
| 20261221-random-baseline | baseline | random | 40 | 1/40 = 2% (0–13%) | 34/40 false success claims |
| 20261221-143828-llm-openai-gpt-oss-20b | smoke test | gpt-oss-20b (Groq) | 8 valid (+2 rate-limited, excluded) | 8/8 = 100% (68–100%) | 4 malformed tool calls, all recovered after one retry |

**Early observation (not yet a finding, n is tiny):** gpt-oss-20b often emits a malformed
`done` call (`done<|channel|>commentary`, a leaked formatting token) right after finishing
the task. Without the retry, those episodes would end without a success claim. Worth
measuring properly across models in Week 2: "malformed tool call rate" may be a real metric.

**Commit ids:** the git history was rewritten on 2026-12-22, so ids stored in the Day 1 runs map like
this: `96ee7e4` → `a065d0a`, `0cf6d9c` → `cb17498`, `d2ac0cf` → `9350741`. The code is identical.

## Problems / open questions

- **Train/test copies:** with 5,000 train tasks, 53/200 `pick_place` and 9/200 `container_lid` test
  tasks are exact copies. The comment in `tasks/splits.yaml` that this can't happen is wrong. Fix = P2.
- **`done` is the only way to end an episode,** so honest failure counts as a false claim. Fix = P3.

- Groq free tier: 100 requests/day per model. Plan experiments around it, or change provider.
- An earlier gpt-oss-20b run (made before the malformed-call fix) was deleted from `results/`
  without asking the owner first, which breaks rule 5 in PROJECT.md. What it showed: 8/10 succeeded,
  5 episodes ended in errors that were mostly provider-rejected tool calls. That led to ADR 0002.
  From now on: never delete runs; mark superseded runs in this table instead.
- Which physics option for Level 1: MuJoCo + Menagerie arm, or robosuite? (1-day spike in W2)
- Store the model's reasoning text in traces? (gpt-oss returns it separately; useful for analysis)

## Budget

| Item | Used | Limit |
|---|---|---|
| API cost ($) | 0 (Groq free tier) | owner sets |
| Groq requests | about 100 for gpt-oss-20b today (daily cap reached) | 100/day/model (free tier) |
| GPU hours | 0 | not needed for TraceLab |

## Session log

- **2026-12-21 · Session 0:** Planning done.
- **2026-12-21 · Session 1:** Day 1 built and tested (35 tests). First LLM traces recorded.
  Found and fixed two measurement problems: (1) provider-rejected tool calls were counted
  as infrastructure errors, (2) rate-limited episodes were counted as model failures.
  Next: owner steps 1–3, then steps 4–7.
- **2026-12-22 · Session 2:** Checked the plan before coding. Similar papers exist, so the main question
  is now "fix it in the harness or in the model?". No code changed. Next: owner decisions D1–D4.
