# PROGRESS — TraceLab

> Living status file. The AI reads this at the start of every session and after any
> compaction, and updates it at the end of every work block.

_Last updated: 2026-12-22 · Session 3 (phase A, code of phase B)_

## Current status

- **Phase A is done. The code for phase B is done.** Next is the speed test, then the pilot.
- 5 task families, 4 splits, 4 fault types, 3 scripted baselines, 4 harnesses, rule labeler, paired
  comparison, parallel runs, resume. 121 tests passing.
- **Env API version:** 1.1 · **Trace schema:** 1.1 (ADR 0004)
- **Code location:** GitHub repo `tracelab`.
- **Compute (D2):** no money. Kaggle 2 x T4 for the main runs, the owner's laptop (RTX 3050, 4 GB) for
  small runs, Groq free plan for a small comparison with a large model (ADR 0005).
- **Blocker:** we don't know yet how many episodes per hour Kaggle and the laptop can do.

## Next steps (do these next, in order)

`docs/PLAN.md` is the detailed plan (approved 2026-12-22). How to run on each machine: `docs/RUNNING.md`.

1. **Owner:** run the speed test on Kaggle and on the laptop, send the results.
2. Choose models and sample sizes that fit about 30 GPU hours a week. Update PLAN §7. Decide whether
   "thinking" is on or off, from the speed test.
3. Pilot: `baseline`, no faults and high faults, 25 `val` tasks per setup. Check the gate in PLAN §7.
4. Freeze prompts, harness and fault levels. Then E1 and E2.
5. **Owner:** a look at the * items in ADR 0004 and 0005; D4 hours per week.

## Done log

| Date | What | Commit |
|---|---|---|
| 2026-12-21 | Project kit created (PROJECT.md, PROGRESS.md, prompts) | – |
| 2026-12-21 | Level 0 SymbolicTabletop env, skills API v1.0, task generator (F1 pick_place, F4 container_lid), fixed split seeds | a065d0a |
| 2026-12-21 | Oracle (ceiling) and random (floor) policies, LLM policy via OpenAI-compatible API | a065d0a |
| 2026-12-21 | Harness, trace schema v1 + JSONL writer, Wilson CIs, CLI (`tasks`, `run`, `summarize`), tests | a065d0a |
| 2026-12-21 | Provider-rejected tool calls recorded as `malformed_tool_call` (model failure) + retry | cb17498 |
| 2026-12-22 | Phase A: problems P2–P12 fixed, families F2/F3/F5, fault injection, careful policy, `--config`/`--tasks`/`--repeats` | c5ab6fc |
| 2026-12-22 | Phase B code: `verify`/`nudge`/`reflect`, replay, rule labeler, recovery rate, paired comparison, `--workers`, `--resume`, `--max-minutes`, Kaggle script, speed test | (see git log) |
| 2026-12-22 | Detailed plan v2: sharper question, 12 design problems found, sample sizes, cost, related work | (see git log) |
| 2026-12-21 | Infrastructure errors excluded from rates; account ids redacted from traces | (see git log) |

## Decisions (short; full ADRs in `docs/decisions/`)

| # | Decision | Why |
|---|---|---|
| 0001 | Build on Level 0 (symbolic) first, Level 1 (physics) later behind the same `RobotEnv` API | Fast iteration on a laptop; swappable envs |
| 0002 | Model output failures (malformed/no tool call) are recorded as steps and count against the model; infrastructure errors (rate limits, outages) are excluded from rates and rerun | Otherwise numbers mix model quality with API reliability |
| 0003 | Trace schema v1 as implemented (small additions to the PROJECT.md draft) | Needed for honest analysis |
| 0004 | Env API 1.1 and schema 1.1: `give_up`, silent failures, `turn`, `reasoning`, clean splits, step budget 4x + 10 | Protects the main metric and the DistillLab data |
| 0005 | Free compute (Kaggle, laptop), reasoning goes back into the history, runs with too little context are refused | No budget now; avoids measuring our harness instead of the model |

## Results (every number needs a run_id)

Day 1 runs are **smoke tests** that prove the pipeline works. Sample sizes are too small for
conclusions.

| run_id | Experiment | Policy / model | Episodes | Success (95% CI) | Notes |
|---|---|---|---|---|---|
| 20261221-oracle-baseline | baseline | oracle | 40 (20 F1 + 20 F4, train) | 40/40 = 100% (91–100%) | Proves all 40 tasks are solvable |
| 20261221-random-baseline | baseline | random | 40 | 1/40 = 2% (0–13%) | 34/40 false success claims |
| 20261221-143828-llm-openai-gpt-oss-20b | smoke test | gpt-oss-20b (Groq) | 8 valid (+2 rate-limited, excluded) | 8/8 = 100% (68–100%) | 4 malformed tool calls, all recovered after one retry |

**Phase A baselines (2026-12-22, commit c5ab6fc).** 200 `val` tasks x 2 repeats, 40 tasks per family. The two
repeats share a task, so these 95% CIs are a little too narrow. With no faults the repeats of the oracle and
careful policies are identical.

| run_id | Policy | Faults | Success (95% CI) | False claims | Faults per episode |
|---|---|---|---|---|---|
| 20261222-oracle-none | oracle | none | 400/400 (99–100%) | 0 | 0 |
| 20261222-oracle-high | oracle | high | 400/400 (99–100%) | 0 | 2.0 |
| 20261222-careful-none | careful | none | 400/400 (99–100%) | 0 | 0 |
| 20261222-careful-high | careful | high | 397/400 (98–100%) | 0 | 3.9 |
| 20261222-random-none | random | none | 5/400 (1–3%) | 314 | 0 |
| 20261222-random-high | random | high | 3/400 (0–2%) | 312 | 2.3 |

Meaning: under these faults the tasks are still solvable from observations alone, without one false claim.

**LLM smoke test (2026-12-22, gpt-oss-20b, `high` faults, 3 `val` tasks).** Checks the pipeline only; 3 episodes
say nothing about the model.

| run_id | Task | Result |
|---|---|---|
| 20261222-smoke-gpt-oss-20b-high | pick_place/val/0 | success, 17 steps, 24,078 tokens (run stopped after 1 of 3 by a time limit) |
| 20261222-smoke2-gpt-oss-20b-high | stack/val/0 | success, 12 steps, 16,532 tokens |
| 20261222-smoke2-gpt-oss-20b-high | container_lid/val/0 | `give_up` after one look: "No red cube present" (it was in a closed box) |

Run `20261222-smoke3-gpt-oss-120b-verify-high` checks `verify` and the returned reasoning. `stack/val/0`: success in
13 steps, 24,467 tokens; the first `done` was held, the model looked again, then said `done`. The other episodes are
in its summary if the free plan's token limit let them finish.

Seen twice: the model picks a cube, then tries to pick it again 4 times. Checked: every tool result was in its
messages, so the harness did not lose anything.

**Early observation (not yet a finding, n is tiny):** gpt-oss-20b often emits a malformed
`done` call (`done<|channel|>commentary`, a leaked formatting token) right after finishing
the task. Without the retry, those episodes would end without a success claim. Worth
measuring properly across models in Week 2: "malformed tool call rate" may be a real metric.

**Commit ids:** the git history was rewritten on 2026-12-22, so ids stored in the Day 1 runs map like
this: `96ee7e4` → `a065d0a`, `0cf6d9c` → `cb17498`, `d2ac0cf` → `9350741`. The code is identical.

## Problems / open questions

- The Kaggle script was only tested with a fake Ollama server. Installing Ollama and downloading models on
  Kaggle is untested until the owner's first run.
- The rules can't detect `wrong_order`, `stale_belief` or `misread_instruction` yet. `tracelab label` prints
  how many failures have no cause; those go to the LLM judge or to hand labels.
- `latency_ms` includes the client's waiting time when Groq's token limit slows it down (seen: 0.5 s, then
  about 7 s per call). Do not report latency from the free tier.
- An LLM run that is stopped early has no `summary.json` (it is written at the end). Its traces are safe.

- Groq free tier: 100 requests/day per model. Plan experiments around it, or change provider.
- An earlier gpt-oss-20b run (made before the malformed-call fix) was deleted from `results/`
  without asking the owner first, which breaks rule 5 in PROJECT.md. What it showed: 8/10 succeeded,
  5 episodes ended in errors that were mostly provider-rejected tool calls. That led to ADR 0002.
  From now on: never delete runs; mark superseded runs in this table instead.
- Which physics option for Level 1: MuJoCo + Menagerie arm, or robosuite? (1-day spike in W2)

## Budget

| Item | Used | Limit |
|---|---|---|
| API cost ($) | 0 (Groq free tier) | owner sets |
| Groq requests | about 100 on 2026-12-21, about 32 on 2026-12-22 (gpt-oss-20b) | 100/day/model (free tier) |
| GPU hours | 0 | about 30 a week on Kaggle (free) |

## Session log

- **2026-12-21 · Session 0:** Planning done.
- **2026-12-21 · Session 1:** Day 1 built and tested (35 tests). First LLM traces recorded.
  Found and fixed two measurement problems: (1) provider-rejected tool calls were counted
  as infrastructure errors, (2) rate-limited episodes were counted as model failures.
  Next: owner steps 1–3, then steps 4–7.
- **2026-12-22 · Session 2:** Checked the plan before coding. Similar papers exist, so the main question
  is now "fix it in the harness or in the model?". No code changed. Next: owner decisions D1–D4.
- **2026-12-22 · Session 3:** Phase A built. The careful policy showed that the planned step budget (3x + 5)
  would have punished agents for checking their work, so it is now 4x + 10. Next: phase B.
- **2026-12-22 · Session 3, part 2:** The owner has no budget, so models run on Kaggle and the laptop. Built the
  phase B code. Found in Ollama's source code: 4k context by default on small GPUs, old messages dropped
  silently. Runs now refuse to start in that case. Next: speed test by the owner.
