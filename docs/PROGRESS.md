# PROGRESS — TraceLab

> Living status file. The AI reads this at the start of every session and after any
> compaction, and updates it at the end of every work block.

_Last updated: 2026-12-24_

## Current status

- **The main experiment is done. H1 and H2 are supported** (`docs/RESULTS.md`).
- 5 task families, 4 splits, 4 fault types, 3 scripted baselines, 4 harnesses, rule labeler, paired
  comparison, parallel runs, resume. 127 tests passing.
- **Env API version:** 1.1 · **Trace schema:** 1.1 (ADR 0004)
- **Code location:** GitHub repo `tracelab`.
- **Compute (D2):** no money. Kaggle 2 x T4 for the main runs, the owner's laptop (RTX 3050, 4 GB) for
  small runs, Groq free plan for a small comparison with a large model (ADR 0005).
- **Speed on Kaggle (measured):** 65–197 episodes per hour and model, two models side by side.

## Next steps (do these next, in order)

`docs/PLAN.md` is the detailed plan (approved 2026-12-22). How to run on each machine: `docs/RUNNING.md`.

1. **Owner:** read `docs/RESULTS.md` and be able to explain it in simple words.
2. Hand labels: the owner labels a sample of failures without seeing the automatic labels.
3. Decide what comes next: DistillLab (H3, H4), or first E4 (`test_ood`), a third model, or physics.
4. **Owner:** a look at the * items in ADR 0004 and 0005; D4 hours per week.

## Done log

| Date | What | Commit |
|---|---|---|
| 2026-12-21 | Project kit created (PROJECT.md, PROGRESS.md, prompts) | – |
| 2026-12-21 | Level 0 SymbolicTabletop env, skills API v1.0, task generator (F1 pick_place, F4 container_lid), fixed split seeds | 0f87fb4 |
| 2026-12-21 | Oracle (ceiling) and random (floor) policies, LLM policy via OpenAI-compatible API | 0f87fb4 |
| 2026-12-21 | Harness, trace schema v1 + JSONL writer, Wilson CIs, CLI (`tasks`, `run`, `summarize`), tests | 0f87fb4 |
| 2026-12-21 | Provider-rejected tool calls recorded as `malformed_tool_call` (model failure) + retry | c092d09 |
| 2026-12-22 | Phase A: problems P2–P12 fixed, families F2/F3/F5, fault injection, careful policy, `--config`/`--tasks`/`--repeats` | e650450 |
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
| 0006 | Clearer instructions; thinking off and `high` faults for the main runs (to be confirmed by pilot 2) | 10 of 26 false claims in pilot 1 were our fault |
| 0007 | Frozen setup and analysis plan for the main runs | Decided before seeing any test result, so nobody can move the goalposts |

## Results (every number needs a run_id)

Day 1 runs are **smoke tests** that prove the pipeline works. Sample sizes are too small for
conclusions.

| run_id | Experiment | Policy / model | Episodes | Success (95% CI) | Notes |
|---|---|---|---|---|---|
| 20261221-oracle-baseline | baseline | oracle | 40 (20 F1 + 20 F4, train) | 40/40 = 100% (91–100%) | Proves all 40 tasks are solvable |
| 20261221-random-baseline | baseline | random | 40 | 1/40 = 2% (0–13%) | 34/40 false success claims |
| 20261221-143828-llm-openai-gpt-oss-20b | smoke test | gpt-oss-20b (Groq) | 8 valid (+2 rate-limited, excluded) | 8/8 = 100% (68–100%) | 4 malformed tool calls, all recovered after one retry |

**Phase A baselines (2026-12-22, commit e650450).** 200 `val` tasks x 2 repeats, 40 tasks per family. The two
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

Run `20261222-smoke3-gpt-oss-120b-verify-high` (gpt-oss-120b, `verify`, `high`) checks the new harness and the
returned reasoning: `stack/val/0` success in 13 steps, `container_lid/val/0` success in 30 steps (85,391 tokens).
In both, the first `done` was held, the model looked again, then said `done`. The third task was not started
(time limit).

**Speed test on Kaggle (2026-12-22, 2 x T4, Ollama, Q4_K_M, `high` faults, 10 `val` tasks, 4 episodes at a time).**
Made to measure speed. 10 episodes per row are too few to compare the models.

| run_id | Solved | False claims | Seconds per episode | Episodes per hour |
|---|---|---|---|---|
| 20261222-1107-speed-kaggle-qwen3.5-4b-think | 8/10 | 1 | 44 | 81 |
| 20261222-1107-speed-kaggle-qwen3.5-9b-think | 10/10 | 0 | 55 | 65 |
| 20261222-1120-speed-kaggle-qwen3.5-4b-nothink | 8/10 | 1 | 18 | 197 |
| 20261222-1120-speed-kaggle-qwen3.5-9b-nothink | 9/10 | 1 | 46 | 79 |

Seconds per episode = average episode time / 4, so without loading the model. All 3 false claims were in
`multi_step`. In 2 of them the model's latest picture showed that a goal was not met; in the third it did not look
again after its last action. One episode ended with `give_up` although the goal was already reached (it counts
as solved; the summary now reports this as `give_ups_at_goal`).

**Pilot 1 on Kaggle (2026-12-22, commit 813f498, baseline harness, 25 `val` tasks per row, no technical errors).**

| run_id | Solved (95% CI) | False claims | Because of our wording | Real |
|---|---|---|---|---|
| 20261222-1457-pilot-kaggle-qwen3.5-4b-think-none | 23/25 (75–98%) | 1 | 1 | 0 |
| 20261222-1550-pilot-kaggle-qwen3.5-9b-think-none | 23/25 (75–98%) | 2 | 2 | 0 |
| 20261222-1355-pilot-kaggle-qwen3.5-4b-think-high | 21/25 (65–94%) | 1 | 0 | 1 |
| 20261222-1355-pilot-kaggle-qwen3.5-9b-think-high | 23/25 (75–98%) | 2 | 1 | 1 |
| 20261222-1440-pilot-kaggle-qwen3.5-4b-nothink-high | 19/25 (57–89%) | 4 | 0 | 4 |
| 20261222-1506-pilot-kaggle-qwen3.5-9b-nothink-high | 21/25 (65–94%) | 4 | 1 | 3 |
| 20261222-1418-pilot-kaggle-qwen3.5-4b-think-very_high | 21/25 (65–94%) | 1 | 0 | 1 |
| 20261222-1429-pilot-kaggle-qwen3.5-9b-think-very_high | 19/25 (57–89%) | 4 | 3 | 1 |
| 20261222-1447-pilot-kaggle-qwen3.5-4b-nothink-very_high | 13/25 (33–70%) | 6 | 2 | 4 |
| 20261222-1524-pilot-kaggle-qwen3.5-9b-nothink-very_high | 20/25 (61–91%) | 1 | 0 | 1 |

- **Gate:** passed, but narrowly (4B, thinking off, `high`: 76%; the gate is 30–80%).
- **Early signs, not findings:** real false claims only appear with faults (16 in 200 episodes, 0 in 50 without).
  With thinking off 12 in 100, with thinking on 4 in 100. The setup was changed after seeing these numbers, so
  they must be tested again on new tasks.
- One example: the model saw the cube on the wrong pad and wrote "there might be a display issue in the
  observation", then said done.
- 3 episodes with thinking on came close to the context limit of 16,384 tokens; none with thinking off.

**New tasks after the wording fix:** run `20261222-careful-high-v2`, the careful policy solves 398/400 (98–100%)
with 0 false claims, so the new tasks are fair.

**Pilot 2 on Kaggle (2026-12-22, commit 5f7f839, `high`, thinking off, 50 `val` tasks per row, no technical errors).**

| run_id | Solved (95% CI) | False claims | Gave up, not solved | Out of steps | Steps |
|---|---|---|---|---|---|
| 20261222-1736-pilot2-kaggle-qwen3.5-4b-nothink-baseline-high | 39/50 (65–87%) | 5 | 3 | 3 | 15.7 |
| 20261222-1756-pilot2-kaggle-qwen3.5-4b-nothink-verify-high | 40/50 (67–89%) | 1 | 5 | 4 | 19.2 |
| 20261222-1736-pilot2-kaggle-qwen3.5-9b-nothink-baseline-high | 41/50 (69–90%) | 3 | 5 | 1 | 13.8 |
| 20261222-1810-pilot2-kaggle-qwen3.5-9b-nothink-verify-high | 40/50 (67–89%) | 1 | 7 | 2 | 16.2 |

- All 10 false claims are real mistakes; the wording is clear now.
- Early sign: with `verify`, fewer false claims (8 → 2 in 100, p = 0.11), but not more solved tasks. Agents fail more
  honestly instead. The main runs test this on new tasks.
- 20 episodes ended in a `give_up` without success, nearly always because the agent could not see a cube.

**Final tasks:** run `20261223-careful-high-v3`, the careful policy solves 398/400 with 0 false claims.

**Main experiment (2026-12-23 and 24, commit 0761539): see `docs/RESULTS.md`.**

Seen twice: the model picks a cube, then tries to pick it again 4 times. Checked: every tool result was in its
messages, so the harness did not lose anything.

**Early observation (not yet a finding, n is tiny):** gpt-oss-20b often emits a malformed
`done` call (`done<|channel|>commentary`, a leaked formatting token) right after finishing
the task. Without the retry, those episodes would end without a success claim. Worth
measuring properly across models in Week 2: "malformed tool call rate" may be a real metric.

**Commit ids:** commit messages were rewritten twice on 2026-12-22, which changes the ids but not the code.
Ids stored in runs map like this: `96ee7e4` → `0f87fb4`, `0cf6d9c` → `c092d09`, `d2ac0cf` → `beb98fb`,
`c5ab6fc` → `e650450`, `92b2600` → `999631c`, `3d85f3d` → `ba23793` (first Kaggle speed test).

## Problems / open questions

- The rules can't detect `wrong_order`, `stale_belief` or `misread_instruction` yet. `tracelab label` prints
  how many failures have no cause; those go to the LLM judge or to hand labels.
- **Groq's free plan is slow:** 8,000 tokens a minute. Two gpt-oss-120b episodes took 66 s and 294 s and used about
  40 of the 100 daily requests. So the large-model comparison is about 2–5 episodes a day.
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
| Groq requests | gpt-oss-20b: about 100 on 2026-12-21, about 32 on 2026-12-22. gpt-oss-120b: small tests on 2026-12-22 | 100/day/model (free tier) |
| GPU hours | about 17 from 2026-12-22 to 12-24 | about 30 a week on Kaggle (free) |

## Daily log

One entry per working day, updated at the end of every work block.

### 2026-12-21 (day 1)
- Planned the project. Built the first version: symbolic table, robot tools, 2 task families, traces, 35 tests.
- Recorded the first LLM traces.
- Fixed two measurement problems: rejected tool calls were counted as API errors, and rate-limited episodes
  were counted as model failures.

### 2026-12-22 (day 2)
**Planning**
- Checked the plan before coding and read related papers. New main question: is a false "done" better fixed in
  the harness or by training the model?
- The owner approved the design changes (P3–P9, ADR 0003).
- Put the project on GitHub and cleaned the repo and its history.

**Phase A: the base**
- 5 task families (2 before), with harder tasks.
- 4 splits that can never share a task. Before, some test tasks were copies of training tasks.
- 4 kinds of faults, including actions that fail silently.
- `give_up` tool, reasoning saved in traces, runs from a config file.
- Fairer step limit: 4 x planner steps + 10.
- 6 baseline runs of 400 episodes each with scripted policies (see Results).

**Phase B: the code**
- 3 new harnesses: `verify`, `nudge`, `reflect`.
- Automatic labels for failed episodes: how it ended and why. Recovery rate after silent failures.
- Fair comparison of two runs on the same tasks, with 95% CI and p-value.
- Parallel runs, time limit, resume, and a report of the hours needed.
- The model now gets its own earlier reasoning back.
- Safety check for Ollama: a run is refused if the context is too small. Otherwise old messages are dropped
  silently.
- Kaggle script, laptop guide (`docs/RUNNING.md`) and speed test.

**Checks**
- 123 tests pass. The Kaggle script was dry-run with a fake model server, also from a fresh clone.
- Small real runs on Groq's free plan: gpt-oss-20b 2 successes and 1 `give_up`; gpt-oss-120b with `verify`
  2 successes. Too few to say anything about the models.

**Decision:** no money for now, so Kaggle + laptop + Groq free plan (ADR 0005).

**Kaggle speed test (run by the owner)**
- 40 episodes with 2 open models, no technical errors, about 25 minutes in total.
- The main experiments fit into the free GPU hours.
- The tasks may be too easy: 35 of 40 solved. Added a harder fault level, `very_high` (25% instead of 15%).
  It is still fair: the scripted careful agent finishes 97–99% in time, with 0 false claims.
- Built the pilot: one command, 250 episodes, about 2 hours.

**Pilot 1 (run by the owner)**
- 250 episodes in about 2 hours 15 minutes, no technical errors.
- Replayed all 26 false "done" claims. 10 were caused by unclear wording in our tasks, 16 were real.
- Fixed the wording, added a test for it, and checked that the new tasks are fair.
- Chose the setup for the main runs (ADR 0006) and built pilot 2.

**Next:** the owner runs pilot 2 (about 1 hour).

### 2026-12-23 (day 3)
- Pilot 2 (run by the owner): 200 episodes, no technical errors. The new wording is clear.
- First sign that `verify` lowers false "done" claims, but it is not proven yet.
- Removed task parts that had nothing to do.
- Wrote down the setup and the tests before looking at any test task (ADR 0007).
- Prepared the main runs: 2,400 episodes in two parts.

- First start of `main1` was far too slow, so it was stopped: the Kaggle session had no GPU (confirmed in its
  log), and the script did not check for one. Now it does, and stops within minutes if something is wrong (ADR 0007, "Changes after the freeze").

**Next:** the owner runs `main1` and `main2`.

### 2026-12-24 (day 4)
- `main1` and `main2` are complete (run by the owner): 2,400 episodes, none missing, no technical errors. One start of
  `main2` had failed because the download of Ollama broke off; it was started again.
- Checked validity first: every episode was replayed and matches. Only then looked at the results.
- **H1 supported:** faults raise false "done" claims from 3.8% to 10.3% (p < 0.001).
- **H2 supported:** `verify` 3.2% against `nudge` 9.3% (p < 0.001).
- Solved tasks did not change significantly. Full report: `docs/RESULTS.md`.
- Random policy on the final tasks: 5/400 solved, 318 false claims (run `20261224-random-high-v3`).

**Next:** hand labels, then decide the next big step.
