# 0007 — Frozen setup and analysis plan for the main runs

**Status:** written on 2026-12-23, before any model ran on `test_iid`. After the main runs start, nothing
here changes. If something has to change, it is reported as a change.

## What pilot 2 showed (200 episodes on `val`)
- The new wording is clear: all 10 false claims were read again and all are real model mistakes.
- False claims: baseline 8 in 100, `verify` 2 in 100. Both models together, 50 tasks: difference −6 points, 95%
  CI −12 to 0, p = 0.11. **Too few tasks to prove anything.**
- Success did not change: 80 in 100 for both. `verify` uses more steps (+3.5 and +2.5 per episode).
- Last fix before the freeze: some jobs had nothing to do ("put the cube that starts inside the white box in
  the white box"). Such jobs are now left out. The careful policy solves 398/400 of the new tasks.

## Frozen
| Part | Choice |
|---|---|
| Models | qwen3.5:4b and qwen3.5:9b through Ollama (Q4_K_M), temperature 0, thinking off |
| Tasks | `test_iid`, 60 per family = 300 tasks, 1 episode each. More tasks instead of 2 repeats of 150: repeats add less |
| Faults | `high` (15% each), and `none` |
| Harnesses | `baseline`, `verify`, `nudge`; prompt v2; step budget 4x + 10 |
| Setups per model | baseline/high, verify/high, nudge/high, baseline/none = 1,200 episodes per model, 2,400 in total |

## Main tests, decided now
Both models are analysed together. The task is the unit (300 tasks), with the paired sign-flip test and a
bootstrap 95% CI from `tracelab compare`. Supported means p < 0.05 **and** the same direction in both models.

| Id | Question | Comparison | Measure |
|---|---|---|---|
| H1 | Do faults cause false claims? | baseline/high against baseline/none | false-claim rate |
| H2 | Does looking help more than a second chance? | `verify` against `nudge`, both high | false-claim rate |

Because there are two main tests, we also report whether they hold at p < 0.025.

**Everything else is exploratory** and is called that in the report: `verify` against baseline, success, `give_up`,
steps, tokens, repaired faults, single families, single models.

## Rules
- Episodes with technical errors are rerun with `--resume`, and their number is reported.
- All runs are reported, also if the result is boring or goes against us.
- Every false claim that looks like our fault is listed, but it stays in the main numbers.

## Limits we already know
- H1 was planned for 3 models. There is no money for a large one, so it is 2 small models of one family. A third
  model (gpt-oss-20b) may follow as a separate check.
- If the true rates are 5% (`nudge`) and 2% (`verify`), we need about 600 episodes per harness. We have exactly 600.
  A smaller difference would probably be missed.
- Symbolic simulator, no physics.

## Changes after the freeze
- **2026-12-23, first start of `main1` (commit 4eb9c3f) stopped by us.** It was 10 or more times slower than the
  pilots, and episodes ended in timeouts. Its log confirms that the session had no GPU ("No NVIDIA/AMD GPU
  detected"), so the models ran on the processor. We saw a few log lines, but no results were analysed. The part is repeated from
  the beginning with the same models, tasks, faults, harnesses and tests.
- Only the start-up changed: the script now needs 2 GPUs and at least 10 tokens per second, uses the same
  Ollama version as the pilots (0.40.25), and stops after 8 technical errors in a row.
- **2026-12-24:** `main2` was started again after the download of Ollama broke off in its first minute. No episode had
  been played. Nothing else changed. Results: `docs/RESULTS.md`.
