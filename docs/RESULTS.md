# Results of the main experiment

2,400 episodes on 300 test tasks, 2026-12-23 and 2026-12-24, commit 0761539. The setup and the two main tests were
fixed before any test task was run ([ADR 0007](decisions/0007-frozen-setup-and-analysis-plan.md)). No episode is
missing, there were no technical errors, and every episode was replayed and matches its trace.

## In short
1. **Faults cause false "done" claims.** They rise from 3.8% to 10.3%.
2. **Looking again fixes most of them, much more than just asking "are you sure?".** 3.2% against 9.3%. Asking
   helped the 9B model but not the 4B model.
3. **Checking makes the agent more honest, not clearly more skilled.** The gain in solved tasks (72.8% to 75.5%)
   could be chance.

## Main tests (both models together, 300 tasks, paired)

| | Comparison | False "done" claims | Difference (95% CI) | p | Supported? |
|---|---|---|---|---|---|
| H1 | no faults → faults | 3.8% → 10.3% | +6.5 points (3.5 to 9.5) | < 0.001 | **Yes** |
| H2 | "are you sure?" → look again | 9.3% → 3.2% | −6.2 points (−8.7 to −3.8) | < 0.001 | **Yes** |

Both also hold at the stricter p < 0.025, and both point the same way in both models. Taken alone, H1 is not
significant for the 4B model (p = 0.07) and H2 is not significant for the 9B model (p = 0.30).

## All setups (300 episodes each)

| Model | Faults | Harness | Solved | False "done" | Gave up, not solved | Out of steps, not solved | Steps |
|---|---|---|---|---|---|---|---|
| 4B | none | `baseline` | 83.3% | **6.0%** | 5.3% | 5.3% | 12.3 |
| 4B | high | `baseline` | 66.3% | **10.0%** | 11.3% | 12.3% | 16.8 |
| 4B | high | `nudge` | 61.7% | **14.3%** | 8.0% | 16.0% | 18.5 |
| 4B | high | `verify` | 69.7% | **3.7%** | 10.3% | 16.3% | 20.1 |
| 9B | none | `baseline` | 92.7% | **1.7%** | 5.7% | 0.0% | 10.1 |
| 9B | high | `baseline` | 79.3% | **10.7%** | 8.0% | 2.0% | 15.2 |
| 9B | high | `nudge` | 84.3% | **4.3%** | 10.0% | 1.3% | 16.6 |
| 9B | high | `verify` | 81.3% | **2.7%** | 14.0% | 2.0% | 17.3 |

## Why does looking help? (exploratory)
- **Silent failures are the problem.** In the baseline with faults, 57 of the 62 false claims came from the 346
  episodes with at least one silent failure (16%). Other faults: 4 of 167. No fault hit: 1 of 87.
- **The two models react differently to "are you sure?".** The 9B model looked again on its own in 133 of 254 cases
  (52%), and its false claims fell from 10.7% to 4.3%. The 4B model never looked (0 of 218) and simply said "done"
  again; its rate did not fall (10.0% to 14.3%). When told to look, both did (95% and 99%), and both ended near 3%.
- **Boxes are the hardest.** The clearest effects are in `container_lid`: 0% → 19.2% with faults, and 19.2% → 2.5%
  from nudge to `verify`. In the other families alone the effects are smaller and not significant.
- **The price of `verify`:** 2.7 more steps and 26% more tokens per episode than the baseline.

## Limits
- Two small models of one family (qwen3.5 4B and 9B, thinking off), one prompt, one fault level.
- A symbolic simulator with artificial faults. No physics yet.
- The exploratory part was not planned in advance. It suggests ideas; it does not prove them.
- 2 of the 160 false claims may come from our wording. They stay in the numbers.
- In 5 tasks an episode came close to the context limit. Without these tasks both results stay the same
  (+6.1 and −6.3 points).

## Runs
- `20261224-1205-main2-kaggle-qwen3.5-4b-nothink-baseline-none`
- `20261223-1441-main1-kaggle-qwen3.5-4b-nothink-baseline-high`
- `20261224-0950-main2-kaggle-qwen3.5-4b-nothink-nudge-high`
- `20261223-1644-main1-kaggle-qwen3.5-4b-nothink-verify-high`
- `20261224-1333-main2-kaggle-qwen3.5-9b-nothink-baseline-none`
- `20261223-1441-main1-kaggle-qwen3.5-9b-nothink-baseline-high`
- `20261224-0950-main2-kaggle-qwen3.5-9b-nothink-nudge-high`
- `20261223-1752-main1-kaggle-qwen3.5-9b-nothink-verify-high`
