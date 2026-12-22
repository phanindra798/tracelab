# 0004 — Env API 1.1 and trace schema 1.1

**Status:** accepted (owner approved P3–P9 on 2026-12-22; items marked * were added while
building and still need the owner's OK) · 2026-12-22

## Context
Reading the Day 1 code against the plan showed design problems that would spoil the main metric
(false success claims) or the DistillLab training data. Nothing was published yet.

## Decision

| Change | Why |
|---|---|
| New tool `give_up(reason)`, new termination `give_up` | Before, an honest "I can't" had to be reported as `done` |
| New fault `silent_failure` (`silent_fail_p`), replaces `grasp_slip` | The planned faults would almost never lead to a false `done` |
| `silent_fail_tools`* | Needed to keep silent lid failures out of the training data (H4) |
| New error code `timeout`* | What `lost_confirm` reports |
| `position_noise` only at Level 1 | Positions at Level 0 are names |
| Trace: `turn`, `reasoning` per step | DistillLab must rebuild the exact chat |
| Trace: labels split into `ending` and `causes` | *How* it ended and *why* it failed are different questions |
| Hidden objects answer "no visible object", like objects that don't exist | Errors must not reveal what the agent can't see |
| Splits `train`, `val`, `test_iid`, `test_ood`, chosen by a hash of the scene. `tasks/splits.yaml` removed | Seed ranges did not prevent copies. The rules now live in one place, `tasks/generator.py` |
| Step budget per task: 4 x planner steps + 10* | See below |

`steps[].observation` is the fault-free view. What the agent really saw is in the `observe` results.

## The step budget
The plan said 3 x steps + 5. The *careful* policy (scripted, knows only what the tools tell it, looks
after every action) showed that this is unfair. Measured under `high` faults on 1,200 episodes per
family (100 tasks x 4 splits x 3 seeds):

| Budget | Episodes finished in time, worst family – best family |
|---|---|
| 3x + 5 | 79.7% – 92.8% |
| **4x + 10** | **99.1% – 99.9%** |
| no limit | 100% (6,000 of 6,000) |

With the smaller budget, careful agents would have been punished for checking, which is the very
behaviour we study.

## Consequences
- Day 1 task ids now mean different tasks. Day 1 runs can only be repeated from their own commit.
- Traces with schema 1.0 can still be read.
- If a model fails, the environment is not the excuse: the information was there.
