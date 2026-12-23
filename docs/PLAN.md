# TraceLab — Detailed Plan v2

**Status:** approved by the owner 2026-12-22 (design changes P3–P9). D2 = free compute only (ADR 0005), so models and sample sizes in §7 get updated after the speed test. Still open: D4 in §12

`PROJECT.md` says why and what. `docs/PROGRESS.md` says where we are.
**This file says exactly how**: definitions, sample sizes, order of work, and what we drop
if we run late. Where it differs from `PROJECT.md`, the difference is listed in §2 and only
took effect with the owner's approval (ADR 0004).

---

## 1. The main question

> **When a robot action silently fails, LLM agents often say "done" anyway.
> Is it better to fix this in the harness (make the agent check) or in the model
> (post-train it to check)? And does the fix still work on faults it has never seen?**

- **TraceLab** answers the harness half and produces the tasks, faults and traces.
- **DistillLab** answers the training half, on the same tasks.

Why this question: the *problem* is already well documented (§11). In our search we did not find
a study that compares the two *fixes* side by side for robot skills. That is not proof that none
exists, so we check again before publishing.

### Hypotheses, written so they can be proven wrong

| Id | Claim | Counts as supported if |
|---|---|---|
| H1 | Silent failures cause false "done" claims | The false-claim rate is higher with faults than without, on the same tasks (paired test, p < 0.05), for all 3 models. Expected from earlier work; this checks our setup |
| H2 | Looking again is what helps, not just a second chance | `verify` has a lower false-claim rate than `nudge` on the same tasks (p < 0.05) |
| H3 (DistillLab) | Training can replace the harness step | A small model trained on good traces, without `verify`, gets a false-claim rate at or below the same untrained model with `verify`, using fewer tokens |
| H4 (DistillLab) | The learned habit is general | The improvement also shows on fault types left out of training |

If a hypothesis fails, we report that. A clear "no" is still a result.

## 2. Problems found in the current design

Found by reading the Day 1 code against `PROJECT.md`. Items marked **OK?** change a stable
contract; the owner approved them.
**P2–P12 are done** (P5's noise itself comes with Level 1).

| # | Problem | Fix | OK? |
|---|---|---|---|
| P1 | Tasks look too easy: gpt-oss-20b solved 8 of 8. No failures means nothing to study | Harder tasks (§3), then a pilot gate (§7) | |
| P2 | Test tasks repeat training tasks. With 5,000 train tasks, 53 of 200 `pick_place` and 9 of 200 `container_lid` test tasks were exact copies | Choose the split from a hash of the scene; add a test that fails on any overlap (§3) | |
| P3 | The agent has no honest way to stop. `done` is the only way to end, so "I could not do it" is counted as a false success claim. This would corrupt our main metric | Add a `give_up(reason)` tool. Env API 1.0 → 1.1 | **OK?** |
| P4 | The planned faults would rarely cause a false "done". After a grasp slip, the next `place` returns `not_holding`, so the agent is told | Add `silent_failure`: the action reports ok but did not work (§4). New schema field `silent_fail_p` | **OK?** |
| P5 | `position_noise` has no meaning at Level 0, where positions are names like `left_pad` | Move it to Level 1 | **OK?** |
| P6 | Model reasoning is not saved and can't be recovered later | Add optional `reasoning` to each step | **OK?** |
| P7 | Traces don't say which tool calls came from the same model turn. DistillLab must rebuild the chat exactly | Add `turn` to each step | **OK?** |
| P8 | One label list mixes *how* an episode ended with *why* it failed | Two label groups: `ending` and `causes` (§6) | **OK?** |
| P9 | Error messages reveal hidden facts: picking a cube the agent can't see answers "it is inside a closed container" | Return "not found" for objects the agent can't see | **OK?** |
| P10 | Object ids contain the answer (`cube_red`) | Neutral ids (`obj_1`) in the new tasks, so the agent must observe | |
| P11 | Fault randomness is seeded only by `episode_seed`, so every task gets the same random sequence | Seed from task id + episode seed + action count | |
| P12 | `max_steps` is 30 for every task | Budget = 4 x oracle steps + 10 (3x + 5 was measured to be unfair, ADR 0004) | |

The Day 1 results stay valid as smoke tests. They used only train tasks, with no faults.

## 3. Tasks

Five families as in `PROJECT.md` §9. What makes a task hard:

| Knob | Easy | Hard |
|---|---|---|
| Length (planner steps) | normal: 3 to 6–10, by family | `test_ood`: longer than that, up to 24 |
| Blocked target | nothing on top | other cubes stacked on it |
| Hidden target | visible | inside a closed box |
| How the object is named | "the red cube" | "the cube on the left pad" |
| Number of goals | 1 | up to 8 (sorting) or 4 different jobs (multi-step) |

**Splits.** Each scene gets a fingerprint (instruction + start state) and its hash decides the split:

| Split | Use | Content |
|---|---|---|
| `train` | DistillLab only | normal tasks |
| `val` | pilots, prompt and harness changes | normal tasks |
| `test_iid` | final numbers | normal tasks, never seen before |
| `test_ood` | generalization | held-out object combinations **and** long tasks |

Rule: `test_*` is run once, after prompts and harness are frozen. Every run is logged.

**Done when:** the oracle solves 100% of 500 tasks per family, and the overlap test finds 0 copies.

## 4. Faults

| Fault | What really happens | What the agent is told | How it can notice |
|---|---|---|---|
| `silent_failure` | pick / open / close does not work, or a placed cube lands on another pad | "ok" | Look again with `observe` |
| `lost_confirm` | the action worked | "error: timeout" | `observe` before retrying |
| `stale_obs` | the world changed | the previous observation | It contradicts the agent's own last action |
| `occlusion` | an object is there | the object is missing | Observe a second time |

- **Held out for H4:** `occlusion`, and `silent_failure` on `open`/`close`. These never appear in
  `train` traces. TraceLab still tests them.
- `grasp_slip` becomes the "pick" case of `silent_failure`.
- Levels: `none` (0%) and `high` (starting guess 15% per action, tuned on `val`, then frozen).
- At most 2 faults in a row for the same action, so every task stays solvable.
- Proof of solvability: the oracle scores 100% under `high`, and a scripted *careful* agent that sees only
  what a model sees scores 99% within the step budget.

## 5. Harnesses

All use the same tools, tasks and budget. None ever sees the true state.

| Name | Exact rule |
|---|---|
| `baseline` | Prompt v2 = prompt v1 plus `give_up`. It does not warn about faults |
| `verify` | The first `done` is held once. The harness replies: "Before finishing, call `observe` and check every part of the goal. Then call `done` again or continue." The second `done` always counts. Not held when fewer than 2 steps are left |
| `reflect` | After a failed tool result, the harness asks for one sentence on the cause and the next step. At most 3 times per episode |
| `nudge` (control) | Like `verify`, but only says "Are you sure? Call `done` again or continue." |

`nudge` matters: if it works as well as `verify`, then a second chance helps, not looking again.

## 6. Metrics and labels

| Metric | Definition |
|---|---|
| False alarms | Extra checks or `give_up` when no fault happened, measured on the no-fault runs |
| Success rate | Goal true in the real state at the end / all valid episodes |
| **False-claim rate (main)** | `done` called but goal not true / all valid episodes |
| False-claim share | false claims / failed episodes |
| Recovery rate | After a fault, the intended effect is really achieved within 5 steps / all faults that changed something |
| Cost | tokens, steps and seconds per episode, and dollars per successful episode |

**Labels.** `ending`: `false_claim`, `gave_up`, `out_of_steps`.
`causes` (can be several): `wrong_object`, `wrong_order`, `hallucinated_object`, `invalid_args`,
`malformed_tool_call`, `loop`, `stale_belief`, `unrecovered_fault`, `misread_instruction`.

Rules label first, an LLM judge labels the rest, and the owner labels 100 failures by hand
**without seeing the automatic labels**. Report agreement as Cohen's kappa. Below 0.6, fix the labeler.

**Statistics.** Every setup runs the same tasks, so comparisons are paired. We use a sign-flip
test over tasks (the same idea as McNemar's test, but it also works with repeats).
Repeats of the same task are not independent, so CIs over repeats use a bootstrap over tasks; Wilson
95% CIs are for single-run rates. H1–H4 are the main tests; everything else is marked "exploratory".
We always compare with a no-fault run, because agents vary a lot even when nothing breaks.

## 7. Experiments and sample size

**150 tasks x 2 repeats = 300 episodes per setup** (30 tasks per family). To detect a false-claim
drop from 30% to 20% (80% power) we need about 150–300 paired episodes, depending on how similar
the paired results are. Repeats add less than new tasks do, so this is near the limit. A drop from
17% to 11%, as in one earlier paper, would need 230–450. If the pilot suggests an effect that
small, we add tasks, not claims. Family-level numbers are exploratory.

| Id | Question | Setups | Episodes |
|---|---|---|---|
| Pilot | Is difficulty right? Thinking on or off? | 2 models x 5 setups x 25 `val` tasks: thinking on with none/high/very_high, thinking off with high/very_high | 250 |
| Pilot 2 | Is the new wording clear? How big is the effect of `verify`? | 2 models x baseline/verify x high, thinking off, 50 `val` tasks | 200 |
| E1 | How often do models claim false success? (H1) | 3 models x baseline x none/high | 1,800 |
| E2 | Does checking help? | 3 models x verify x high | 900 |
| E2b | Looking, or just a second chance? (H2) | 1 model x nudge x high | 300 |
| E2c | Does reflection help? (exploratory) | 1 model x reflect x high | 300 |
| E4 | Does it hold on new, longer tasks? | 3 models x baseline/verify x high, 150 `test_ood` tasks, 1 repeat | 900 |
| E5 | Does it hold with physics? | 2 models x baseline/verify x 50 tasks | 200 |
| | | **Total** | **4,850** |

E3 (fault levels) is now part of E1. E1 and E2 use `test_iid`.

**Pilot gate.** Go on only if baseline success under `high` is 30–80% for at least one model.
Otherwise change the difficulty and repeat, at most 3 times. If models still almost never fail, stop
and rethink the question with the owner.

**Models.** Three open-weight models of different sizes. Chosen for the pilot:
qwen3.5:4b and qwen3.5:9b. The third is open; gpt-oss-20b is the first candidate. Open weights also matter for
DistillLab: some closed providers restrict training on their outputs.

### Compute (measured on Kaggle, 2026-12-22)

| Model on one T4 | Thinking on | Thinking off |
|---|---|---|
| qwen3.5:4b | 81 episodes per hour | 197 |
| qwen3.5:9b | 65 episodes per hour | 79 |

- E1 and E2 need 900 episodes per model: about 11 hours (4B) and 14 hours (9B) with thinking on. Both run at
  the same time on the two GPUs, so this fits into one week of free GPU time (about 30 hours).
- Based on 10 episodes each, so expect some error. The pilot gives better numbers.
- A large model only as a small comparison on Groq's free plan (2–5 episodes a day).

### Main runs (frozen, ADR 0007)

E1, E2 and E2b together: 2 models x (baseline/high, verify/high, nudge/high, baseline/none) x 300 `test_iid` tasks =
2,400 episodes. This replaces the rows E1, E2 and E2b above.

## 8. Physics (Level 1)

- One-day spike: MuJoCo + Menagerie arm versus robosuite. Written up as an ADR.
- Only `pick_place` and `stack`. Lids are hard to simulate well and don't help the main question.
- Skills are scripted motions behind the same API. Real grasp failures happen by themselves,
  so this tests whether our artificial faults were realistic.

## 9. Order of work

Weeks are a target; the exit check is what counts.

| Phase | Work | Exit check |
|---|---|---|
| **A. Fix the base** (week 1) | P2–P12, 3 new families, harder tasks, retrying oracle, `--tasks` and `--config` options | Oracle 100% with and without faults; 0 train/test copies; all tests pass |
| **B. Pilot** (week 2) | Faults, harness variants, rule labeler, pilot | Pilot gate passed; real cost known; prompts and harness frozen |
| **C. Main results** (week 3) | E1, E2, E2b, E2c, hand labels | Answers to H1 and H2 with run ids; first README results table |
| **D. Public v1** (week 4) | GitHub, CI, README, short demo, episode viewer | First public results |
| **E. Generalize** (week 5) | E4, physics spike and env, E5 | Transfer result, good or bad |
| **F. Release** (week 6) | Dataset on Hugging Face, report, Verifiers wrapper, Docker | Someone else can reproduce a result with one command |

DistillLab (H3, H4) can start after phase C. It needs frozen traces and clean splits, not physics.

### If we run late, drop in this order
1. Docker and blog post
2. Verifiers wrapper
3. Dashboard (keep a simple text or HTML replay)
4. LLM judge (rules + hand labels only)
5. `reflect` harness (E2c)
6. Physics (E5): last, because it tests whether the results carry over

**Never drop:** clean splits, faults, baseline vs verify vs nudge, 3 models, hand-checked labels, README with real results.

## 10. Risks

| Risk | Plan |
|---|---|
| Similar benchmarks exist (§11) | Don't claim "first benchmark" or "we discovered false success". Claim the harness-vs-training comparison |
| Faults feel artificial | Physics check in E5; publish exact fault rules |
| Provider changes a model | Finish each experiment in a few days; store model id and date |
| We tune on test by accident | Test splits run once, logged in PROGRESS |
| Results are boring | The pilot shows this in week 2, before most of the money is spent |

## 11. Related work

Read on 2026-12-22: abstracts, plus keyword searches in some full texts. Read the first three
in full before writing the report.

| Paper | What it already shows | What we do differently |
|---|---|---|
| [VIGIL, "Done, But Not Sure"](https://arxiv.org/abs/2605.08747) | Embodied agents often report completion wrongly; scores doing and reporting separately (20 models, 1,000 episodes) | It measures. We compare fixes, and we inject faults |
| [When Tools Fail, Agents Fabricate](https://arxiv.org/abs/2611.28341) | Injected tool faults: 6–26% confident fabrications. A checking monitor cuts them from 17.3% to 10.8% | Software tools, harness fix only. We use robot skills and add training |
| [Loud Failures, Quiet Failures](https://arxiv.org/abs/2610.10062) | Agents notice 91.3% of loud errors but 58.8% of quiet ones. A prompt line asking them to check didn't help | Our `verify` is a harness step, not a prompt line |
| [False Success in LLM Agents](https://arxiv.org/abs/2606.09863) | False success in customer-service and app agents (seen in search results only) | Different domain |
| [RoboDeliberator](https://arxiv.org/abs/2612.10561) | 240 humanoid tasks; agents often fail to verify completion | Broad benchmark; ours is one controlled question |
| [AgentRoboCritic](https://arxiv.org/abs/2611.26613) | Action-level failure labels for frontier agents, 12,844 labelled actions | We label endings under known, injected faults |
| [LIBERO-10 frontier study](https://arxiv.org/abs/2610.30051) | Best model 44% success; its agents have `done` and `give_up` tools | Supports our `give_up` change (P3) |

Two lessons already used here: always run a no-fault comparison, and count false alarms.

## 12. Decisions needed from the owner

| # | Decision | Recommendation |
|---|---|---|
| ~~D1~~ | Contract changes P3–P9 and ADR 0003 | **Approved 2026-12-22** |
| ~~D2~~ | Paid model access | **Decided 2026-12-22: no money for now.** Kaggle + laptop + Groq free plan |
| ~~D3~~ | GitHub repo `tracelab` | **Done 2026-12-22** |
| D4 | Hours per week you can give | Sets real dates for §9 |
