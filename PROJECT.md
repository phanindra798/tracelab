# TraceLab — Project Context (read this first, every session)

> **This file is the single source of truth for WHY and WHAT we are building.**
> `docs/PROGRESS.md` is the single source of truth for **WHERE WE ARE**.
> If the chat history was compacted, or you are unsure about anything said earlier,
> **do not guess**: re-read this file, `docs/PROGRESS.md`, `docs/decisions/`, and
> `git log --oneline -20` before acting. Files are the memory, not the chat.

---

## 1. One-line pitch

An open benchmark and agent harness where **LLM agents control a simulated robot arm
through a skills API**. Every step is recorded as a trace, failures are classified
(why did it fail?), and models and harness designs are compared with honest statistics.

## 2. Why this project exists

- An open question in robotics: can generalist LLMs, given good skills and a good harness,
  control robots reliably? This project should produce real evidence about it.
- The work covers the full research loop:
  problem → hypothesis → working system → experiments → evidence → improvement.
- **This is project 1 of 2.** Project 2 (**DistillLab**) post-trains a small LLM using
  TraceLab's environments and traces. So TraceLab must provide a **stable env API (§7)**
  and **clean, versioned traces (§8)**.

## 3. The problem

LLM agents that control robots fail in ways that are hard to see. They pick the wrong
object, act on stale observations, repeat failed actions, or claim "done" when the task
is not done. Teams need:

1. environments where success is checked **programmatically** (from the true sim state),
2. **full traces** of every step,
3. **failure analysis** that explains *why* an episode failed,
4. **fair comparisons** across models and harness designs, with statistics.

## 4. Research questions and hypotheses

- **RQ1:** Where do LLM robot agents fail? (distribution of failure types per model and task family)
- **RQ2:** Which harness designs improve reliability? (explicit verify step, reflection after failure, re-observe before acting)
- **RQ3:** How does performance degrade under injected faults (grasp slips, stale or noisy perception, lost confirmations)?
- **RQ4:** How well does performance generalize to held-out layouts and longer task horizons?
- **RQ5:** Do results on the fast symbolic env (Level 0) transfer to the physics env (Level 1)?

The hypotheses and how each is tested are in `docs/PLAN.md` §1. The main question: when an action
silently fails, is a false "done" better fixed in the harness or by training the model?

## 5. Scope

**In scope:** tabletop manipulation (pick, place, stack, sort, containers with lids),
one arm, skill-level control by the LLM, fault injection, traces, failure analysis,
statistics, dashboard, public dataset release.

**Out of scope for now:** the LLM controlling joints directly, multi-robot, real hardware.
**Stretch goals:** rendered camera images as LLM input; a cheap real arm (e.g. SO-101)
later — always report real-robot results separately from simulation.

## 6. Architecture

```
Task spec (YAML) + seed
   └─> Scene generator ──> Env (RobotEnv interface)
                              ├─ Level 0: SymbolicTabletop (pure Python, fast, no physics)
                              └─ Level 1: Physics arm in MuJoCo (same API)
                                   ▲
                      Fault injector (wraps the env)
                                   ▲
   Agent harness (LLM via OpenAI-compatible API, tool calling)
                                   │
                                   ▼
   Trace writer (JSONL / Parquet, schema v1)
                                   │
                                   ▼
   Analysis: success predicates · failure classifier · metrics + confidence intervals
                                   │
                                   ▼
   Dashboard (Streamlit): episode replay, model comparisons
```

**Key design rule:** the harness only talks to the `RobotEnv` interface, so Level 0 and
Level 1 are swappable. Build and test everything on Level 0 first (fast, no GPU), then
plug in Level 1.

## 7. Environment and Skills API — STABLE CONTRACT (DistillLab depends on it)

`RobotEnv` (Python Protocol):

- `reset(task_id: str, seed: int) -> Observation`
- `step(tool_call: ToolCall) -> ToolResult`
- `observation() -> Observation` — what the agent may see (can be stale/noisy under faults)
- `true_state() -> State` — ground truth. **Never shown to the agent.** Used by success predicates and analysis.
- `is_success() -> bool` — always evaluated on `true_state()`

Tools exposed to the LLM (JSON schemas, tool calling):

| Tool | Args | Effect |
|---|---|---|
| `observe` | – | Returns objects `{id, type, color, position, held, inside, on_top_of}`, containers `{id, is_open}`, gripper state |
| `pick` | `object_id` | Grasp an object |
| `place` | `object_id`, `target` | Place on a location id, inside a container, or on top of an object (stacking) |
| `open` | `container_id` | Open a lid |
| `close` | `container_id` | Close a lid |
| `done` | `summary` | Agent claims the task is complete; ends the episode |
| `give_up` | `reason` | Agent stops without claiming success; ends the episode |

`ToolResult = {ok: bool, message: str, error_code: str | null}`

Versioning: `env_api_version = "1.1"` (ADR 0004). Any breaking change needs a version bump,
an ADR in `docs/decisions/`, a note in PROGRESS, and the owner's approval.

## 8. Trace schema — STABLE CONTRACT

Current version: **1.1**. The code in `traces/schema.py` is the exact definition; ADRs 0003 and 0004
list what changed since this first draft of 1.0.

One JSON object per episode (JSONL), exportable to Parquet. Define it with Pydantic
in `src/tracelab/traces/schema.py` and validate every written trace.

```json
{
  "schema_version": "1.0",
  "episode_id": "uuid",
  "run_id": "experiment run id",
  "git_commit": "short sha",
  "created_at": "ISO-8601",
  "task": {"task_id": "...", "family": "pick_place", "split": "train|val|test",
           "seed": 0, "instruction": "Put the red cube in the box and close the lid."},
  "env": {"level": 0, "env_api_version": "1.0",
          "faults": {"grasp_slip_p": 0.0, "stale_obs_p": 0.0, "pos_noise_std": 0.0,
                     "lost_confirm_p": 0.0, "occlusion_p": 0.0}},
  "agent": {"model": "...", "provider": "groq|ollama|vllm|scripted",
            "temperature": 0.0, "harness": "baseline|verify|reflect",
            "max_steps": 30, "prompt_version": "v1"},
  "steps": [
    {"t": 0, "observation": {}, "model_output": "raw text",
     "tool_call": {"name": "pick", "args": {"object_id": "cube_red"}},
     "tool_result": {"ok": true, "message": "...", "error_code": null},
     "true_state_hash": "...", "fault_injected": null,
     "latency_ms": 0, "input_tokens": 0, "output_tokens": 0}
  ],
  "outcome": {"success": false, "claimed_success": true, "n_steps": 0,
              "total_tokens": 0, "cost_usd": 0.0, "wall_time_s": 0.0,
              "termination": "done|max_steps|error"},
  "labels": {"failure_types": ["premature_done"],
             "labeler": "rules|llm_judge|human", "notes": ""}
}
```

## 9. Task families and splits

| Id | Family | Example |
|---|---|---|
| F1 | `pick_place` | Put the red cube on the blue pad |
| F2 | `sort_by_color` | Put all red objects in the left bin, all blue in the right |
| F3 | `stack` | Stack the cubes: green on yellow on red |
| F4 | `container_lid` | Open the box, put the cube inside, close the lid |
| F5 | `multi_step` | Combinations of the above, 6–12 steps |

Splits: `train` / `val` / `test_iid` / `test_ood`, chosen by a hash of the scene, so no task is in
two splits. **`test_ood` = held-out object combinations + longer tasks.** Never tune prompts or
harness on a test split. The rules are in `tasks/generator.py`. Every task must be solvable — the
scripted oracle (§12) must solve 100%.

## 10. Fault injection

| Fault | Meaning |
|---|---|
| `silent_failure` | the tool reports ok, but the action did not work (or a placed cube landed elsewhere) |
| `lost_confirm` | the action worked, but the result says timeout |
| `stale_obs` | `observe` returns the previous picture |
| `occlusion` | an object is missing from the observation |
| position noise | Level 1 (physics) only |

Levels: `none` / `high`, plus `train_high` for DistillLab training data. Faults are seeded and
recorded per step in the trace (`fault_injected`). Details: `docs/PLAN.md` §4.

## 11. Failure taxonomy v1

`wrong_object`, `premature_done` (claimed success but failed), `gave_up`,
`loop` (same failing action 3+ times), `invalid_args`, `stale_belief`
(acted on outdated info despite evidence), `wrong_order`, `hallucinated_object`,
`budget_exceeded`, `unrecovered_fault`.

Labeling pipeline: **rules first → LLM judge for the rest → human check of a random
100 episodes.** Report agreement between rules/judge and human labels.

## 12. Metrics, baselines and statistics

- Metrics: success rate, **false-success-claim rate**, recovery rate after an injected
  fault, steps to success, tokens and $ per episode, latency per action, per-family breakdown.
- Statistics: **Wilson 95% confidence intervals** for rates; at least 3 seeds per
  configuration when sampling is involved; no claims from a single run.
- Baselines: **random policy** (floor), **scripted oracle** (ceiling, also proves tasks
  are solvable), then the LLMs.

## 13. Planned experiments

| Id | Experiment |
|---|---|
| E1 | Model comparison (3–5 models, Level 0, no faults) |
| E2 | Harness variants: baseline vs verify vs reflect |
| E3 | Fault levels: none / low / high |
| E4 | Generalization on the test split |
| E5 | Level 1 (physics) vs Level 0 — does symbolic success transfer? |

Every experiment = a config file in `experiments/`, outputs in `results/<run_id>/`,
and a summary row in `docs/PROGRESS.md`.

## 14. Tech stack

- Python 3.11+, `uv`, Pydantic v2, PyYAML, pytest, ruff
- `openai` Python client against OpenAI-compatible endpoints:
  Groq (`https://api.groq.com/openai/v1`), Ollama (`http://localhost:11434/v1`), vLLM later
- Level 1 physics: MuJoCo (arm model from MuJoCo Menagerie, or robosuite) —
  **final choice made by a 1-day spike, recorded as an ADR**
- Analysis: DuckDB + Parquet, pandas, matplotlib (PostgreSQL later only if needed)
- Dashboard: Streamlit
- Docker, GitHub Actions CI
- Release: Hugging Face Hub dataset; a wrapper for Prime Intellect's **Verifiers**
  library as an open-source contribution

## 15. Repository layout

```
tracelab/
  PROJECT.md  README.md  pyproject.toml  .env.example  .gitignore
  src/tracelab/
    envs/       base.py  dynamics.py  symbolic.py  mujoco_env.py
    tasks/      families.py  generator.py  planner.py
    skills/     schemas.py
    faults/     injector.py
    harness/    agent.py  variants.py  llm_client.py  prompts/
    policies/   random_policy.py  oracle.py  careful.py
    traces/     schema.py  writer.py  store.py
    analysis/   predicates.py  replay.py  classify.py  metrics.py  stats.py
    dashboard/  app.py
    cli.py
  experiments/            (one YAML per experiment)
  results/                (gitignored except small summaries)
  tests/
  scripts/   kaggle.py
  docs/  PROGRESS.md  PLAN.md  RUNNING.md  decisions/  report/
```

## 16. Milestones (about 6 weeks)

| Week | Goal |
|---|---|
| W1 | Level 0 env, 5 task families, skills API, harness with 1 model, trace writer, oracle, tests |
| W2 | Fault injection, random + oracle baselines, metrics + CIs, 3 models, first results table; physics spike + ADR |
| W3 | Level 1 MuJoCo env with the same API; failure classifier + human check |
| W4 | Full experiment matrix (E1–E4); dashboard with episode replay; README results |
| W5 | E5; Hugging Face dataset release; Verifiers wrapper + upstream PR; demo video; report v1 |
| W6 | Buffer: Docker, CI polish, blog post |

## 17. Definition of done

- One command reproduces results, e.g. `uv run tracelab run --config experiments/e1.yaml`
- README: pitch, demo GIF/video, results table with CIs, how to run, design decisions, limitations
- Public Hugging Face dataset of traces with a dataset card
- Report in `docs/report/`: questions, method, results, failure analysis, limitations
- Tests and CI green; Docker image builds

## 18. Rules for the AI assistant

1. **Files are the memory.** At the start of every session and after any compaction,
   read `PROJECT.md`, `docs/PROGRESS.md`, the latest ADRs, and `git log --oneline -20`.
2. **End of every work block** (or when the owner says "wrap up"): run tests, commit,
   and update `docs/PROGRESS.md` (done, decisions, results with run ids, problems,
   next steps, budget).
3. **Never invent numbers.** Every number in README or report must point to a
   `run_id` in `results/`.
4. **Never show `true_state` to the agent.** Success is judged on `true_state` only.
5. **Ask the owner before:** adding heavy dependencies, changing the env API or trace
   schema, spending money (paid APIs or GPUs), deleting data.
6. **Small steps:** implement → test → commit. Keep tests passing. Use type hints.
7. Record significant decisions as ADRs: `docs/decisions/NNNN-title.md`
   (context, options, decision, consequences).
8. **Teach:** explain new concepts briefly.
9. Keep secrets out of git (`.env`, `.gitignore`). Never print API keys.
10. Prefer simple, readable code.
11. The owner is the only author: no co-author or other credit lines in commits and pull requests. Ask the
    owner before adding any other name to files, commits or settings.
