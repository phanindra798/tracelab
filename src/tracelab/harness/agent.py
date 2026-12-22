"""The harness: runs one episode of a policy in an environment and records a full trace."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
import uuid
from datetime import UTC, datetime

from tracelab.envs.base import RobotEnv
from tracelab.harness.variants import CHECK_REQUESTED, Harness
from tracelab.policies.base import Policy, PolicyOutput
from tracelab.skills.schemas import ENV_API_VERSION, ToolCall, ToolResult
from tracelab.traces.schema import AgentInfo, EnvInfo, Faults, Outcome, Step, TaskInfo, Trace


def run_episode(
    env: RobotEnv,
    policy: Policy,
    task_id: str,
    episode_seed: int = 0,
    max_steps: int | None = None,
    run_id: str = "adhoc",
    harness: str = "baseline",
) -> Trace:
    """`max_steps=None` uses the task's own budget, which depends on how long the task is."""
    env.reset(task_id, episode_seed)
    task = env.task
    max_steps = max_steps or task.step_budget
    policy.reset(task.instruction)
    variant = Harness(harness)

    steps: list[Step] = []
    last_results: list[ToolResult] = []
    termination, error = "max_steps", None
    claimed = False
    turn = -1
    t0 = time.perf_counter()

    while len(steps) < max_steps:
        try:
            out: PolicyOutput = policy.act(last_results)
        except Exception as e:  # API failure, timeout, ...: end the episode, keep the trace
            termination, error = "error", redact(f"{type(e).__name__}: {e}")[:1000]
            break
        turn += 1

        if not out.tool_calls:
            result = ToolResult(
                ok=False,
                message=out.error_message or "No tool call.",
                error_code=out.error_code or "no_tool_call",
            )
            steps.append(_step(env, len(steps), turn, out, None, result, first=True))
            last_results = [result]
            continue

        last_results = []
        for i, call in enumerate(out.tool_calls):
            held = variant.before(call, steps_left_after=max_steps - len(steps) - 1)
            result = held or variant.after(env.step(call))
            steps.append(_step(env, len(steps), turn, out, call, result, first=(i == 0)))
            last_results.append(result)
            if held:
                break  # the agent must react to this first
            if call.name in ("done", "give_up") and result.ok:
                claimed, termination = call.name == "done", call.name
                break
            if len(steps) >= max_steps:
                break
        if termination in ("done", "give_up"):
            break

    total_tokens = sum(s.input_tokens + s.output_tokens for s in steps)
    return Trace(
        episode_id=str(uuid.uuid4()),
        run_id=run_id,
        git_commit=git_commit(),
        created_at=datetime.now(UTC).isoformat(),
        task=TaskInfo(
            task_id=task.task_id,
            family=task.family,
            split=task.split,  # type: ignore[arg-type]
            seed=task.seed,
            instruction=task.instruction,
        ),
        env=EnvInfo(
            level=env.level,
            env_api_version=ENV_API_VERSION,
            episode_seed=episode_seed,
            faults=getattr(env, "faults", Faults()),
        ),
        agent=AgentInfo(
            policy=policy.name,
            model=policy.model,
            provider=policy.provider,
            temperature=policy.temperature,
            harness=harness,
            max_steps=max_steps,
            prompt_version=policy.prompt_version,
        ),
        steps=steps,
        outcome=Outcome(
            success=env.is_success(),  # judged on the TRUE state only
            claimed_success=claimed,
            n_steps=len(steps),
            total_tokens=total_tokens,
            wall_time_s=round(time.perf_counter() - t0, 3),
            termination=termination,  # type: ignore[arg-type]
            error=error,
        ),
    )


def _step(
    env: RobotEnv,
    t: int,
    turn: int,
    out: PolicyOutput,
    call: ToolCall | None,
    result: ToolResult,
    first: bool,
) -> Step:
    reached_env = call is not None and result.error_code != CHECK_REQUESTED
    fault = getattr(env, "last_fault", None) if reached_env else None
    return Step(
        t=t,
        turn=turn,
        observation=env.observation().model_dump(),
        model_output=out.model_output if first else "",
        reasoning=out.reasoning if first else None,
        tool_call=call,
        tool_result=result,
        true_state_hash=state_hash(env),
        fault_injected=fault,
        latency_ms=round(out.latency_ms, 1) if first else 0.0,
        input_tokens=out.input_tokens if first else 0,
        output_tokens=out.output_tokens if first else 0,
    )


_REDACTIONS = [
    (re.compile(r"org_[A-Za-z0-9]+"), "org_<redacted>"),  # provider account ids
    (re.compile(r"(sk|gsk|hf)_[A-Za-z0-9]{8,}"), r"\1_<redacted>"),  # API keys, just in case
]


def redact(text: str) -> str:
    """Traces get published, so strip account ids and anything key-like from error text."""
    for pattern, repl in _REDACTIONS:
        text = pattern.sub(repl, text)
    return text


def state_hash(env: RobotEnv) -> str:
    data = json.dumps(env.true_state().model_dump(), sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()[:16]


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        )
        sha = out.stdout.strip()
        if not sha:
            return "unknown"
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"
