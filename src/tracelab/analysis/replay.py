"""Replay a trace to get back the true states it went through.

Traces store only a hash of the true state. The environment and its faults are deterministic, so
running the same calls again gives the same states, and the hash proves it.
"""

from __future__ import annotations

from tracelab.envs.base import State
from tracelab.envs.symbolic import SymbolicTabletop
from tracelab.faults.injector import FaultyEnv
from tracelab.harness.agent import state_hash
from tracelab.harness.variants import CHECK_REQUESTED
from tracelab.tasks.generator import TaskSpec
from tracelab.traces.schema import Trace


class ReplayError(Exception):
    """The trace was made by a different version of the environment."""


def replay(trace: Trace) -> tuple[TaskSpec, list[State]]:
    """The task, and the true state before the first step and after every step."""
    env = FaultyEnv(SymbolicTabletop(), trace.env.faults)
    env.reset(trace.task.task_id, trace.env.episode_seed)
    states = [env.true_state()]
    for step in trace.steps:
        if step.tool_call and step.tool_result.error_code != CHECK_REQUESTED:
            env.step(step.tool_call)
        if state_hash(env) != step.true_state_hash:
            raise ReplayError(f"{trace.task.task_id}: step {step.t} does not match the trace")
        states.append(env.true_state())
    return env.task, states
