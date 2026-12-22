"""Rule-based labels for failed episodes: how did it end, and why did it fail?

Rules only label what they can prove from the trace. An episode without any cause is left for the
LLM judge or a human (docs/PLAN.md §6).

| Cause                 | Rule                                                                   |
| --------------------- | ---------------------------------------------------------------------- |
| `no_final_check`      | claimed success without one `observe` after its last physical action   |
| `ignored_evidence`    | claimed success although its latest picture showed a goal was not met  |
| `unrecovered_fault`   | a silent failure was never repaired                                    |
| `wrong_object`        | an object that no goal mentions was put where a goal object belongs    |
| `hallucinated_object` | used an id that does not exist                                         |
| `loop`                | the same failing call 3 or more times in a row                         |
| `invalid_args`        | 3 or more calls with a wrong tool name or wrong arguments              |
| `malformed_tool_call` | 3 or more outputs that were not a usable tool call                     |
"""

from __future__ import annotations

from dataclasses import dataclass

from tracelab.analysis.predicates import Goal, goal_satisfied
from tracelab.analysis.replay import replay
from tracelab.envs.base import Observation, State
from tracelab.envs.dynamics import PHYSICAL_ACTIONS, enclosing_container
from tracelab.policies.careful import update_belief
from tracelab.skills.schemas import ToolCall
from tracelab.traces.schema import Labels, Trace

RECOVERY_WINDOW = 5  # steps
_ENDINGS = {"done": "false_claim", "give_up": "gave_up", "max_steps": "out_of_steps"}


@dataclass
class FaultOutcome:
    step: int
    fault: str
    recovered: bool  # the intended effect was really achieved within RECOVERY_WINDOW steps
    ever_recovered: bool


def label(trace: Trace) -> Labels:
    if trace.outcome.success or trace.outcome.termination == "error":
        return Labels()
    task, states = replay(trace)
    causes = []
    if trace.outcome.claimed_success:
        if not _looked_after_last_action(trace):
            causes.append("no_final_check")
        elif _picture_shows_unmet_goal(trace, task.goals):
            causes.append("ignored_evidence")
    if any(not f.ever_recovered for f in _silent_failures(trace, states)):
        causes.append("unrecovered_fault")
    if _wrong_object(states[0], states[-1], task.goals):
        causes.append("wrong_object")
    if _uses_unknown_id(trace, states[0]):
        causes.append("hallucinated_object")
    if _loops(trace):
        causes.append("loop")
    codes = [s.tool_result.error_code for s in trace.steps]
    if sum(c in ("invalid_args", "unknown_tool") for c in codes) >= 3:
        causes.append("invalid_args")
    if sum(c in ("malformed_tool_call", "no_tool_call") for c in codes) >= 3:
        causes.append("malformed_tool_call")
    return Labels(ending=_ENDINGS[trace.outcome.termination], causes=causes, labeler="rules")


def silent_failure_outcomes(trace: Trace) -> list[FaultOutcome]:
    """Every silent failure in the episode and whether the agent repaired it."""
    return _silent_failures(trace, replay(trace)[1])


def _silent_failures(trace: Trace, states: list[State]) -> list[FaultOutcome]:
    found = []
    for step in trace.steps:
        if (step.fault_injected or "").startswith("silent_failure"):
            # states[t + 1] is the state after step t
            later = [_effect_holds(s, step.tool_call) for s in states[step.t + 2 :]]
            found.append(
                FaultOutcome(
                    step=step.t,
                    fault=step.fault_injected,  # type: ignore[arg-type]
                    recovered=any(later[:RECOVERY_WINDOW]),
                    ever_recovered=any(later),
                )
            )
    return found


def _effect_holds(s: State, call: ToolCall | None) -> bool:
    args = call.args  # type: ignore[union-attr]
    if call.name == "pick":  # type: ignore[union-attr]
        return s.holding == args["object_id"]
    if call.name == "place":  # type: ignore[union-attr]
        return s.objects[args["object_id"]].support_id == args["target"]
    return s.containers[args["container_id"]].is_open == (call.name == "open")  # type: ignore[union-attr]


def _looked_after_last_action(trace: Trace) -> bool:
    for step in reversed(trace.steps):
        name = step.tool_call.name if step.tool_call else None
        if name == "observe":
            return True
        # An action that failed with an honest error changed nothing. A timeout may have.
        if name in PHYSICAL_ACTIONS and step.tool_result.error_code in (None, "timeout"):
            return False
    return False  # never looked at all


def _picture_shows_unmet_goal(trace: Trace, goals: list[Goal]) -> bool:
    data = next(
        s.tool_result.data
        for s in reversed(trace.steps)
        if s.tool_call and s.tool_call.name == "observe"
    )
    seen = update_belief(None, Observation.model_validate(data))
    # Only objects that are in the picture count as evidence; a hidden one proves nothing.
    return any(g.object in seen.objects and not goal_satisfied(seen, g) for g in goals)


def _wrong_object(first: State, last: State, goals: list[Goal]) -> bool:
    wanted = {g.object for g in goals}

    def at_target(s: State, object_id: str, goal: Goal) -> bool:
        if goal.type in ("in_container", "in_closed_container"):
            return enclosing_container(s, object_id) == goal.target
        return s.objects[object_id].support_id == goal.target

    return any(
        at_target(last, o, g) and not at_target(first, o, g)
        for g in goals
        if not goal_satisfied(last, g)
        for o in last.objects
        if o not in wanted
    )


def _uses_unknown_id(trace: Trace, state: State) -> bool:
    known = {*state.locations, *state.objects, *state.containers}
    keys = ("object_id", "target", "container_id")
    return any(
        isinstance(s.tool_call.args.get(k), str) and s.tool_call.args[k] not in known
        for s in trace.steps
        if s.tool_call
        for k in keys
        if k in s.tool_call.args
    )


def _loops(trace: Trace) -> bool:
    last, count = None, 0
    for s in trace.steps:
        if s.tool_call is None or s.tool_result.ok:
            last, count = None, 0
            continue
        key = s.tool_call.model_dump_json()
        last, count = key, count + 1 if key == last else 1
        if count >= 3:
            return True
    return False
