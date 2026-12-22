import pytest
from test_harness import ScriptedPolicy, out

from tracelab.analysis.classify import label, silent_failure_outcomes
from tracelab.analysis.replay import ReplayError, replay
from tracelab.envs.symbolic import SymbolicTabletop
from tracelab.faults.injector import FAULT_LEVELS, FaultyEnv
from tracelab.harness.agent import run_episode
from tracelab.policies.careful import CarefulPolicy
from tracelab.policies.random_policy import RandomPolicy
from tracelab.skills.schemas import ToolCall
from tracelab.tasks.generator import FAMILIES, task_ids
from tracelab.tasks.planner import next_action
from tracelab.traces.schema import Faults

TASK = "pick_place/train/0"
LOOK = ToolCall(name="observe")
DONE = ToolCall(name="done", args={"summary": "x"})


def run(calls, faults=None, task=TASK, **kw):
    env = FaultyEnv(SymbolicTabletop(), faults or Faults())
    return run_episode(env, ScriptedPolicy([out(c) for c in calls]), task, **kw)


def solution(task=TASK):
    env = SymbolicTabletop()
    env.reset(task, 0)
    actions = []
    while action := next_action(env.true_state(), env.task.goals):
        env.step(action)
        actions.append(action)
    return actions


def test_success_gets_no_label():
    trace = run([*solution(), DONE])
    assert trace.outcome.success and label(trace).ending is None


def test_claim_without_a_final_look():
    labels = label(run([LOOK, *solution()[:-1], DONE]))
    assert labels.ending == "false_claim" and "no_final_check" in labels.causes
    assert "ignored_evidence" not in labels.causes


def test_claim_against_the_picture():
    labels = label(run([LOOK, DONE]))
    assert labels.causes == ["ignored_evidence"]


def test_silent_failures_that_are_never_repaired():
    always = Faults(silent_fail_p=1.0)
    trace = run([*solution(), DONE], faults=always)
    assert not trace.outcome.success and trace.outcome.claimed_success
    assert "unrecovered_fault" in label(trace).causes
    first = silent_failure_outcomes(trace)[0]
    assert first.fault.startswith("silent_failure") and not first.recovered


def test_a_repeated_action_repairs_a_silent_failure():
    pick = next(a for a in solution() if a.name == "pick")
    before = solution()[: solution().index(pick)]
    # The same action is never hit more than twice in a row, so the 3rd try works.
    trace = run(
        [*before, pick, pick, pick, DONE], Faults(silent_fail_p=1.0, silent_fail_tools=["pick"])
    )
    outcomes = silent_failure_outcomes(trace)
    assert len(outcomes) == 2 and all(f.recovered for f in outcomes)
    assert "unrecovered_fault" not in label(trace).causes


def test_loop_unknown_id_and_out_of_steps():
    bad = ToolCall(name="pick", args={"object_id": "obj_99"})
    labels = label(run([bad] * 3, max_steps=3))
    assert labels.ending == "out_of_steps"
    assert {"loop", "hallucinated_object"} <= set(labels.causes)


def test_wrong_arguments():
    labels = label(run([ToolCall(name="pick", args={"thing": str(i)}) for i in range(3)] + [DONE]))
    assert "invalid_args" in labels.causes and "loop" not in labels.causes


@pytest.mark.parametrize("harness", ["baseline", "verify", "reflect"])
def test_replay_matches_every_trace(harness):
    for family in FAMILIES:
        for tid in task_ids(family, "val", 4):
            for make in (CarefulPolicy, lambda e: RandomPolicy(e, seed=1)):
                env = FaultyEnv(SymbolicTabletop(), FAULT_LEVELS["high"])
                trace = run_episode(env, make(env), tid, episode_seed=1, harness=harness)
                task, states = replay(trace)  # raises if any state differs
                assert len(states) == len(trace.steps) + 1
                labels = label(trace)
                assert (labels.ending is None) == trace.outcome.success


def test_replay_notices_a_changed_environment():
    trace = run([*solution(), DONE])
    trace.steps[-2].true_state_hash = "0" * 16
    with pytest.raises(ReplayError):
        replay(trace)
