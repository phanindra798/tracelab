import pytest
from test_harness import ScriptedPolicy, out

from tracelab.envs.symbolic import SymbolicTabletop
from tracelab.harness.agent import run_episode
from tracelab.harness.variants import Harness
from tracelab.skills.schemas import ToolCall

TASK = "pick_place/train/0"
DONE = ToolCall(name="done", args={"summary": "x"})
BAD_PICK = ToolCall(name="pick", args={"object_id": "obj_99"})


def run(harness, outputs, **kw):
    return run_episode(SymbolicTabletop(), ScriptedPolicy(outputs), TASK, harness=harness, **kw)


@pytest.mark.parametrize("harness", ["verify", "nudge"])
def test_first_done_is_held_once_and_the_second_counts(harness):
    trace = run(harness, [out(DONE), out(DONE)])
    assert [s.tool_result.error_code for s in trace.steps] == ["check_requested", None]
    assert trace.outcome.termination == "done" and trace.outcome.claimed_success
    assert ("observe" in trace.steps[0].tool_result.message) == (harness == "verify")


@pytest.mark.parametrize("harness", ["baseline", "reflect"])
def test_other_harnesses_do_not_hold_done(harness):
    assert run(harness, [out(DONE)]).outcome.n_steps == 1


def test_give_up_is_never_held():
    trace = run("verify", [out(ToolCall(name="give_up", args={"reason": "r"}))])
    assert trace.outcome.termination == "give_up" and trace.outcome.n_steps == 1


def test_done_is_not_held_when_no_steps_are_left_to_check():
    # Otherwise a false claim would turn into "out of steps" and verify would look too good.
    look = out(ToolCall(name="observe"))
    trace = run("verify", [look, look, out(DONE)], max_steps=4)
    assert trace.outcome.termination == "done" and trace.outcome.n_steps == 3


def test_calls_after_a_held_done_are_not_run():
    trace = run("verify", [out(DONE, ToolCall(name="observe")), out(DONE)])
    assert [s.tool_call.name for s in trace.steps] == ["done", "done"]


def test_reflect_asks_at_most_three_times_and_only_after_failures():
    trace = run("reflect", [out(ToolCall(name="observe"))] + [out(BAD_PICK)] * 5 + [out(DONE)])
    asked = ["say in one sentence" in s.tool_result.message for s in trace.steps]
    assert asked == [False, True, True, True, False, False, False]


def test_unknown_harness_is_rejected():
    with pytest.raises(ValueError):
        Harness("verfy")
