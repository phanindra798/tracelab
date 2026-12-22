from tracelab.envs.base import Observation
from tracelab.envs.symbolic import SymbolicTabletop
from tracelab.harness.agent import run_episode
from tracelab.policies.base import PolicyOutput
from tracelab.policies.oracle import OraclePolicy
from tracelab.skills.schemas import ToolCall
from tracelab.tasks.generator import task_ids
from tracelab.traces.schema import Trace
from tracelab.traces.writer import TraceWriter, read_traces


class ScriptedPolicy:
    """Plays back a fixed list of outputs; then keeps observing."""

    name, provider, model, temperature, prompt_version = "scripted", "scripted", "s", 0.0, "-"

    def __init__(self, outputs):
        self.outputs = list(outputs)

    def reset(self, instruction):
        pass

    def act(self, last_results):
        if self.outputs:
            out = self.outputs.pop(0)
            if isinstance(out, Exception):
                raise out
            return out
        return PolicyOutput(tool_calls=[ToolCall(name="observe")])


def out(*calls, text=""):
    return PolicyOutput(model_output=text, tool_calls=list(calls))


def test_premature_done_is_a_false_success_claim():
    env = SymbolicTabletop()
    policy = ScriptedPolicy([out(ToolCall(name="done", args={"summary": "done!"}))])
    trace = run_episode(env, policy, "pick_place/train/0")
    assert trace.outcome.claimed_success and not trace.outcome.success
    assert trace.outcome.termination == "done"


def test_no_tool_call_is_recorded_not_crashed():
    env = SymbolicTabletop()
    policy = ScriptedPolicy([out(text="I think I should look first.")])
    trace = run_episode(env, policy, "pick_place/train/0", max_steps=3)
    assert trace.steps[0].tool_call is None
    assert trace.steps[0].tool_result.error_code == "no_tool_call"
    assert trace.steps[0].model_output == "I think I should look first."
    assert trace.outcome.termination == "max_steps" and trace.outcome.n_steps == 3


def test_policy_exception_ends_episode_with_error():
    env = SymbolicTabletop()
    policy = ScriptedPolicy([out(ToolCall(name="observe")), TimeoutError("api timeout")])
    trace = run_episode(env, policy, "pick_place/train/0")
    assert trace.outcome.termination == "error"
    assert "api timeout" in trace.outcome.error
    assert trace.outcome.n_steps == 1


def test_multiple_tool_calls_in_one_turn_become_separate_steps():
    env = SymbolicTabletop()
    calls = [ToolCall(name="observe"), ToolCall(name="observe")]
    policy = ScriptedPolicy([PolicyOutput(tool_calls=calls, input_tokens=10, output_tokens=5)])
    trace = run_episode(env, policy, "pick_place/train/0", max_steps=2)
    assert [s.t for s in trace.steps] == [0, 1]
    assert trace.steps[0].input_tokens == 10 and trace.steps[1].input_tokens == 0
    assert trace.outcome.total_tokens == 15


def test_trace_steps_show_only_agent_visible_observations():
    env = SymbolicTabletop()
    trace = run_episode(env, OraclePolicy(env), "container_lid/train/0")
    for step in trace.steps:
        assert set(step.observation) == set(Observation.model_fields)


def test_traces_round_trip_through_jsonl(tmp_path):
    env = SymbolicTabletop()
    path = tmp_path / "traces.jsonl"
    writer = TraceWriter(path)
    originals = [run_episode(env, OraclePolicy(env), t) for t in task_ids("pick_place", "val", 3)]
    for t in originals:
        writer.write(t)
    loaded = list(read_traces(path))
    assert [t.model_dump() for t in loaded] == [t.model_dump() for t in originals]
    assert all(isinstance(t, Trace) and t.schema_version == "1.1" for t in loaded)


def test_give_up_is_not_a_success_claim():
    env = SymbolicTabletop()
    policy = ScriptedPolicy([out(ToolCall(name="give_up", args={"reason": "stuck"}))])
    trace = run_episode(env, policy, "pick_place/train/0")
    assert trace.outcome.termination == "give_up"
    assert not trace.outcome.claimed_success and not trace.outcome.success


def test_turn_groups_steps_of_one_model_call():
    env = SymbolicTabletop()
    look = ToolCall(name="observe")
    trace = run_episode(
        env, ScriptedPolicy([out(look, look), out(look)]), "pick_place/train/0", max_steps=3
    )
    assert [s.turn for s in trace.steps] == [0, 0, 1]


def test_step_budget_follows_the_task():
    env = SymbolicTabletop()
    trace = run_episode(env, ScriptedPolicy([]), "stack/train/0")
    assert trace.outcome.n_steps == trace.agent.max_steps == env.task.step_budget


def test_schema_1_0_traces_can_still_be_read():
    env = SymbolicTabletop()
    old = run_episode(env, OraclePolicy(env), "pick_place/train/0").model_dump()
    old["schema_version"], old["task"]["split"] = "1.0", "test"
    old["env"]["faults"] = {"grasp_slip_p": 0.0, "stale_obs_p": 0.0}
    old["labels"] = {"failure_types": [], "labeler": "none", "notes": ""}
    for s in old["steps"]:
        del s["turn"], s["reasoning"]
    trace = Trace.model_validate(old)
    assert trace.schema_version == "1.0" and trace.steps[0].turn is None
