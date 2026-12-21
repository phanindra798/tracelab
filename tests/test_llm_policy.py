import json
from types import SimpleNamespace as NS

from tracelab.envs.symbolic import SymbolicTabletop
from tracelab.harness.agent import run_episode
from tracelab.policies.llm import LLMPolicy

PLACE_ARGS = '{"object_id": "cube_green", "target": "back_pad"}'


def tool_call(call_id, name, arguments):
    return NS(id=call_id, function=NS(name=name, arguments=arguments))


def response(tool_calls=None, content=""):
    msg = NS(content=content, tool_calls=tool_calls)
    return NS(choices=[NS(message=msg)], usage=NS(prompt_tokens=100, completion_tokens=20))


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs["messages"])))
        return self.responses.pop(0)


def test_llm_policy_runs_an_episode_and_feeds_back_tool_results():
    client = FakeClient(
        [
            response([tool_call("c1", "observe", "{}")], content="Let me look."),
            response([tool_call("c2", "pick", '{"object_id": "cube_green"}')]),
            response([tool_call("c3", "place", PLACE_ARGS)]),
            response([tool_call("c4", "done", '{"summary": "Moved it."}')]),
        ]
    )
    env = SymbolicTabletop()
    policy = LLMPolicy(client, model="fake-model", provider="fake")
    trace = run_episode(env, policy, "pick_place/train/0")  # "Put the green cube on the back pad."
    assert trace.outcome.success and trace.outcome.claimed_success
    assert trace.steps[0].model_output == "Let me look."
    assert trace.outcome.total_tokens == 4 * 120
    # The 2nd request must contain the answer to tool call c1.
    tool_msgs = [m for m in client.requests[1] if m["role"] == "tool"]
    assert tool_msgs[0]["tool_call_id"] == "c1" and '"ok":true' in tool_msgs[0]["content"]


def test_unparseable_arguments_become_invalid_args():
    client = FakeClient(
        [
            response([tool_call("c1", "pick", "{not json")]),
            response([tool_call("c2", "done", '{"summary": "x"}')]),
        ]
    )
    env = SymbolicTabletop()
    trace = run_episode(env, LLMPolicy(client, "m", "fake"), "pick_place/train/0")
    assert trace.steps[0].tool_result.error_code == "invalid_args"


def test_answer_without_tool_call_gets_a_nudge():
    client = FakeClient(
        [
            response(None, content="I will pick the cube."),
            response([tool_call("c1", "done", '{"summary": "x"}')]),
        ]
    )
    env = SymbolicTabletop()
    run_episode(env, LLMPolicy(client, "m", "fake"), "pick_place/train/0")
    last_user = [m for m in client.requests[1] if m["role"] == "user"][-1]
    assert "must respond by calling" in last_user["content"]
