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


def bad_request(message, failed_generation=""):
    import httpx2 as httpx
    import openai

    req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    body = {"error": {"message": message, "failed_generation": failed_generation}}
    return openai.BadRequestError(message, response=httpx.Response(400, request=req), body=body)


class RaisingClient(FakeClient):
    def _create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs["messages"])))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_provider_rejected_tool_call_is_a_model_failure_not_a_crash():
    client = RaisingClient(
        [
            bad_request(
                "tool call validation failed: attempted to call tool 'done<|channel|>x'",
                failed_generation="<|channel|>commentary to=done",
            ),
            response([tool_call("c1", "done", '{"summary": "x"}')]),
        ]
    )
    env = SymbolicTabletop()
    trace = run_episode(env, LLMPolicy(client, "m", "fake"), "pick_place/train/0")
    first = trace.steps[0]
    assert first.tool_call is None
    assert first.tool_result.error_code == "malformed_tool_call"
    assert "commentary" in first.model_output  # raw failed generation kept for analysis
    assert trace.outcome.termination == "done"  # the model got a second chance
    nudge = [m for m in client.requests[1] if m["role"] == "user"][-1]["content"]
    assert "could not be used" in nudge


def test_other_bad_requests_still_end_the_episode_as_errors():
    client = RaisingClient([bad_request("context length exceeded")])
    env = SymbolicTabletop()
    trace = run_episode(env, LLMPolicy(client, "m", "fake"), "pick_place/train/0")
    assert trace.outcome.termination == "error"
