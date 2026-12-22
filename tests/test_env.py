"""World rules and what the agent may see."""

import pytest

from tracelab.envs.base import ContainerState, ObjectState, Observation, State
from tracelab.envs.symbolic import SymbolicTabletop
from tracelab.skills.schemas import ERROR_CODES, ToolCall


def call(env, name, **args):
    result = env.step(ToolCall(name=name, args=args))
    assert result.error_code is None or result.error_code in ERROR_CODES
    return result


def cube(oid, color, kind, support):
    return ObjectState(id=oid, type="cube", color=color, support_kind=kind, support_id=support)


@pytest.fixture
def env():
    """a, b on pads; c stacked on b; d hidden in the closed box_1; box_2 is open and empty."""
    env = SymbolicTabletop()
    env.reset("pick_place/train/0", seed=0)
    boxes = [("box_1", "gray", "left_pad", False), ("box_2", "white", "back_pad", True)]
    env.set_true_state(
        State(
            locations=["left_pad", "center_pad", "right_pad", "back_pad"],
            objects={
                "a": cube("a", "red", "location", "left_pad"),
                "b": cube("b", "blue", "location", "right_pad"),
                "c": cube("c", "green", "object", "b"),
                "d": cube("d", "purple", "container", "box_1"),
            },
            containers={
                i: ContainerState(id=i, type="box", color=c, location=loc, is_open=o)
                for i, c, loc, o in boxes
            },
        )
    )
    return env


def test_observation_never_exposes_true_state_fields(env):
    dumped = env.observation().model_dump()
    assert set(dumped) == set(Observation.model_fields)
    for obj in dumped["objects"]:
        assert "support_kind" not in obj and "support_id" not in obj


def test_closed_box_hides_everything_inside_even_stacked(env):
    assert "d" not in [o.id for o in env.observation().objects]
    assert call(env, "open", container_id="box_1").ok
    assert call(env, "pick", object_id="a").ok
    assert call(env, "place", object_id="a", target="d").ok
    box = env.observation().containers[0]
    assert box.contents == ["a", "d"]
    assert call(env, "close", container_id="box_1").ok
    assert {o.id for o in env.observation().objects} == {"b", "c"}
    assert env.observation().containers[0].contents is None


def test_errors_do_not_reveal_hidden_objects(env):
    hidden = call(env, "pick", object_id="d")
    missing = call(env, "pick", object_id="zzz")
    assert hidden.error_code == missing.error_code == "unknown_object"
    assert hidden.message.replace("'d'", "") == missing.message.replace("'zzz'", "")
    assert call(env, "pick", object_id="a").ok
    hidden = call(env, "place", object_id="a", target="d")
    missing = call(env, "place", object_id="a", target="zzz")
    assert hidden.error_code == missing.error_code == "unknown_target"
    assert hidden.message.replace("'d'", "") == missing.message.replace("'zzz'", "")


def test_pick_and_place_errors(env):
    assert call(env, "place", object_id="a", target="left_pad").error_code == "not_holding"
    assert call(env, "pick", object_id="b").error_code == "object_blocked"
    assert call(env, "pick", object_id="a").ok
    assert call(env, "pick", object_id="c").error_code == "gripper_full"
    assert call(env, "open", container_id="box_1").error_code == "gripper_full"
    assert call(env, "place", object_id="a", target="box_1").error_code == "container_closed"
    assert call(env, "place", object_id="a", target="b").error_code == "target_occupied"
    assert call(env, "place", object_id="a", target="a").error_code == "invalid_args"
    assert call(env, "place", object_id="a", target="c").ok


def test_lid_errors(env):
    assert call(env, "close", container_id="box_1").error_code == "already_closed"
    assert call(env, "open", container_id="box_1").ok
    assert call(env, "open", container_id="box_1").error_code == "already_open"
    assert call(env, "open", container_id="box_9").error_code == "unknown_container"


def test_invalid_calls_never_crash(env):
    assert call(env, "fly").error_code == "unknown_tool"
    assert call(env, "pick").error_code == "invalid_args"
    assert call(env, "pick", object_id="a", extra="y").error_code == "invalid_args"
    assert call(env, "pick", object_id=3).error_code == "invalid_args"


@pytest.mark.parametrize("name, arg", [("done", "summary"), ("give_up", "reason")])
def test_done_and_give_up_end_the_episode_and_change_nothing(env, name, arg):
    before = env.true_state()
    assert call(env, name, **{arg: "text"}).ok
    assert env.true_state() == before and not env.is_success()
    assert call(env, "observe").error_code == "episode_over"


def test_observe_returns_observation_data(env):
    result = call(env, "observe")
    assert result.ok and Observation.model_validate(result.data) == env.observation()
