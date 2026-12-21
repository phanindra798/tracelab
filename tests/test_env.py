from tracelab.envs.base import Observation
from tracelab.envs.symbolic import SymbolicTabletop
from tracelab.skills.schemas import ToolCall


def call(env, name, **args):
    return env.step(ToolCall(name=name, args=args))


def box_task_env():
    env = SymbolicTabletop()
    env.reset("container_lid/train/0", seed=0)
    return env


def test_observation_never_exposes_true_state_fields():
    env = box_task_env()
    dumped = env.observation().model_dump()
    assert set(dumped) == set(Observation.model_fields)
    for obj in dumped["objects"]:
        assert "support_kind" not in obj and "support_id" not in obj


def test_closed_box_hides_contents_and_objects_inside():
    env = box_task_env()
    goal = env.task.goal
    assert call(env, "open", container_id=goal.target).ok
    assert call(env, "pick", object_id=goal.object).ok
    assert call(env, "place", object_id=goal.object, target=goal.target).ok
    obs = env.observation()
    assert goal.object in next(c for c in obs.containers if c.id == goal.target).contents
    assert call(env, "close", container_id=goal.target).ok
    obs = env.observation()
    box = next(c for c in obs.containers if c.id == goal.target)
    assert box.contents is None
    assert goal.object not in [o.id for o in obs.objects]
    assert env.is_success()


def test_pick_and_place_errors():
    env = box_task_env()
    goal = env.task.goal
    other = next(o for o in env.observation().objects if o.id != goal.object).id
    assert call(env, "pick", object_id="nope").error_code == "unknown_object"
    assert call(env, "place", object_id=goal.object, target="left_pad").error_code == "not_holding"
    assert call(env, "pick", object_id=goal.object).ok
    assert call(env, "pick", object_id=other).error_code == "gripper_full"
    assert call(env, "open", container_id=goal.target).error_code == "gripper_full"
    assert call(env, "place", object_id=goal.object, target=goal.target).error_code == (
        "container_closed"
    )
    assert call(env, "place", object_id=goal.object, target="moon").error_code == "unknown_target"


def test_stacking_blocks_the_bottom_object():
    env = SymbolicTabletop()
    env.reset("pick_place/train/0", seed=0)
    a, b = [o.id for o in env.observation().objects][:2]
    assert call(env, "pick", object_id=a).ok
    assert call(env, "place", object_id=a, target=b).ok
    assert call(env, "pick", object_id=b).error_code == "object_blocked"
    assert call(env, "pick", object_id=a).ok
    assert call(env, "place", object_id=a, target=a).error_code == "invalid_args"


def test_lid_errors():
    env = box_task_env()
    box = env.task.goal.target
    assert call(env, "close", container_id=box).error_code == "already_closed"
    assert call(env, "open", container_id=box).ok
    assert call(env, "open", container_id=box).error_code == "already_open"
    assert call(env, "open", container_id="box_pink").error_code == "unknown_container"


def test_invalid_calls_never_crash():
    env = box_task_env()
    assert call(env, "fly").error_code == "unknown_tool"
    assert call(env, "pick").error_code == "invalid_args"
    assert call(env, "pick", object_id="x", extra="y").error_code == "invalid_args"
    assert call(env, "pick", object_id=3).error_code == "invalid_args"


def test_done_claim_does_not_change_success_and_ends_episode():
    env = box_task_env()
    assert call(env, "done", summary="all good").ok
    assert not env.is_success()
    assert call(env, "observe").error_code == "episode_over"


def test_observe_returns_observation_data():
    env = box_task_env()
    result = call(env, "observe")
    assert result.ok and Observation.model_validate(result.data)
