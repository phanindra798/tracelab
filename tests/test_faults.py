import pytest

from tracelab.envs.symbolic import SymbolicTabletop
from tracelab.faults.injector import FAULT_LEVELS, FaultyEnv
from tracelab.harness.agent import run_episode
from tracelab.policies.careful import CarefulPolicy
from tracelab.skills.schemas import ToolCall
from tracelab.tasks.generator import FAMILIES, task_ids
from tracelab.tasks.planner import next_action
from tracelab.traces.schema import Faults

OBSERVE = ToolCall(name="observe")


def faulty(task_id="container_lid/train/0", seed=0, **faults):
    env = FaultyEnv(SymbolicTabletop(), Faults(**faults))
    env.reset(task_id, seed)
    return env


def advance_to(env, name):
    """Follow the plan until the next action has this name; return that action."""
    while (action := next_action(env.true_state(), env.task.goals)).name != name:
        env.env.step(action)  # the inner env: no faults on the way
    return action


@pytest.mark.parametrize("name", ["pick", "place", "open", "close"])
def test_silent_failure_says_ok_but_does_not_work(name):
    env = faulty(silent_fail_p=1.0)
    action = advance_to(env, name)
    before = env.true_state()
    clean = SymbolicTabletop()
    clean.reset(env.task.task_id, 0)
    clean.set_true_state(before)
    expected = clean.step(action)
    result = env.step(action)
    assert result == expected  # the agent can't tell from the answer
    assert env.last_fault == f"silent_failure:{name}"
    assert env.true_state() != clean.true_state()
    if name == "place":
        assert env.true_state().holding is None  # it did leave the gripper
    else:
        assert env.true_state() == before


def test_lost_confirmation_works_but_reports_timeout():
    env = faulty(lost_confirm_p=1.0)
    action = advance_to(env, "pick")
    result = env.step(action)
    assert not result.ok and result.error_code == "timeout"
    assert env.true_state().holding == action.args["object_id"]


def test_stale_observation_returns_the_previous_picture():
    env = faulty(stale_obs_p=1.0)
    first = env.step(OBSERVE)
    assert env.last_fault is None  # nothing older to show
    env.env.step(advance_to(env, "pick"))
    second = env.step(OBSERVE)
    assert second.data == first.data and env.last_fault == "stale_obs"
    assert second.data != env.observation().model_dump()


def test_occlusion_hides_one_object_everywhere_in_the_picture():
    env = faulty(occlusion_p=1.0)
    data = env.step(OBSERVE).data
    gone = env.last_fault.split(":")[1]
    assert len(data["objects"]) == len(env.observation().objects) - 1
    # Cubes resting on it still name it, as a camera would show that something is below them.
    assert gone not in [o["id"] for o in data["objects"]]
    assert all(gone not in (c["contents"] or []) for c in data["containers"])


def test_never_more_than_two_faults_in_a_row():
    env = faulty(silent_fail_p=1.0)
    action = advance_to(env, "pick")
    faults = []
    for _ in range(3):
        env.step(action)
        faults.append(env.last_fault)
    assert faults[:2] == ["silent_failure:pick"] * 2 and faults[2] is None
    assert env.true_state().holding


def test_no_faults_means_no_difference():
    env, plain = faulty(), SymbolicTabletop()
    plain.reset("container_lid/train/0", 0)
    while action := next_action(plain.true_state(), plain.task.goals):
        assert env.step(action) == plain.step(action)
        assert env.last_fault is None


def test_errors_and_ending_are_never_faulted():
    env = faulty(silent_fail_p=1.0, lost_confirm_p=1.0, stale_obs_p=1.0, occlusion_p=1.0)
    assert env.step(ToolCall(name="pick", args={"object_id": "zzz"})).error_code == "unknown_object"
    assert env.last_fault is None
    assert env.step(ToolCall(name="done", args={"summary": "x"})).ok and env.last_fault is None
    assert env.step(OBSERVE).error_code == "episode_over" and env.last_fault is None


def test_same_seed_same_faults_and_different_seeds_differ():
    def faults_of(seed):
        env = FaultyEnv(SymbolicTabletop(), FAULT_LEVELS["high"])
        trace = run_episode(env, CarefulPolicy(env), "multi_step/val/1", episode_seed=seed)
        return [s.fault_injected for s in trace.steps]

    assert faults_of(3) == faults_of(3)
    assert len({tuple(faults_of(s)) for s in range(5)}) > 1


def test_training_faults_leave_out_the_held_out_kinds():
    seen = set()
    for family in FAMILIES:
        for tid in task_ids(family, "train", 20):
            env = FaultyEnv(SymbolicTabletop(), FAULT_LEVELS["train_high"])
            trace = run_episode(env, CarefulPolicy(env), tid)
            seen |= {s.fault_injected for s in trace.steps if s.fault_injected}
    assert {"silent_failure:pick", "silent_failure:place", "stale_obs"} <= seen
    assert not any(f.startswith("occlusion") for f in seen)
    assert not {"silent_failure:open", "silent_failure:close"} & seen
