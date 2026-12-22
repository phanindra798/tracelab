"""The scripted policies prove that tasks are solvable. PLAN.md asks for 500 tasks per family."""

import pytest

from tracelab.envs.symbolic import SymbolicTabletop
from tracelab.faults.injector import FAULT_LEVELS, FaultyEnv
from tracelab.harness import agent
from tracelab.policies.careful import CarefulPolicy
from tracelab.policies.oracle import OraclePolicy
from tracelab.tasks.generator import FAMILIES, SPLITS, task_ids


@pytest.fixture(autouse=True)
def no_git(monkeypatch):
    monkeypatch.setattr(agent, "git_commit", lambda: "test")  # slow, and not needed here


def outcomes(policy_class, level, family, n, max_steps=None):
    env = FaultyEnv(SymbolicTabletop(), FAULT_LEVELS[level])
    ids = [t for s in SPLITS for t in task_ids(family, s, n)]
    policy = policy_class(env)
    return [agent.run_episode(env, policy, t, max_steps=max_steps).outcome for t in ids]


@pytest.mark.parametrize("level", ["none", "high"])
@pytest.mark.parametrize("family", FAMILIES)
def test_oracle_solves_500_tasks_per_family(family, level):
    assert all(o.success and o.claimed_success for o in outcomes(OraclePolicy, level, family, 125))


@pytest.mark.parametrize("family", FAMILIES)
def test_observations_are_enough_without_faults(family):
    assert all(o.success for o in outcomes(CarefulPolicy, "none", family, 60))


@pytest.mark.parametrize("family", FAMILIES)
def test_observations_are_enough_under_faults(family):
    results = outcomes(CarefulPolicy, "high", family, 60)
    assert not any(o.claimed_success and not o.success for o in results)
    assert sum(o.success for o in results) / len(results) >= 0.97  # within the step budget
    assert all(o.success for o in outcomes(CarefulPolicy, "high", family, 20, max_steps=400))
