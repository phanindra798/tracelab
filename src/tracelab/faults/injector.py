"""Fault injection: wraps an environment and makes things go wrong in controlled ways.

| Fault            | What really happens                              | What the agent is told |
|------------------|--------------------------------------------------|------------------------|
| silent_failure   | the action does not work, or a placed cube lands | "ok"                   |
|                  | somewhere else                                   |                        |
| lost_confirm     | the action works                                 | error "timeout"        |
| stale_obs        | the world has changed since the last look        | the previous picture   |
| occlusion        | one object is there                              | a picture without it   |

Randomness depends only on (task, episode seed, step number), so runs are repeatable and two
models get the same dice at the same step. Only actions that would have worked can be hit by a
fault, and the same action is never hit more than twice in a row, so tasks stay solvable.
"""

from __future__ import annotations

import random

from tracelab.envs.base import Observation, State
from tracelab.envs.dynamics import PHYSICAL_ACTIONS, apply_action, base_location, err
from tracelab.envs.symbolic import SymbolicTabletop, check_call
from tracelab.skills.schemas import ToolCall, ToolResult
from tracelab.tasks.generator import TaskSpec
from tracelab.traces.schema import Faults

MAX_IN_A_ROW = 2

FAULT_LEVELS: dict[str, Faults] = {
    "none": Faults(),
    # Starting guess; tuned once on `val` in the pilot, then frozen.
    "high": Faults(silent_fail_p=0.15, lost_confirm_p=0.15, stale_obs_p=0.15, occlusion_p=0.15),
    # Candidate for the pilot. Still fair: the careful policy finishes 97-99% in time.
    "very_high": Faults(
        silent_fail_p=0.25, lost_confirm_p=0.25, stale_obs_p=0.25, occlusion_p=0.25
    ),
    # For DistillLab training data: leaves out occlusion and silent lid failures (H4).
    "train_high": Faults(
        silent_fail_p=0.15,
        lost_confirm_p=0.15,
        stale_obs_p=0.15,
        silent_fail_tools=["pick", "place"],
    ),
}


class FaultyEnv:
    """Same interface as the wrapped environment."""

    def __init__(self, env: SymbolicTabletop, faults: Faults) -> None:
        self.env = env
        self.faults = faults
        self.level = env.level
        self.last_fault: str | None = None  # fault that hit the latest step, for the trace

    def reset(self, task_id: str, seed: int) -> Observation:
        obs = self.env.reset(task_id, seed)
        self._key = f"{task_id}:{seed}"
        self._t = 0
        self._over = False
        self._last_seen: Observation | None = None
        self._in_a_row: dict[str, int] = {}
        self.last_fault = None
        return obs

    @property
    def task(self) -> TaskSpec:
        return self.env.task

    def true_state(self) -> State:
        return self.env.true_state()

    def is_success(self) -> bool:
        return self.env.is_success()

    def observation(self) -> Observation:
        """The fault-free view, used for traces. Agents only get what `step` returns."""
        return self.env.observation()

    def step(self, tool_call: ToolCall) -> ToolResult:
        self.last_fault = None
        rng = random.Random(f"{self._key}:{self._t}")
        self._t += 1
        if self._over or check_call(tool_call):
            return self.env.step(tool_call)
        if tool_call.name == "observe":
            return self._observe(tool_call, rng)
        if tool_call.name in PHYSICAL_ACTIONS:
            return self._act(tool_call, rng)
        self._over = True
        return self.env.step(tool_call)

    def _act(self, call: ToolCall, rng: random.Random) -> ToolResult:
        # Always draw the same numbers in the same order, whatever happens with them.
        silent, lost, where = rng.random(), rng.random(), rng.random()
        before = self.env.true_state()
        result = self.env.step(call)
        if not result.ok:
            return result  # the agent already gets an honest error
        key = call.model_dump_json()
        if self._in_a_row.get(key, 0) >= MAX_IN_A_ROW:
            self._in_a_row[key] = 0
            return result
        f = self.faults
        if silent < f.silent_fail_p and call.name in f.silent_fail_tools:
            self.env.set_true_state(_failed_version(before, call, where))
            self.last_fault = f"silent_failure:{call.name}"
        elif lost < f.lost_confirm_p:
            self.last_fault = f"lost_confirm:{call.name}"
            result = err("timeout", f"No confirmation received for '{call.name}'.")
        else:
            self._in_a_row[key] = 0
            return result
        self._in_a_row[key] = self._in_a_row.get(key, 0) + 1
        return result

    def _observe(self, call: ToolCall, rng: random.Random) -> ToolResult:
        stale, occluded, which = rng.random(), rng.random(), rng.random()
        result = self.env.step(call)
        obs = Observation.model_validate(result.data)
        previous, self._last_seen = self._last_seen, obs
        if self._in_a_row.get("observe", 0) >= MAX_IN_A_ROW:
            self._in_a_row["observe"] = 0
            return result
        candidates = [o.id for o in obs.objects if not o.held]
        if stale < self.faults.stale_obs_p and previous is not None and previous != obs:
            self.last_fault = "stale_obs"
            obs = previous
        elif occluded < self.faults.occlusion_p and candidates:
            gone = candidates[int(which * len(candidates))]
            self.last_fault = f"occlusion:{gone}"
            obs = _without(obs, gone)
        else:
            self._in_a_row["observe"] = 0
            return result
        self._in_a_row["observe"] = self._in_a_row.get("observe", 0) + 1
        return result.model_copy(update={"data": obs.model_dump()})


def _failed_version(before: State, call: ToolCall, where: float) -> State:
    """The world after an action that silently failed."""
    state = before.model_copy(deep=True)
    if call.name != "place":
        return state  # nothing moved: still not held, lid unchanged
    # A placed cube always leaves the gripper, but lands on a pad it was not meant for:
    # another pad, or the table right next to the box or cube it was aimed at.
    target = call.args["target"]
    if target in state.locations:
        others = [loc for loc in state.locations if loc != target]
        landed = others[int(where * len(others))]
    elif target in state.containers:
        landed = state.containers[target].location
    else:
        # None is impossible here: the target cube is not in the gripper.
        landed = base_location(state, target) or state.locations[0]
    apply_action(state, call.model_copy(update={"args": {**call.args, "target": landed}}))
    return state


def _without(obs: Observation, object_id: str) -> Observation:
    obs = obs.model_copy(deep=True)
    obs.objects = [o for o in obs.objects if o.id != object_id]
    for c in obs.containers:
        if c.contents is not None:
            c.contents = [o for o in c.contents if o != object_id]
    return obs
