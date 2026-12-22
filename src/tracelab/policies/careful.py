"""Careful policy: a scripted agent that plays fair.

Unlike the oracle, it only knows what the tools tell it. It looks after every action, trusts the
picture and not the "ok", and repeats what did not work. It is told the goals (not the wording),
so it measures one thing: can the task be solved from observations alone, faults included, within
the step budget? If this policy succeeds, a model that fails can't blame the environment.
"""

from __future__ import annotations

from tracelab.analysis.predicates import all_satisfied
from tracelab.envs.base import ContainerState, ObjectState, Observation, RobotEnv, State
from tracelab.policies.base import PolicyOutput
from tracelab.skills.schemas import ToolCall, ToolResult
from tracelab.tasks.planner import next_action

OBSERVE = ToolCall(name="observe")


class CarefulPolicy:
    name = "careful"
    provider = "scripted"
    model = "careful"
    temperature = 0.0
    prompt_version = "-"

    def __init__(self, env: RobotEnv) -> None:
        self.env = env  # used only to read the goals

    def reset(self, instruction: str) -> None:
        self.goals = self.env.task.goals
        self.belief: State | None = None
        self.looked = False  # was the last call an observe?
        self.misses = 0  # looks in a row in which something needed was not visible

    def act(self, last_results: list[ToolResult]) -> PolicyOutput:
        if not self.looked:
            self.looked = True
            return PolicyOutput(tool_calls=[OBSERVE])
        obs = Observation.model_validate(last_results[0].data)
        self.belief = update_belief(self.belief, obs)
        call = self._decide(self.belief)
        self.looked = call.name == "observe"
        return PolicyOutput(tool_calls=[call])

    def _decide(self, belief: State) -> ToolCall:
        needed = {g.object for g in self.goals}
        needed |= {g.target for g in self.goals if g.type == "on_object"}
        if needed <= set(belief.objects):
            self.misses = 0
            if all_satisfied(belief, self.goals):
                return ToolCall(name="done", args={"summary": "Checked: all goals hold."})
            return next_action(belief, self.goals)  # type: ignore[return-value]
        self.misses += 1
        if self.misses == 1:
            return OBSERVE  # maybe it was only out of view for a moment
        # Still missing: search the closed boxes, with an empty gripper.
        if belief.holding:
            args = {"object_id": belief.holding, "target": belief.locations[0]}
            return ToolCall(name="place", args=args)
        for box in belief.containers.values():
            if not box.is_open:
                return ToolCall(name="open", args={"container_id": box.id})
        return OBSERVE


def update_belief(old: State | None, obs: Observation) -> State:
    """Turn a picture into a State, and remember objects that are out of sight."""
    new = State(
        locations=obs.locations,
        objects={},
        containers={
            c.id: ContainerState(
                id=c.id, type=c.type, color=c.color, location=c.position, is_open=c.is_open
            )
            for c in obs.containers
        },
        holding=obs.gripper_holding,
    )
    for o in obs.objects:
        if o.held:
            kind, support = "gripper", None
        elif o.on_top_of:
            kind, support = "object", o.on_top_of
        elif o.inside:
            kind, support = "container", o.inside
        else:
            kind, support = "location", o.position
        new.objects[o.id] = ObjectState(
            id=o.id, type=o.type, color=o.color, support_kind=kind, support_id=support
        )
    for o in old.objects.values() if old else []:
        # An object that was in the gripper and is not visible now could be anywhere: forget it.
        if o.id not in new.objects and o.support_kind != "gripper":
            new.objects[o.id] = o
    # Drop whatever rests on something unknown, and break contradictions in the memory.
    while bad := [o for o in new.objects.values() if not _grounded(new, o)]:
        for o in bad:
            del new.objects[o.id]
    return new


def _grounded(state: State, obj: ObjectState) -> bool:
    for _ in range(len(state.objects) + 1):
        if obj.support_kind != "object":
            return True
        if obj.support_id not in state.objects:
            return False
        obj = state.objects[obj.support_id]
    return False  # a cycle: old memory and new picture do not fit together
