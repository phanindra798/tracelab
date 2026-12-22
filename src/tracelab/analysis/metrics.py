"""Summary metrics over a list of traces."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean

from tracelab.analysis.stats import wilson_interval
from tracelab.traces.schema import Trace


def summarize(all_traces: list[Trace]) -> dict:
    # Episodes cut short by infrastructure (API down, rate limit) say nothing about the
    # model, so they are excluded from rates and reported separately. Model mistakes
    # (bad tool calls, wrong actions) are recorded as steps and DO count.
    infra_errors = [t for t in all_traces if t.outcome.termination == "error"]
    traces = [t for t in all_traces if t.outcome.termination != "error"]
    n = len(traces)
    succ = sum(t.outcome.success for t in traces)
    false_claims = sum(t.outcome.claimed_success and not t.outcome.success for t in traces)
    give_ups = sum(t.outcome.termination == "give_up" for t in traces)
    rate, lo, hi = wilson_interval(succ, n)
    fc_rate, fc_lo, fc_hi = wilson_interval(false_claims, n)
    errors: dict[str, int] = defaultdict(int)
    for t in traces:
        for s in t.steps:
            if s.tool_result.error_code:
                errors[s.tool_result.error_code] += 1
    by_family: dict[str, dict] = {}
    for fam in sorted({t.task.family for t in traces}):
        sub = [t for t in traces if t.task.family == fam]
        k = sum(t.outcome.success for t in sub)
        r, flo, fhi = wilson_interval(k, len(sub))
        by_family[fam] = {"n": len(sub), "success": k, "rate": r, "ci95": [flo, fhi]}
    successes = [t for t in traces if t.outcome.success]
    return {
        "n_episodes": n,
        "n_infra_errors": len(infra_errors),
        "infra_error_task_ids": [t.task.task_id for t in infra_errors],
        "success": succ,
        "success_rate": rate,
        "success_ci95": [lo, hi],
        "false_success_claims": false_claims,
        "false_success_claim_rate": fc_rate,
        "false_success_claim_ci95": [fc_lo, fc_hi],
        "give_ups": give_ups,
        # Gave up although the goal was already reached. Counts as a success.
        "give_ups_at_goal": sum(
            t.outcome.termination == "give_up" and t.outcome.success for t in traces
        ),
        "mean_faults": (
            mean(sum(s.fault_injected is not None for s in t.steps) for t in traces)
            if traces
            else 0
        ),
        "mean_steps_on_success": mean(t.outcome.n_steps for t in successes) if successes else None,
        "mean_tokens": mean(t.outcome.total_tokens for t in traces) if traces else 0,
        "terminations": _count(t.outcome.termination for t in traces),
        "tool_errors": dict(sorted(errors.items(), key=lambda kv: -kv[1])),
        "by_family": by_family,
    }


def _count(items) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for i in items:
        out[i] += 1
    return dict(out)
