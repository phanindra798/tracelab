"""Command line: `tracelab tasks`, `tracelab run`, `tracelab summarize`."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from tracelab.analysis.metrics import summarize
from tracelab.envs.symbolic import SymbolicTabletop
from tracelab.harness.agent import git_commit, run_episode
from tracelab.harness.llm_client import load_dotenv, make_client
from tracelab.policies.llm import LLMPolicy
from tracelab.policies.oracle import OraclePolicy
from tracelab.policies.random_policy import RandomPolicy
from tracelab.tasks.generator import FAMILIES, build_task_from_id, task_ids
from tracelab.traces.writer import TraceWriter, read_traces


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tracelab")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tasks = sub.add_parser("tasks", help="Print generated tasks.")
    _task_args(p_tasks)

    p_run = sub.add_parser("run", help="Run a policy on tasks and save traces.")
    _task_args(p_run)
    p_run.add_argument("--policy", choices=["oracle", "random", "llm"], required=True)
    p_run.add_argument("--provider", default="groq", help="groq | ollama | vllm")
    p_run.add_argument("--model", default=None, help="Model id (llm policy only).")
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--episode-seed", type=int, default=0)
    p_run.add_argument("--max-steps", type=int, default=30)
    p_run.add_argument("--out-dir", default="results")
    p_run.add_argument("--run-id", default=None)

    p_sum = sub.add_parser("summarize", help="Summarize a run directory.")
    p_sum.add_argument("run_dir")

    args = parser.parse_args(argv)
    return {"tasks": _cmd_tasks, "run": _cmd_run, "summarize": _cmd_summarize}[args.cmd](args)


def _task_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--families", default=",".join(FAMILIES), help="Comma-separated families.")
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.add_argument("--n", type=int, default=5, help="Tasks per family.")


def _selected_task_ids(args) -> list[str]:
    ids: list[str] = []
    for fam in args.families.split(","):
        ids += task_ids(fam.strip(), args.split, args.n)
    return ids


def _cmd_tasks(args) -> int:
    for tid in _selected_task_ids(args):
        task = build_task_from_id(tid)
        print(f"{tid:28s} {task.instruction}")
    return 0


def _cmd_run(args) -> int:
    load_dotenv()
    env = SymbolicTabletop()
    if args.policy == "oracle":
        policy = OraclePolicy(env)
    elif args.policy == "random":
        policy = RandomPolicy(env, seed=args.episode_seed)
    else:
        if not args.model:
            print("--model is required for --policy llm", file=sys.stderr)
            return 2
        policy = LLMPolicy(
            make_client(args.provider), args.model, args.provider, temperature=args.temperature
        )

    label = re.sub(r"[^A-Za-z0-9.]+", "-", policy.model).strip("-")
    run_id = args.run_id or f"{datetime.now():%Y%m%d-%H%M%S}-{args.policy}-{label}"
    run_dir = Path(args.out_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {k: v for k, v in vars(args).items() if k != "cmd"}
    config.update(run_id=run_id, git_commit=git_commit())
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    writer = TraceWriter(run_dir / "traces.jsonl")
    traces = []
    for tid in _selected_task_ids(args):
        trace = run_episode(
            env, policy, tid, episode_seed=args.episode_seed, max_steps=args.max_steps,
            run_id=run_id,
        )
        writer.write(trace)
        traces.append(trace)
        o = trace.outcome
        mark = "OK  " if o.success else ("FAKE" if o.claimed_success else "FAIL")
        print(f"[{mark}] {tid:28s} steps={o.n_steps:2d} end={o.termination}")

    summary = summarize(traces)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    _print_summary(run_id, summary)
    return 0


def _cmd_summarize(args) -> int:
    run_dir = Path(args.run_dir)
    summary = summarize(list(read_traces(run_dir / "traces.jsonl")))
    _print_summary(run_dir.name, summary)
    return 0


def _print_summary(run_id: str, s: dict) -> None:
    lo, hi = s["success_ci95"]
    print(f"\nrun_id: {run_id}")
    print(
        f"success: {s['success']}/{s['n_episodes']} = {s['success_rate']:.0%} "
        f"(95% CI {lo:.0%}-{hi:.0%})"
    )
    print(f"false success claims: {s['false_success_claims']}/{s['n_episodes']}")
    print(f"terminations: {s['terminations']}")
    if s["n_infra_errors"]:
        print(
            f"excluded (infrastructure errors, rerun these): {s['n_infra_errors']} "
            f"{s['infra_error_task_ids']}"
        )
    if s["tool_errors"]:
        print(f"tool errors: {s['tool_errors']}")


if __name__ == "__main__":
    raise SystemExit(main())
