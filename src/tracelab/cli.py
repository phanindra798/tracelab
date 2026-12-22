"""Command line: `tracelab tasks`, `tracelab run`, `tracelab summarize`."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import yaml

from tracelab.analysis.metrics import summarize
from tracelab.envs.symbolic import SymbolicTabletop
from tracelab.faults.injector import FAULT_LEVELS, FaultyEnv
from tracelab.harness.agent import git_commit, run_episode
from tracelab.harness.llm_client import load_dotenv, make_client
from tracelab.policies.careful import CarefulPolicy
from tracelab.policies.llm import LLMPolicy
from tracelab.policies.oracle import OraclePolicy
from tracelab.policies.random_policy import RandomPolicy
from tracelab.tasks.generator import FAMILIES, SPLITS, build_task_from_id, task_ids
from tracelab.traces.writer import TraceWriter, read_traces


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tracelab")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tasks = sub.add_parser("tasks", help="Print generated tasks.")
    _task_args(p_tasks)

    p_run = sub.add_parser("run", help="Run a policy on tasks and save traces.")
    _task_args(p_run)
    p_run.add_argument("--config", help="YAML file with these options; flags given here win.")
    p_run.add_argument("--policy", choices=["oracle", "careful", "random", "llm"])
    p_run.add_argument("--faults", choices=sorted(FAULT_LEVELS), default="none")
    p_run.add_argument("--repeats", type=int, default=1, help="Episodes per task.")
    p_run.add_argument("--provider", default="groq", help="groq | ollama | vllm")
    p_run.add_argument("--model", default=None, help="Model id (llm policy only).")
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--episode-seed", type=int, default=0, help="First seed.")
    p_run.add_argument(
        "--max-steps", type=int, default=None, help="Default: a budget that fits each task."
    )
    p_run.add_argument("--out-dir", default="results")
    p_run.add_argument("--run-id", default=None)

    p_sum = sub.add_parser("summarize", help="Summarize a run directory.")
    p_sum.add_argument("run_dir")

    args = parser.parse_args(argv)
    if args.cmd == "run" and args.config:
        config = yaml.safe_load(Path(args.config).read_text()) or {}
        unknown = set(config) - (set(vars(args)) - {"cmd", "config"})
        if unknown:
            parser.error(f"unknown keys in {args.config}: {sorted(unknown)}")
        p_run.set_defaults(**config)
        args = parser.parse_args(argv)  # again, now with the config values as defaults
    return {"tasks": _cmd_tasks, "run": _cmd_run, "summarize": _cmd_summarize}[args.cmd](args)


def _task_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--families", default=",".join(FAMILIES), help="Comma-separated families.")
    p.add_argument("--split", default="train", choices=SPLITS)
    p.add_argument("--n", type=int, default=5, help="Tasks per family.")
    p.add_argument("--tasks", help="Comma-separated task ids; replaces families/split/n.")


def _selected_task_ids(args) -> list[str]:
    if args.tasks:
        return [t.strip() for t in args.tasks.split(",")]
    ids: list[str] = []
    for fam in args.families.split(","):
        ids += task_ids(fam.strip(), args.split, args.n)
    return ids


def _cmd_tasks(args) -> int:
    for tid in _selected_task_ids(args):
        task = build_task_from_id(tid)
        print(f"{tid:28s} [{task.oracle_steps:2d} steps] {task.instruction}")
    return 0


def _cmd_run(args) -> int:
    load_dotenv()
    if args.policy not in ("oracle", "careful", "random", "llm"):
        print("--policy is required (oracle, careful, random or llm)", file=sys.stderr)
        return 2
    if args.faults not in FAULT_LEVELS:  # can come from a config file
        print(f"unknown fault level '{args.faults}'", file=sys.stderr)
        return 2
    env = FaultyEnv(SymbolicTabletop(), FAULT_LEVELS[args.faults])
    if args.policy == "oracle":
        policy = OraclePolicy(env)
    elif args.policy == "careful":
        policy = CarefulPolicy(env)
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
    seeds = range(args.episode_seed, args.episode_seed + args.repeats)
    for tid, seed in [(tid, seed) for tid in _selected_task_ids(args) for seed in seeds]:
        trace = run_episode(
            env, policy, tid, episode_seed=seed, max_steps=args.max_steps, run_id=run_id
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
    print(f"gave up: {s['give_ups']}   faults per episode: {s['mean_faults']:.1f}")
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
