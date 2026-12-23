"""Command line: `tracelab tasks | run | summarize | label | compare`."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import yaml

from tracelab.analysis.classify import label, silent_failure_outcomes
from tracelab.analysis.metrics import summarize
from tracelab.analysis.stats import paired_comparison, wilson_interval
from tracelab.envs.symbolic import SymbolicTabletop
from tracelab.faults.injector import FAULT_LEVELS, FaultyEnv
from tracelab.harness.agent import git_commit, run_episode
from tracelab.harness.llm_client import MIN_CONTEXT, load_dotenv, make_client, ollama_model_info
from tracelab.harness.variants import HARNESSES
from tracelab.policies.careful import CarefulPolicy
from tracelab.policies.llm import LLMPolicy
from tracelab.policies.oracle import OraclePolicy
from tracelab.policies.random_policy import RandomPolicy
from tracelab.tasks.generator import FAMILIES, SPLITS, build_task_from_id, task_ids
from tracelab.traces.schema import Trace
from tracelab.traces.writer import TraceWriter, read_traces

POLICIES = ["oracle", "careful", "random", "llm"]
MAX_ERRORS_IN_A_ROW = 8  # then the server is broken, and more episodes would only waste time


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tracelab")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tasks = sub.add_parser("tasks", help="Print generated tasks.")
    _task_args(p_tasks)

    p_run = sub.add_parser("run", help="Run a policy on tasks and save traces.")
    _task_args(p_run)
    p_run.add_argument("--config", help="YAML file with these options; flags given here win.")
    p_run.add_argument("--policy", choices=POLICIES)
    p_run.add_argument("--faults", choices=sorted(FAULT_LEVELS), default="none")
    p_run.add_argument("--harness", choices=HARNESSES, default="baseline")
    p_run.add_argument("--repeats", type=int, default=1, help="Episodes per task.")
    p_run.add_argument("--provider", default="groq", help="groq | ollama | vllm")
    p_run.add_argument("--model", default=None, help="Model id (llm policy only).")
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument(
        "--reasoning-effort",
        default=None,
        help="none | low | medium | high; default: the provider's own setting.",
    )
    p_run.add_argument("--episode-seed", type=int, default=0, help="First seed.")
    p_run.add_argument(
        "--max-steps", type=int, default=None, help="Default: a budget that fits each task."
    )
    p_run.add_argument("--workers", type=int, default=1, help="Episodes to run at the same time.")
    p_run.add_argument(
        "--max-minutes", type=float, default=None, help="Start no new episode after this time."
    )
    p_run.add_argument(
        "--min-speed",
        type=float,
        default=0,
        help="Ollama only: refuse to start below this many tokens per second.",
    )
    p_run.add_argument("--out-dir", default="results")
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument(
        "--resume", action="store_true", help="Continue --run-id: run only what is missing."
    )

    p_sum = sub.add_parser("summarize", help="Summarize a run directory.")
    p_sum.add_argument("run_dir")

    p_label = sub.add_parser("label", help="Label failed episodes with rules; writes labels.jsonl.")
    p_label.add_argument("run_dir")

    p_cmp = sub.add_parser("compare", help="Compare two runs on the same tasks (B minus A).")
    p_cmp.add_argument("run_a", help="One run, or several joined by commas (same order in B).")
    p_cmp.add_argument("run_b")

    args = parser.parse_args(argv)
    if args.cmd == "run" and args.config:
        config = yaml.safe_load(Path(args.config).read_text()) or {}
        unknown = set(config) - (set(vars(args)) - {"cmd", "config"})
        if unknown:
            parser.error(f"unknown keys in {args.config}: {sorted(unknown)}")
        p_run.set_defaults(**config)
        args = parser.parse_args(argv)  # again, now with the config values as defaults
    if args.cmd == "run":
        # Values from a config file do not go through argparse's own checks.
        for name, known in (("policy", POLICIES), ("faults", FAULT_LEVELS), ("harness", HARNESSES)):
            if getattr(args, name) not in known:
                parser.error(f"--{name} must be one of {sorted(known)}")
        if args.policy == "llm" and not args.model:
            parser.error("--model is required for --policy llm")
        if args.resume and not args.run_id:
            parser.error("--resume needs --run-id")
    return {
        "tasks": _cmd_tasks,
        "run": _cmd_run,
        "summarize": _cmd_summarize,
        "label": _cmd_label,
        "compare": _cmd_compare,
    }[args.cmd](args)


def _task_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--families", default=",".join(FAMILIES), help="Comma-separated families.")
    p.add_argument("--split", default="train", choices=SPLITS)
    p.add_argument("--n", type=int, default=5, help="Tasks per family.")
    p.add_argument("--tasks", help="Comma-separated task ids; replaces families/split/n.")


def _selected_task_ids(args) -> list[str]:
    if args.tasks:
        return [t.strip() for t in args.tasks.split(",")]
    per_family = [task_ids(f.strip(), args.split, args.n) for f in args.families.split(",")]
    # One of each family in turn, so that a run that is cut short is still balanced.
    return [tid for group in zip(*per_family, strict=True) for tid in group]


def _cmd_tasks(args) -> int:
    for tid in _selected_task_ids(args):
        task = build_task_from_id(tid)
        print(f"{tid:28s} [{task.oracle_steps:2d} steps] {task.instruction}")
    return 0


# ---------- run ----------


def _make_policy(args, env, client, seed):
    if args.policy == "oracle":
        return OraclePolicy(env)
    if args.policy == "careful":
        return CarefulPolicy(env)
    if args.policy == "random":
        return RandomPolicy(env, seed=seed)
    return LLMPolicy(
        client,
        args.model,
        args.provider,
        temperature=args.temperature,
        reasoning_effort=args.reasoning_effort,
    )


def _cmd_run(args) -> int:
    load_dotenv()
    model = re.sub(r"[^A-Za-z0-9.]+", "-", args.model or args.policy).strip("-")
    run_id = args.run_id or f"{datetime.now():%Y%m%d-%H%M%S}-{args.policy}-{model}"
    run_dir = Path(args.out_dir) / run_id
    config = {k: v for k, v in vars(args).items() if k not in ("cmd", "resume")}
    config.update(run_id=run_id, git_commit=git_commit())
    client = make_client(args.provider) if args.policy == "llm" else None
    if client and args.provider == "ollama":
        info = config["model_info"] = ollama_model_info(client, args.model)
        print(f"model loaded: {info}")
        if info["context_length"] < MIN_CONTEXT:
            raise SystemExit(
                f"The context is only {info['context_length']} tokens; Ollama would silently drop "
                f"old messages. Set it to {MIN_CONTEXT} or more (see docs/RUNNING.md)."
            )
        if info["tokens_per_second"] < args.min_speed:
            raise SystemExit(
                f"Too slow: {info['tokens_per_second']} tokens per second, with "
                f"{info['gpu_share']:.0%} of the model on the GPU. Expected at least "
                f"{args.min_speed:.0f}. Not starting."
            )
    old: list[Trace] = []
    if args.resume and run_dir.exists():
        old = _prepare_resume(run_dir, config)
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    seeds = range(args.episode_seed, args.episode_seed + args.repeats)
    # All tasks once, then all tasks again: also balanced if the run is cut short.
    jobs = [(tid, seed) for seed in seeds for tid in _selected_task_ids(args)]
    finished = {(t.task.task_id, t.env.episode_seed) for t in old}
    todo = [j for j in jobs if j not in finished]
    if old:
        print(f"resuming {run_id}: {len(old)} episodes done, {len(todo)} to go")

    writer = TraceWriter(run_dir / "traces.jsonl")
    start = time.perf_counter()
    errors_in_a_row = 0

    def run_one(job: tuple[str, int]) -> Trace | None:
        nonlocal errors_in_a_row
        if args.max_minutes and time.perf_counter() - start > args.max_minutes * 60:
            return None
        if errors_in_a_row >= MAX_ERRORS_IN_A_ROW:
            return None
        env = FaultyEnv(SymbolicTabletop(), FAULT_LEVELS[args.faults])  # one per episode
        policy = _make_policy(args, env, client, seed=job[1])
        trace = run_episode(
            env,
            policy,
            job[0],
            episode_seed=job[1],
            max_steps=args.max_steps,
            run_id=run_id,
            harness=args.harness,
        )
        writer.write(trace)
        failed = trace.outcome.termination == "error"
        errors_in_a_row = errors_in_a_row + 1 if failed else 0
        o = trace.outcome
        mark = "OK  " if o.success else ("FAKE" if o.claimed_success else "FAIL")
        print(
            f"[{mark}] {job[0]:28s} steps={o.n_steps:2d} end={o.termination:9s} "
            f"{o.wall_time_s:.0f}s",
            flush=True,
        )
        return trace

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        new = [t for t in pool.map(run_one, todo) if t is not None]
    elapsed = time.perf_counter() - start

    summary = summarize(old + new)
    context = config.get("model_info", {}).get("context_length")
    if context:
        summary["context_nearly_full"] = _context_nearly_full(old + new, context)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    _print_summary(run_id, summary)
    if summary.get("context_nearly_full"):
        print(f"WARNING: context nearly full, may be cut: {summary['context_nearly_full']}")
    if len(new) < len(todo):
        too_many = errors_in_a_row >= MAX_ERRORS_IN_A_ROW
        why = f"{errors_in_a_row} errors in a row" if too_many else "--max-minutes"
        print(f"stopped by {why}: {len(todo) - len(new)} episodes left, use --resume")
        if too_many:
            return 1
    if new and args.policy == "llm":
        _print_speed(elapsed, len(new), args.workers)
    return 0


def _context_nearly_full(traces: list[Trace], context: int, margin: int = 1000) -> list[str]:
    """Episodes in which the server may have dropped old messages."""
    return [
        f"{t.task.task_id}:{t.env.episode_seed}"
        for t in traces
        if any(s.input_tokens + s.output_tokens + margin > context for s in t.steps)
    ]


def _prepare_resume(run_dir: Path, config: dict) -> list[Trace]:
    """Check that the settings are the same, and drop episodes that ended in an API error."""
    before = json.loads((run_dir / "config.json").read_text())
    # These may change. The model itself is compared by its digest.
    free = {"config", "workers", "max_minutes", "out_dir", "n", "repeats", "model_info"}
    free |= {"min_speed"}
    changed = [k for k in config if k not in free and config[k] != before.get(k)]
    digests = [c.get("model_info", {}).get("digest") for c in (config, before)]
    if digests[0] != digests[1]:
        changed.append("model digest")
    if changed:
        raise SystemExit(f"cannot resume {run_dir.name}: these settings changed: {changed}")
    path = run_dir / "traces.jsonl"
    traces = list(read_traces(path)) if path.exists() else []
    good = [t for t in traces if t.outcome.termination != "error"]
    if len(good) < len(traces):
        # Never delete data: failed attempts move to their own file, then get rerun.
        with (run_dir / "infra_errors.jsonl").open("a", encoding="utf-8") as f:
            f.writelines(
                t.model_dump_json() + "\n" for t in traces if t.outcome.termination == "error"
            )
        path.write_text("".join(t.model_dump_json() + "\n" for t in good), encoding="utf-8")
    return good


def _print_speed(elapsed: float, n: int, workers: int) -> None:
    per_episode = elapsed / n
    print(f"\nspeed: {per_episode:.0f} seconds per episode ({workers} at a time)")
    for name, count in (("pilot", 250), ("one setup", 300), ("full plan", 4850)):
        print(f"  {name:9s} {count:5d} episodes: about {count * per_episode / 3600:.1f} hours")


# ---------- analysis ----------


def _load(run_dir: str) -> list[Trace]:
    return list(read_traces(Path(run_dir) / "traces.jsonl"))


def _cmd_summarize(args) -> int:
    _print_summary(Path(args.run_dir).name, summarize(_load(args.run_dir)))
    return 0


def _cmd_label(args) -> int:
    endings: Counter[str] = Counter()
    causes: Counter[str] = Counter()
    faults, unexplained = [], 0
    with (Path(args.run_dir) / "labels.jsonl").open("w", encoding="utf-8") as f:
        for t in _load(args.run_dir):
            if t.outcome.termination == "error":
                continue
            faults += silent_failure_outcomes(t)
            if t.outcome.success:
                continue
            labels = label(t)
            endings[str(labels.ending)] += 1
            causes.update(labels.causes)
            unexplained += not labels.causes
            row = {"episode_id": t.episode_id, "task_id": t.task.task_id}
            row["episode_seed"] = t.env.episode_seed
            f.write(json.dumps(row | labels.model_dump()) + "\n")
    print(f"failed episodes: {endings.total()}   endings: {dict(endings.most_common())}")
    print(f"causes: {dict(causes.most_common())}")
    print(f"no cause found by the rules: {unexplained}")
    if faults:
        k = sum(x.recovered for x in faults)
        rate, lo, hi = wilson_interval(k, len(faults))
        share = f"{rate:.0%} ({lo:.0%}-{hi:.0%})"
        print(f"silent failures repaired in time: {k}/{len(faults)} = {share}")
    return 0


_COMPARED = {
    "success": lambda t: t.outcome.success,
    "false claim": lambda t: t.outcome.claimed_success and not t.outcome.success,
    "gave up": lambda t: t.outcome.termination == "give_up",
    "steps": lambda t: t.outcome.n_steps,
    "tokens": lambda t: t.outcome.total_tokens,
}


def _cmd_compare(args) -> int:
    # Only episodes that both runs have, matched by task and seed.
    a, b = (
        {
            (t.task.task_id, t.env.episode_seed, i): t
            for i, run in enumerate(runs.split(","))  # 1st run of A against 1st run of B, ...
            for t in _load(run)
            if t.outcome.termination != "error"
        }
        for runs in (args.run_a, args.run_b)
    )
    shared = sorted(a.keys() & b.keys())
    for name, runs in (("A", args.run_a), ("B", args.run_b)):
        print(f"{name} = {', '.join(Path(r).name for r in runs.split(','))}")
    print(f"{len(shared)} shared episodes (A has {len(a)}, B has {len(b)})\n")
    print(f"{'':12s}{'A':>9s}{'B':>9s}{'B - A':>9s}   95% CI               p")
    for name, value in _COMPARED.items():
        groups: tuple[dict, dict] = (defaultdict(list), defaultdict(list))
        for key in shared:
            for group, run in zip(groups, (a, b), strict=True):
                group[key[0]].append(float(value(run[key])))
        r = paired_comparison(*groups)
        means = [sum(sum(v) for v in g.values()) / len(shared) for g in groups]
        lo, hi = r["ci95"]
        fmt = "{:9.0f}" if name == "tokens" else ("{:9.1f}" if name == "steps" else "{:9.1%}")
        cells = "".join(fmt.format(x) for x in (*means, r["difference"]))
        ci = f"[{fmt.format(lo).strip()}, {fmt.format(hi).strip()}]"
        print(f"{name:12s}{cells}   {ci:20s} {r['p_value']:.4f}")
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
            f"excluded (infrastructure errors, use --resume to rerun): {s['n_infra_errors']} "
            f"{s['infra_error_task_ids']}"
        )
    if s["tool_errors"]:
        print(f"tool errors: {s['tool_errors']}")


if __name__ == "__main__":
    raise SystemExit(main())
