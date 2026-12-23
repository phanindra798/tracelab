"""Run TraceLab on Kaggle's two T4 GPUs: one Ollama server and one model per GPU.

In a Kaggle notebook (GPU T4 x2, Internet on), paste the cell from docs/RUNNING.md.

It installs Ollama, downloads the models, runs a plan (speed or pilot), and writes everything
to /kaggle/working/tracelab-<plan>.zip. Uses only the standard library.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FIRST_PORT = 11434
CONTEXT = 16384  # tokens per episode
WORKERS = 4  # episodes at the same time on one GPU


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def install() -> None:
    if not shutil.which("ollama"):
        sh("apt-get update -qq && apt-get install -y -qq zstd pciutils > /dev/null")
        sh("curl -fsSL https://ollama.com/install.sh | sh")
    if not shutil.which("uv"):
        sh(f"{sys.executable} -m pip install -q uv")
    sh(f"cd {REPO} && uv sync -q --no-dev")


def start_server(gpu: int, log_dir: Path) -> subprocess.Popen:
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "OLLAMA_HOST": f"127.0.0.1:{FIRST_PORT + gpu}",
        "OLLAMA_CONTEXT_LENGTH": str(CONTEXT),
        "OLLAMA_NUM_PARALLEL": str(WORKERS),
        "OLLAMA_KEEP_ALIVE": "60m",
    }
    log = (log_dir / f"ollama-gpu{gpu}.log").open("w")
    server = subprocess.Popen(["ollama", "serve"], env=env, stdout=log, stderr=log)
    for _ in range(60):
        try:
            url = f"http://127.0.0.1:{FIRST_PORT + gpu}/api/version"
            urllib.request.urlopen(url, timeout=2).close()
            return server
        except OSError:
            time.sleep(1)
    raise SystemExit(f"Ollama did not start on GPU {gpu}; see {log.name}")


# (harness, thinking, faults) for each model, in this order.
PLANS = {
    "speed": [("baseline", "on", "high"), ("baseline", "off", "high")],
    "pilot": [
        ("baseline", "on", "high"),
        ("baseline", "on", "very_high"),
        ("baseline", "off", "high"),
        ("baseline", "off", "very_high"),
        ("baseline", "on", "none"),
    ],
    # The main runs (ADR 0007), in two parts because a Kaggle session ends after 12 hours.
    "main1": [("baseline", "off", "high"), ("verify", "off", "high")],
    "main2": [("nudge", "off", "high"), ("baseline", "off", "none")],
    "pilot2": [("baseline", "off", "high"), ("verify", "off", "high")],
}


def run_queue(gpu: int, model: str, args, out_dir: Path) -> None:
    for setup in PLANS[args.plan]:
        run_job(gpu, model, *setup, args, out_dir)


def run_job(
    gpu: int, model: str, harness: str, thinking: str, faults: str, args, out_dir: Path
) -> None:
    mode = "think" if thinking == "on" else "nothink"
    label = f"{model.replace(':', '-')}-{mode}-{harness}-{faults}"
    run_id = f"{datetime.now():%Y%m%d-%H%M}-{args.plan}-kaggle-{label}"
    configs = {"speed": "speed_test.yaml", "main1": "main.yaml", "main2": "main.yaml"}
    config = configs.get(args.plan, f"{args.plan}.yaml")
    cmd = ["uv", "run", "--no-sync", "tracelab", "run", "--config", f"experiments/{config}"]
    cmd += ["--model", model, "--faults", faults, "--harness", harness]
    cmd += ["--workers", str(WORKERS)]
    cmd += ["--run-id", run_id, "--out-dir", str(out_dir)]
    if args.n:
        cmd += ["--n", str(args.n)]
    if thinking == "off":
        cmd += ["--reasoning-effort", "none"]
    env = os.environ | {"OLLAMA_BASE_URL": f"http://127.0.0.1:{FIRST_PORT + gpu}/v1"}
    print(f"[{label}] started {datetime.now():%H:%M}", flush=True)
    p = subprocess.Popen(
        cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    assert p.stdout
    for line in p.stdout:
        print(f"[{label}] {line}", end="", flush=True)
    if p.wait() != 0:
        print(f"[{label}] FAILED with exit code {p.returncode}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", choices=sorted(PLANS), default="speed")
    parser.add_argument("--models", default="qwen3.5:4b,qwen3.5:9b", help="One per GPU.")
    parser.add_argument("--n", type=int, default=None, help="Tasks per family (5 families).")
    parser.add_argument("--work-dir", default="/kaggle/working")
    parser.add_argument("--skip-install", action="store_true")
    args = parser.parse_args()

    work = Path(args.work_dir)
    out_dir = work / "tracelab-results"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_install:
        install()
    models = args.models.split(",")
    servers = [start_server(gpu, out_dir) for gpu in range(len(models))]
    try:
        for model in models:
            env = os.environ | {"OLLAMA_HOST": f"127.0.0.1:{FIRST_PORT}"}
            print(f"downloading {model} ...", flush=True)
            subprocess.run(
                ["ollama", "pull", model], env=env, check=True, stderr=subprocess.DEVNULL
            )
        queues = [
            threading.Thread(target=run_queue, args=(gpu, model, args, out_dir))
            for gpu, model in enumerate(models)
        ]
        for q in queues:
            q.start()
        for q in queues:
            q.join()
    finally:
        for s in servers:
            s.terminate()
        # Also after a failure: the traces so far and the server logs are useful.
        archive = shutil.make_archive(str(work / f"tracelab-{args.plan}"), "zip", out_dir)
        print(f"\nResults: {archive}", flush=True)


if __name__ == "__main__":
    main()
