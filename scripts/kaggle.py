"""Run TraceLab on Kaggle's two T4 GPUs: one Ollama server and one model per GPU.

In a Kaggle notebook (GPU T4 x2, Internet on), one cell (see docs/RUNNING.md):

    !git clone -q https://github.com/phanindra798/tracelab
    !cd tracelab && python scripts/kaggle.py

It installs Ollama, downloads the models, runs the speed test, and writes everything to
/kaggle/working/tracelab-results.zip. Uses only the standard library.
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


def run_job(gpu: int, model: str, thinking: str, args, out_dir: Path) -> None:
    label = f"{model.replace(':', '-')}-{'think' if thinking == 'on' else 'nothink'}"
    run_id = f"{datetime.now():%Y%m%d-%H%M}-speed-kaggle-{label}"
    cmd = ["uv", "run", "--no-sync", "tracelab", "run", "--config", "experiments/speed_test.yaml"]
    cmd += ["--model", model, "--n", str(args.n), "--workers", str(WORKERS), "--run-id", run_id]
    cmd += ["--max-minutes", str(args.max_minutes), "--out-dir", str(out_dir)]
    if thinking == "off":
        cmd += ["--reasoning-effort", "none"]
    env = os.environ | {"OLLAMA_BASE_URL": f"http://127.0.0.1:{FIRST_PORT + gpu}/v1"}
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
    parser.add_argument("--models", default="qwen3.5:4b,qwen3.5:9b", help="One per GPU.")
    parser.add_argument("--thinking", default="on,off", help="Settings to test, one after another.")
    parser.add_argument("--n", type=int, default=2, help="Tasks per family (5 families).")
    parser.add_argument("--max-minutes", type=float, default=20, help="Per model and setting.")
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
        for thinking in args.thinking.split(","):
            jobs = [
                threading.Thread(target=run_job, args=(gpu, model, thinking, args, out_dir))
                for gpu, model in enumerate(models)
            ]
            for j in jobs:
                j.start()
            for j in jobs:
                j.join()
    finally:
        for s in servers:
            s.terminate()
        # Also after a failure: the traces so far and the server logs are useful.
        archive = shutil.make_archive(str(work / "tracelab-results"), "zip", out_dir)
        print(f"\nResults: {archive}", flush=True)


if __name__ == "__main__":
    main()
