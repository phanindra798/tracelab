"""OpenAI-compatible clients for different providers (Groq, Ollama, vLLM)."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

from openai import OpenAI

PROVIDERS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
    "ollama": {"base_url": "http://localhost:11434/v1", "key_env": None},
    "vllm": {"base_url": "http://localhost:8000/v1", "key_env": None},
}


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines). Existing environment variables win."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


MIN_CONTEXT = 8192  # tokens; a long episode does not fit in less


def make_client(provider: str) -> OpenAI:
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider '{provider}'. Known: {sorted(PROVIDERS)}")
    cfg = PROVIDERS[provider]
    base_url = os.environ.get(f"{provider.upper()}_BASE_URL", cfg["base_url"])
    key = os.environ.get(cfg["key_env"]) if cfg["key_env"] else None
    # Local servers ignore the key; some proxies inject the real key. Never print it.
    # A local model may need minutes for one answer. No retries there: a retry would hide a broken
    # tool call, which is the model's own mistake.
    local = cfg["key_env"] is None
    return OpenAI(
        base_url=base_url,
        api_key=key or "not-set",
        timeout=900.0 if local else 60.0,
        max_retries=0 if local else 3,
    )


def ollama_model_info(client: OpenAI, model: str) -> dict:
    """Load the model and report its real context size and how much of it is on the GPU.

    With less than 24 GB of GPU memory Ollama uses 4,096 tokens by default. When a chat gets
    longer, it silently drops the oldest messages, and the agent forgets what it did.
    """
    client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": "Say ok."}], max_tokens=1
    )
    # The model is loaded now, so this measures only the writing speed.
    start = time.perf_counter()
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Count from 1 to 100, separated by commas."}],
        max_tokens=100,
    )
    speed = r.usage.completion_tokens / (time.perf_counter() - start)
    url = str(client.base_url).rstrip("/").removesuffix("/v1") + "/api/ps"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # local: no proxy
    with opener.open(url, timeout=30) as r:
        loaded = json.load(r)["models"]
    names = {model, f"{model}:latest"}
    info = next(m for m in loaded if m["name"] in names or m["model"] in names)
    return {
        "context_length": info["context_length"],
        "gpu_share": round(info["size_vram"] / info["size"], 2) if info["size"] else 0.0,
        "tokens_per_second": round(speed, 1),
        "digest": info["digest"],
        "quantization": info.get("details", {}).get("quantization_level"),
    }
