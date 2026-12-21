"""OpenAI-compatible clients for different providers (Groq, Ollama, vLLM)."""

from __future__ import annotations

import os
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


def make_client(provider: str) -> OpenAI:
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider '{provider}'. Known: {sorted(PROVIDERS)}")
    cfg = PROVIDERS[provider]
    base_url = os.environ.get(f"{provider.upper()}_BASE_URL", cfg["base_url"])
    key = os.environ.get(cfg["key_env"]) if cfg["key_env"] else None
    # Local servers ignore the key; some proxies inject the real key. Never print it.
    return OpenAI(base_url=base_url, api_key=key or "not-set", timeout=60.0, max_retries=3)
