"""Application settings and local-only URL validation."""

from __future__ import annotations

import os
from urllib.parse import urlparse

from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_MODEL = os.getenv("MODEL_NAME", "gemma3:4b").strip()
DEFAULT_KEEP_ALIVE = os.getenv("KEEP_ALIVE", "30m").strip()
MAX_CONCURRENT = max(1, int(os.getenv("MAX_CONCURRENT", "2")))
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "120"))
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))

ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def validate_local_url(url: str = OLLAMA_BASE_URL) -> None:
    """Ensure the Ollama backend points strictly to a local loopback host."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in ALLOWED_LOCAL_HOSTS:
        raise RuntimeError(
            f"OLLAMA_BASE_URL must point to a local loopback host ({ALLOWED_LOCAL_HOSTS}), "
            f"got '{url}'."
        )
