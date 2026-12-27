"""Application settings and local-only validation."""

from __future__ import annotations

import ipaddress
import math
import os
from urllib.parse import urlparse

from dotenv import load_dotenv

load_dotenv()


def _parse_int(name: str, default: int, *, minimum: int, maximum: int | None = None) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got '{raw}'.") from exc
    if value < minimum or (maximum is not None and value > maximum):
        bounds = f"{minimum}..{maximum}" if maximum is not None else f">= {minimum}"
        raise RuntimeError(f"{name} must be in range {bounds}, got {value}.")
    return value


def _parse_positive_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number, got '{raw}'.") from exc
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError(f"{name} must be a finite number > 0, got {value}.")
    return value


API_KEY = os.getenv("API_KEY", "").strip()
MIN_API_KEY_LENGTH = 16
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip().rstrip("/")
DEFAULT_MODEL = os.getenv("MODEL_NAME", "gemma3:4b").strip()
EMBED_MODEL = os.getenv("EMBED_MODEL", "paraphrase-multilingual:latest").strip()
DOCUMENTS_DIR = os.getenv("DOCUMENTS_DIR", "data/dokumen").strip()
INDICATORS_CSV_PATH = os.getenv("INDICATORS_CSV_PATH", "data/indikator.csv").strip()
RAG_DB_PATH = os.getenv("RAG_DB_PATH", "data/rag.db").strip()
RAG_PROMPT_PATH = os.getenv("RAG_PROMPT_PATH", "prompts/rag_system.md").strip()
RAG_TOP_K = _parse_int("RAG_TOP_K", 4, minimum=1, maximum=20)
DEFAULT_KEEP_ALIVE = os.getenv("KEEP_ALIVE", "30m").strip()
MAX_CONCURRENT = _parse_int("MAX_CONCURRENT", 2, minimum=1, maximum=64)
REQUEST_TIMEOUT = _parse_positive_float("REQUEST_TIMEOUT", 120.0)
METADATA_TIMEOUT = min(5.0, REQUEST_TIMEOUT)
HOST = os.getenv("HOST", "127.0.0.1").strip()
PORT = _parse_int("PORT", 8000, minimum=1, maximum=65535)

ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
_ALLOWED_HOSTS_DISPLAY = ", ".join(sorted(ALLOWED_LOCAL_HOSTS))


def _is_loopback_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    lowered = hostname.lower()
    if lowered == "localhost":
        return True
    try:
        return ipaddress.ip_address(lowered).is_loopback
    except ValueError:
        return False


def validate_local_host(host: str = HOST) -> None:
    """Ensure the server binds strictly to a loopback host."""
    if not _is_loopback_host(host):
        raise RuntimeError(
            f"HOST must be a local loopback host ({_ALLOWED_HOSTS_DISPLAY}), got '{host}'."
        )


def validate_api_key(api_key: str = API_KEY) -> None:
    """Ensure API_KEY is configured and meets minimum length."""
    if not api_key:
        raise RuntimeError("API_KEY must be set in .env before starting the server.")
    if len(api_key) < MIN_API_KEY_LENGTH:
        raise RuntimeError(
            f"API_KEY must be at least {MIN_API_KEY_LENGTH} characters long."
        )


def validate_local_url(url: str = OLLAMA_BASE_URL) -> None:
    """Ensure the Ollama backend points strictly to a clean local loopback URL."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise RuntimeError(f"OLLAMA_BASE_URL must use http or https, got '{url}'.")
    if parsed.username or parsed.password:
        raise RuntimeError("OLLAMA_BASE_URL must not contain embedded credentials.")
    if parsed.query or parsed.fragment:
        raise RuntimeError("OLLAMA_BASE_URL must not contain query parameters or fragments.")
    if parsed.path not in {"", "/"}:
        raise RuntimeError("OLLAMA_BASE_URL must not contain a URL path.")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise RuntimeError(f"OLLAMA_BASE_URL contains an invalid port: '{url}'.") from exc
    if not _is_loopback_host(parsed.hostname):
        raise RuntimeError(
            f"OLLAMA_BASE_URL must point to a local loopback host ({_ALLOWED_HOSTS_DISPLAY}), "
            f"got '{parsed.hostname}'."
        )
