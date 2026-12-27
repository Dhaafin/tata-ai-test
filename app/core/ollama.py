"""Shared async HTTP client helpers for local Ollama."""

from __future__ import annotations

import httpx
from fastapi import HTTPException, Request, status

from app.core.config import (
    METADATA_TIMEOUT,
    OLLAMA_BASE_URL,
    REQUEST_TIMEOUT,
    validate_local_url,
)


def create_ollama_client(
    base_url: str = OLLAMA_BASE_URL,
    timeout: float = REQUEST_TIMEOUT,
) -> httpx.AsyncClient:
    """Create a loopback-only async HTTP client that never uses env proxies."""
    validate_local_url(base_url)
    return httpx.AsyncClient(
        base_url=base_url,
        timeout=httpx.Timeout(timeout, connect=min(5.0, timeout)),
        trust_env=False,
        follow_redirects=False,
    )


def get_client(request: Request) -> httpx.AsyncClient:
    """FastAPI dependency returning the app-scoped Ollama HTTP client."""
    client = getattr(request.app.state, "ollama_client", None)
    if client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ollama HTTP client is not initialized.",
        )
    return client


def normalize_model_name(name: str) -> str:
    """Normalize Ollama model names by adding ':latest' when no tag is present."""
    cleaned = name.strip()
    if not cleaned:
        return ""
    if ":" not in cleaned:
        return f"{cleaned}:latest"
    return cleaned


def _extract_models(resp: httpx.Response) -> list[dict]:
    data = resp.json()
    if not isinstance(data, dict):
        raise ValueError("Ollama response root must be a JSON object.")
    models = data.get("models")
    if models is None:
        return []
    if not isinstance(models, list):
        raise ValueError("Ollama 'models' field must be a list.")
    return [m for m in models if isinstance(m, dict)]


async def fetch_installed_models(client: httpx.AsyncClient) -> list[dict]:
    resp = await client.get("/api/tags", timeout=METADATA_TIMEOUT)
    resp.raise_for_status()
    return _extract_models(resp)


async def fetch_running_models(client: httpx.AsyncClient) -> list[dict]:
    resp = await client.get("/api/ps", timeout=METADATA_TIMEOUT)
    resp.raise_for_status()
    return _extract_models(resp)


async def request_chat_completion(
    client: httpx.AsyncClient,
    payload: dict,
) -> dict:
    resp = await client.post("/api/chat", json=payload)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, dict):
        raise ValueError("Ollama chat response root must be a JSON object.")
    if data.get("error"):
        raise ValueError(f"Ollama returned error payload: {data.get('error')}")
    return data


async def request_embeddings(
    client: httpx.AsyncClient,
    model: str,
    texts: list[str],
) -> list[list[float]]:
    """Request dense embeddings from local Ollama /api/embed."""
    if not texts:
        return []
    resp = await client.post("/api/embed", json={"model": model, "input": texts})
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, dict):
        raise ValueError("Ollama embed response root must be a JSON object.")
    if data.get("error"):
        raise ValueError(f"Ollama embed error: {data.get('error')}")
    embeddings = data.get("embeddings")
    if not isinstance(embeddings, list) or len(embeddings) != len(texts):
        raise ValueError("Ollama embed response returned unexpected embedding count.")
    return embeddings
