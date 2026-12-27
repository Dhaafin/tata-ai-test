"""Shared async HTTP client for local Ollama."""

from __future__ import annotations

import httpx
from fastapi import HTTPException, status

from app.core.config import OLLAMA_BASE_URL, REQUEST_TIMEOUT

_client: httpx.AsyncClient | None = None


def init_client() -> None:
    global _client
    _client = httpx.AsyncClient(
        base_url=OLLAMA_BASE_URL,
        timeout=httpx.Timeout(REQUEST_TIMEOUT, connect=5.0),
    )


async def close_client() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


def get_client() -> httpx.AsyncClient:
    if _client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ollama HTTP client is not initialized.",
        )
    return _client


async def fetch_installed_models(client: httpx.AsyncClient) -> list[dict]:
    resp = await client.get("/api/tags")
    resp.raise_for_status()
    return resp.json().get("models", [])


async def fetch_running_models(client: httpx.AsyncClient) -> list[dict]:
    resp = await client.get("/api/ps")
    resp.raise_for_status()
    return resp.json().get("models", [])
