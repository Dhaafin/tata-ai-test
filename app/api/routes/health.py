"""Health check endpoint."""

from __future__ import annotations

import logging

import httpx
from fastapi import APIRouter, HTTPException, status

from app.core.config import DEFAULT_MODEL, OLLAMA_BASE_URL
from app.core.ollama import fetch_installed_models, fetch_running_models, get_client

logger = logging.getLogger("private-ai-server")
router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check():
    """Check server health, local Ollama connectivity, and default model status."""
    client = get_client()
    try:
        installed = await fetch_installed_models(client)
        running = await fetch_running_models(client)
    except httpx.HTTPError as exc:
        logger.error("Failed to reach local Ollama: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Local Ollama service is unreachable. Ensure Ollama is running.",
        ) from exc

    installed_names = {m.get("name", "") for m in installed}
    loaded_info = next((m for m in running if m.get("name") == DEFAULT_MODEL), None)

    return {
        "status": "ok",
        "ollama_url": OLLAMA_BASE_URL,
        "default_model": DEFAULT_MODEL,
        "model_installed": DEFAULT_MODEL in installed_names,
        "model_loaded": loaded_info is not None,
        "loaded_memory_mb": round(loaded_info["size"] / (1024 * 1024), 1) if loaded_info else 0.0,
        "loaded_vram_mb": round(loaded_info.get("size_vram", 0) / (1024 * 1024), 1) if loaded_info else 0.0,
    }
