"""Health check endpoint."""

from __future__ import annotations

import asyncio
import logging
from typing import Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from app.core.config import DEFAULT_MODEL
from app.core.ollama import (
    fetch_installed_models,
    fetch_running_models,
    get_client,
    normalize_model_name,
)

logger = logging.getLogger("private-ai-server")
router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    default_model: str
    model_installed: bool
    model_loaded: bool
    loaded_memory_mb: float
    loaded_vram_mb: float


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={
        502: {"description": "Malformed response from local Ollama."},
        503: {"description": "Local Ollama service is unreachable."},
        504: {"description": "Local Ollama health check timed out."},
    },
)
async def health_check(
    client: httpx.AsyncClient = Depends(get_client),
) -> HealthResponse:
    """Check server health, local Ollama connectivity, and default model status."""
    try:
        installed, running = await asyncio.gather(
            fetch_installed_models(client),
            fetch_running_models(client),
        )
    except httpx.TimeoutException as exc:
        logger.error("Health check timed out against local Ollama (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Local Ollama health check timed out.",
        ) from exc
    except httpx.HTTPStatusError as exc:
        logger.error("Ollama health check returned HTTP %s.", exc.response.status_code)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Local Ollama returned an unexpected error status.",
        ) from exc
    except httpx.RequestError as exc:
        logger.error("Failed to reach local Ollama (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Local Ollama service is unreachable. Ensure Ollama is running.",
        ) from exc
    except ValueError as exc:
        logger.error("Malformed response from local Ollama: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Received malformed response from local Ollama.",
        ) from exc

    target = normalize_model_name(DEFAULT_MODEL)
    installed_names = {
        normalize_model_name(str(m.get("name", "")))
        for m in installed
        if m.get("name")
    }
    loaded_info = next(
        (m for m in running if normalize_model_name(str(m.get("name", ""))) == target),
        None,
    )

    model_installed = target in installed_names
    loaded_size = float((loaded_info.get("size") if loaded_info else 0) or 0)
    loaded_vram = float((loaded_info.get("size_vram") if loaded_info else 0) or 0)

    return HealthResponse(
        status="ok" if model_installed else "degraded",
        default_model=DEFAULT_MODEL,
        model_installed=model_installed,
        model_loaded=loaded_info is not None,
        loaded_memory_mb=round(loaded_size / (1024 * 1024), 1),
        loaded_vram_mb=round(loaded_vram / (1024 * 1024), 1),
    )
