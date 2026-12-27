"""Chat inference endpoint backed by local Ollama."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Literal

import httpx
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.config import (
    DEFAULT_KEEP_ALIVE,
    DEFAULT_MODEL,
    MAX_CONCURRENT,
    REQUEST_TIMEOUT,
)
from app.core.ollama import fetch_installed_models, get_client

logger = logging.getLogger("private-ai-server")
router = APIRouter(prefix="/v1", tags=["chat"])

inference_semaphore = asyncio.Semaphore(MAX_CONCURRENT)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    prompt: str | None = Field(default=None, min_length=1, max_length=8000)
    messages: list[ChatMessage] | None = Field(default=None, min_length=1)
    system: str | None = Field(default=None, min_length=1, max_length=4000)
    model: str | None = Field(default=None, min_length=1, max_length=128)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)
    keep_alive: str | int | None = Field(default=None)

    @model_validator(mode="after")
    def validate_input(self) -> "ChatRequest":
        if not self.prompt and not self.messages:
            raise ValueError("Provide at least one of 'prompt' or 'messages'.")
        if self.prompt and self.messages:
            raise ValueError("Provide either 'prompt' or 'messages', not both.")
        return self


class ChatMetrics(BaseModel):
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    tokens_per_sec: float


class ChatResponse(BaseModel):
    model: str
    reply: str
    metrics: ChatMetrics


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Run local chat inference via Ollama."""
    client = get_client()
    model_name = req.model or DEFAULT_MODEL
    keep_alive = req.keep_alive if req.keep_alive is not None else DEFAULT_KEEP_ALIVE

    # Allowlist check against locally installed models (never trigger external pulls)
    try:
        installed = await fetch_installed_models(client)
    except httpx.HTTPError as exc:
        logger.error("Failed to reach local Ollama: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Local Ollama service is unreachable.",
        ) from exc

    installed_names = {m.get("name", "") for m in installed}
    if model_name not in installed_names:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_name}' not found locally. Available: {sorted(installed_names)}",
        )

    messages: list[dict[str, str]] = []
    if req.system:
        messages.append({"role": "system", "content": req.system})
    if req.messages:
        messages.extend(m.model_dump() for m in req.messages)
    elif req.prompt:
        messages.append({"role": "user", "content": req.prompt})

    options: dict[str, int | float] = {"temperature": req.temperature}
    if req.max_tokens is not None:
        options["num_predict"] = req.max_tokens

    ollama_payload = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "keep_alive": keep_alive,
        "options": options,
    }

    if inference_semaphore.locked():
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Server is busy processing other requests. Please try again shortly.",
        )

    start = time.perf_counter()
    async with inference_semaphore:
        try:
            resp = await client.post("/api/chat", json=ollama_payload)
            resp.raise_for_status()
        except httpx.TimeoutException as exc:
            logger.error("Inference timeout | model=%s | timeout=%.1fs", model_name, REQUEST_TIMEOUT)
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Request to local model timed out.",
            ) from exc
        except httpx.HTTPError as exc:
            logger.error("Ollama error | model=%s | err=%s", model_name, exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to get a response from local Ollama.",
            ) from exc

    latency_ms = int((time.perf_counter() - start) * 1000)
    data = resp.json()

    reply = data.get("message", {}).get("content", "")
    prompt_tokens = int(data.get("prompt_eval_count", 0))
    completion_tokens = int(data.get("eval_count", 0))
    eval_duration_ns = int(data.get("eval_duration", 0))
    tokens_per_sec = (
        round(completion_tokens / (eval_duration_ns / 1e9), 2)
        if eval_duration_ns > 0 and completion_tokens > 0
        else 0.0
    )

    logger.info(
        "POST /v1/chat 200 | model=%s | latency_ms=%d | prompt_tok=%d | completion_tok=%d | tok_s=%.2f",
        model_name,
        latency_ms,
        prompt_tokens,
        completion_tokens,
        tokens_per_sec,
    )

    return ChatResponse(
        model=model_name,
        reply=reply,
        metrics=ChatMetrics(
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            tokens_per_sec=tokens_per_sec,
        ),
    )
