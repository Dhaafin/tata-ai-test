"""Chat inference endpoint backed by local Ollama."""

from __future__ import annotations

import logging
import re
import time
from typing import Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.config import DEFAULT_KEEP_ALIVE, DEFAULT_MODEL, REQUEST_TIMEOUT
from app.core.ollama import (
    fetch_installed_models,
    get_client,
    normalize_model_name,
    request_chat_completion,
)

logger = logging.getLogger("private-ai-server")
router = APIRouter(prefix="/v1", tags=["chat"])

MAX_MESSAGES = 100
MAX_TOTAL_CHARS = 32000
MAX_KEEP_ALIVE_SECONDS = 86400
_KEEP_ALIVE_RE = re.compile(r"^\d+(\.\d+)?(s|m|h)$")


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    prompt: str | None = Field(default=None, min_length=1, max_length=8000)
    messages: list[ChatMessage] | None = Field(default=None, min_length=1, max_length=MAX_MESSAGES)
    system: str | None = Field(default=None, min_length=1, max_length=4000)
    model: str | None = Field(default=None, min_length=1, max_length=128)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)
    keep_alive: str | int | None = Field(default=None)

    @field_validator("keep_alive", mode="before")
    @classmethod
    def validate_keep_alive(cls, value: object) -> str | int | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("keep_alive cannot be a boolean.")
        if isinstance(value, int):
            if value < 1 or value > MAX_KEEP_ALIVE_SECONDS:
                raise ValueError(
                    f"keep_alive integer must be between 1 and {MAX_KEEP_ALIVE_SECONDS} seconds."
                )
            return value
        if isinstance(value, str):
            stripped = value.strip()
            if not _KEEP_ALIVE_RE.match(stripped):
                raise ValueError("keep_alive must be a positive duration like '30s', '15m', or '1h'.")
            return stripped
        raise ValueError("keep_alive must be a duration string or positive integer.")

    @model_validator(mode="after")
    def validate_input(self) -> "ChatRequest":
        if self.prompt is None and self.messages is None:
            raise ValueError("Provide at least one of 'prompt' or 'messages'.")
        if self.prompt is not None and self.messages is not None:
            raise ValueError("Provide either 'prompt' or 'messages', not both.")
        total_chars = len(self.system or "") + len(self.prompt or "")
        if self.messages is not None:
            total_chars += sum(len(m.content) for m in self.messages)
        if total_chars > MAX_TOTAL_CHARS:
            raise ValueError(f"Total message content exceeds limit of {MAX_TOTAL_CHARS} characters.")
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


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={
        401: {"description": "Missing or invalid API key."},
        404: {"description": "Requested model is not installed locally."},
        429: {"description": "Server is busy processing concurrent requests."},
        502: {"description": "Ollama returned an error or malformed response."},
        503: {"description": "Local Ollama service is unreachable."},
        504: {"description": "Inference request timed out."},
    },
)
async def chat(
    req: ChatRequest,
    request: Request,
    client: httpx.AsyncClient = Depends(get_client),
) -> ChatResponse:
    """Run local chat inference via Ollama."""
    state = request.app.state
    if state.active_inferences >= state.max_concurrent:
        logger.warning("POST /v1/chat 429 | active=%d", state.active_inferences)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Server is busy processing other requests. Please try again shortly.",
            headers={"Retry-After": "1"},
        )

    state.active_inferences += 1
    try:
        model_name = req.model if req.model is not None else DEFAULT_MODEL
        keep_alive = req.keep_alive if req.keep_alive is not None else DEFAULT_KEEP_ALIVE

        # Allowlist check against locally installed models (never trigger external pulls)
        try:
            installed = await fetch_installed_models(client)
        except httpx.TimeoutException as exc:
            logger.error("Model check timed out against local Ollama (%s).", type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Timed out while checking local models.",
            ) from exc
        except httpx.HTTPStatusError as exc:
            logger.error("Ollama /api/tags returned HTTP %s.", exc.response.status_code)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Local Ollama returned an error while listing models.",
            ) from exc
        except httpx.RequestError as exc:
            logger.error("Failed to reach local Ollama (%s).", type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Local Ollama service is unreachable.",
            ) from exc
        except ValueError as exc:
            logger.error("Malformed /api/tags response from Ollama: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Received malformed response from local Ollama.",
            ) from exc

        installed_names = {
            normalize_model_name(str(m.get("name", "")))
            for m in installed
            if m.get("name")
        }
        normalized_requested = normalize_model_name(model_name)
        if normalized_requested not in installed_names:
            logger.warning(
                "POST /v1/chat 404 | model=%s not in local allowlist (%d installed)",
                model_name,
                len(installed_names),
            )
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Requested model is not installed locally.",
            )

        messages: list[dict[str, str]] = []
        if req.system is not None:
            messages.append({"role": "system", "content": req.system})
        if req.messages is not None:
            messages.extend(m.model_dump() for m in req.messages)
        elif req.prompt is not None:
            messages.append({"role": "user", "content": req.prompt})

        options: dict[str, int | float] = {"temperature": req.temperature}
        if req.max_tokens is not None:
            options["num_predict"] = req.max_tokens

        ollama_payload = {
            "model": normalized_requested,
            "messages": messages,
            "stream": False,
            "keep_alive": keep_alive,
            "options": options,
        }

        start = time.perf_counter()
        try:
            data = await request_chat_completion(client, ollama_payload)
        except httpx.TimeoutException as exc:
            logger.error(
                "Inference timeout | model=%s | timeout=%.1fs",
                normalized_requested,
                REQUEST_TIMEOUT,
            )
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Request to local model timed out.",
            ) from exc
        except httpx.HTTPStatusError as exc:
            snippet = exc.response.text[:200].replace("\n", " ")
            logger.error(
                "Ollama /api/chat HTTP %s | model=%s | detail=%s",
                exc.response.status_code,
                normalized_requested,
                snippet,
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Local Ollama returned an error during inference.",
            ) from exc
        except httpx.RequestError as exc:
            logger.error("Failed to reach local Ollama (%s).", type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Local Ollama service is unreachable.",
            ) from exc
        except ValueError as exc:
            logger.error("Malformed /api/chat response | model=%s | err=%s", normalized_requested, exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Received malformed response from local Ollama.",
            ) from exc

        latency_ms = int((time.perf_counter() - start) * 1000)
        message = data.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            logger.error("Ollama chat response missing message.content | model=%s", normalized_requested)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Received incomplete response from local Ollama.",
            )

        reply = message["content"]
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)
        eval_duration_ns = int(data.get("eval_duration") or 0)
        tokens_per_sec = (
            round(completion_tokens / (eval_duration_ns / 1e9), 2)
            if eval_duration_ns > 0 and completion_tokens > 0
            else 0.0
        )

        logger.info(
            "POST /v1/chat 200 | model=%s | latency_ms=%d | prompt_tok=%d | completion_tok=%d | tok_s=%.2f",
            normalized_requested,
            latency_ms,
            prompt_tokens,
            completion_tokens,
            tokens_per_sec,
        )

        return ChatResponse(
            model=normalized_requested,
            reply=reply,
            metrics=ChatMetrics(
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                tokens_per_sec=tokens_per_sec,
            ),
        )
    finally:
        state.active_inferences -= 1
