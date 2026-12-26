"""Async HTTP client for local Ollama server with latency & throughput metrics."""

import time
from typing import Any, Optional

import httpx
from fastapi import HTTPException, status

from app.core.config import settings


class OllamaClient:
    """Thin async wrapper around Ollama REST API strictly bound to local host."""

    def __init__(self, base_url: Optional[str] = None, timeout: Optional[float] = None) -> None:
        self.base_url = (base_url or settings.OLLAMA_HOST).rstrip("/")
        self.timeout = timeout or settings.OLLAMA_TIMEOUT_SECONDS

    async def chat(
        self,
        messages: list[dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        num_ctx: Optional[int] = None,
    ) -> dict[str, Any]:
        target_model = model or settings.LLM_MODEL
        payload = {
            "model": target_model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": settings.LLM_TEMPERATURE if temperature is None else temperature,
                "num_ctx": num_ctx or settings.LLM_NUM_CTX,
            },
        }

        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.ConnectError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Local Ollama is unreachable at {self.base_url}. Ensure the Ollama service is running.",
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Ollama returned HTTP error {exc.response.status_code}: {exc.response.text}",
            ) from exc
        except httpx.RequestError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Failed to contact local Ollama: {exc}",
            ) from exc

        wall_ms = (time.perf_counter() - start) * 1000.0
        eval_count = int(data.get("eval_count") or 0)
        eval_duration_ns = int(data.get("eval_duration") or 0)
        prompt_eval_count = int(data.get("prompt_eval_count") or 0)
        tokens_per_sec = (
            eval_count / (eval_duration_ns / 1e9) if eval_duration_ns > 0 and eval_count > 0 else 0.0
        )

        content = (data.get("message") or {}).get("content", "").strip()
        return {
            "model": data.get("model", target_model),
            "content": content,
            "metrics": {
                "latency_ms": round(wall_ms, 1),
                "prompt_tokens": prompt_eval_count,
                "completion_tokens": eval_count,
                "tokens_per_sec": round(tokens_per_sec, 2),
            },
        }

    async def embed(self, texts: list[str], model: Optional[str] = None) -> list[list[float]]:
        """Generate dense vector embeddings via local Ollama /api/embed."""
        target_model = model or settings.EMBED_MODEL
        payload = {"model": target_model, "input": texts}
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(f"{self.base_url}/api/embed", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.RequestError as exc:
            raise RuntimeError(f"Failed to generate embeddings via local Ollama ({self.base_url}): {exc}") from exc
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Ollama /api/embed HTTP error {exc.response.status_code}: {exc.response.text}"
            ) from exc

        embeddings = data.get("embeddings")
        if not embeddings or len(embeddings) != len(texts):
            raise RuntimeError("Incomplete embedding response from Ollama.")
        return embeddings

    async def list_models(self) -> list[dict[str, Any]]:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            return resp.json().get("models", [])

    async def running_models(self) -> list[dict[str, Any]]:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{self.base_url}/api/ps")
            resp.raise_for_status()
            return resp.json().get("models", [])


ollama_client = OllamaClient()
