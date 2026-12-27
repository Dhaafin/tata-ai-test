"""RAG document assistant endpoints (/v1/ingest and /v1/ask)."""

from __future__ import annotations

import logging

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import RAG_TOP_K
from app.core.ollama import get_client
from app.services.rag import answer_question, ingest_documents
from app.services.vector_store import SQLiteHybridStore

logger = logging.getLogger("private-ai-server")
router = APIRouter(prefix="/v1", tags=["rag"])


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=RAG_TOP_K, ge=1, le=10)


class SourceItem(BaseModel):
    doc_id: str
    source: str
    status: str
    superseded_by: str | None
    dense_score: float
    bm25_score: float
    rrf_score: float


class AskMetrics(BaseModel):
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    tokens_per_sec: float


class AskResponse(BaseModel):
    answer: str
    abstained: bool
    model: str
    sources: list[SourceItem]
    metrics: AskMetrics


class IngestResponse(BaseModel):
    total_chunks: int
    embedded: int
    skipped_unchanged: int
    deleted_stale: int


def _get_store(request: Request) -> SQLiteHybridStore:
    store = getattr(request.app.state, "rag_store", None)
    if store is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG store is not initialized.",
        )
    return store


@router.post(
    "/ingest",
    response_model=IngestResponse,
    responses={
        401: {"description": "Missing or invalid API key."},
        502: {"description": "Ollama returned an error or malformed response."},
        503: {"description": "Local Ollama service or documents directory unavailable."},
    },
)
async def ingest(
    request: Request,
    client: httpx.AsyncClient = Depends(get_client),
) -> IngestResponse:
    """Index markdown documents into the local SQLite hybrid store (idempotent)."""
    store = _get_store(request)
    try:
        stats = await ingest_documents(client, store)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Local Ollama service is unreachable.",
        ) from exc
    except (httpx.HTTPStatusError, ValueError) as exc:
        logger.error("RAG ingest failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to generate embeddings from local Ollama.",
        ) from exc
    return IngestResponse(**stats)


@router.post(
    "/ask",
    response_model=AskResponse,
    responses={
        401: {"description": "Missing or invalid API key."},
        429: {"description": "Server is busy processing concurrent requests."},
        502: {"description": "Ollama returned an error or malformed response."},
        503: {"description": "Local Ollama service is unreachable."},
        504: {"description": "Request to local model timed out."},
    },
)
async def ask(
    req: AskRequest,
    request: Request,
    client: httpx.AsyncClient = Depends(get_client),
) -> AskResponse:
    """Answer a question grounded strictly in indexed documents."""
    state = request.app.state
    if state.active_inferences >= state.max_concurrent:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Server is busy processing other requests. Please try again shortly.",
            headers={"Retry-After": "1"},
        )

    store = _get_store(request)
    state.active_inferences += 1
    try:
        result = await answer_question(client, store, req.question, top_k=req.top_k)
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Request to local model timed out.",
        ) from exc
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Local Ollama service is unreachable.",
        ) from exc
    except (httpx.HTTPStatusError, ValueError, FileNotFoundError) as exc:
        logger.error("RAG ask failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to answer question using local RAG pipeline.",
        ) from exc
    finally:
        state.active_inferences -= 1

    return AskResponse(**result)
