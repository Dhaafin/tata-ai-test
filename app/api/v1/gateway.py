"""Bagian 1: Private AI Gateway endpoints (local-only LLM proxy with API Key auth)."""

from fastapi import APIRouter

from app.api.v1.schemas import HealthResponse, LLMChatRequest
from app.core.config import settings
from app.core.security import RequireAPIKey
from app.rag.retriever import retriever
from app.services.ollama import ollama_client

router = APIRouter(tags=["1. Private AI Gateway"])


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Public health endpoint (no sensitive data exposed) for readiness checks."""
    ollama_ok = False
    model_names: list[str] = []
    try:
        models = await ollama_client.list_models()
        model_names = [m.get("name", "") for m in models]
        ollama_ok = True
    except Exception:
        ollama_ok = False

    docs = retriever.documents
    return HealthResponse(
        status="ok" if ollama_ok else "degraded",
        local_only=True,
        ollama_host=settings.OLLAMA_HOST,
        default_llm_model=settings.LLM_MODEL,
        embed_model=settings.EMBED_MODEL,
        ollama_reachable=ollama_ok,
        available_models=model_names,
        documents_loaded=len(docs),
        active_documents=sum(1 for d in docs if d.status == "aktif"),
        revoked_documents=sum(1 for d in docs if d.status == "dicabut"),
        blocked_injections_total=sum(len(d.blocked_injections) for d in docs),
    )


@router.post("/llm/chat")
async def llm_chat(
    body: LLMChatRequest,
    key_id: str = RequireAPIKey,
) -> dict:
    """Authenticated local LLM chat endpoint for internal office applications."""
    result = await ollama_client.chat(
        messages=[m.model_dump() for m in body.messages],
        model=body.model,
        temperature=body.temperature,
        num_ctx=body.num_ctx,
    )
    return {
        "client_key_id": key_id,
        "local_only": True,
        **result,
    }


@router.get("/llm/models")
async def llm_models(key_id: str = RequireAPIKey) -> dict:
    """List locally installed and currently loaded Ollama models (authenticated)."""
    installed = await ollama_client.list_models()
    running = await ollama_client.running_models()
    return {
        "client_key_id": key_id,
        "default_llm_model": settings.LLM_MODEL,
        "embed_model": settings.EMBED_MODEL,
        "installed": [
            {
                "name": m.get("name"),
                "size_mb": round((m.get("size") or 0) / (1024 * 1024), 1),
            }
            for m in installed
        ],
        "running": [
            {
                "name": m.get("name"),
                "size_vram_mb": round((m.get("size_vram") or 0) / (1024 * 1024), 1),
                "size_total_mb": round((m.get("size") or 0) / (1024 * 1024), 1),
            }
            for m in running
        ],
    }
