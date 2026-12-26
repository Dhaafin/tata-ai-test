"""Part 2a: Grounded Document Assistant endpoints (Hybrid RRF RAG + Guardrails)."""

from fastapi import APIRouter

from app.api.v1.schemas import AskRequest
from app.core.security import RequireAPIKey
from app.rag.assistant import assistant
from app.rag.retriever import retriever

router = APIRouter(
    prefix="/assistant",
    tags=["2. Document Assistant (RAG)"],
    dependencies=[RequireAPIKey],
)


@router.post("/ask")
async def ask_document_assistant(body: AskRequest) -> dict:
    """Answer questions strictly from the local documents folder with citations and abstention."""
    return await assistant.ask(
        question=body.question,
        top_k=body.top_k,
        model=body.model,
    )


@router.get("/documents")
async def list_documents() -> dict:
    """Inspect loaded documents, their lifecycle status (active/revoked), and blocked prompt injections."""
    await retriever.build_index(force=False)
    return {
        "retrieval_mode": "hybrid_rrf" if retriever.dense_ready else "bm25_only_fallback",
        "documents": [
            {
                "doc_id": d.doc_id,
                "filename": d.filename,
                "title": d.title,
                "status": d.status,
                "superseded_by": d.superseded_by,
                "blocked_injections": d.blocked_injections,
                "char_length": len(d.clean_content),
            }
            for d in retriever.documents
        ],
    }


@router.post("/reload")
async def reload_documents() -> dict:
    """Force re-indexing of data/dokumen (useful when adding new documents live during demo)."""
    await retriever.build_index(force=True)
    return {
        "reloaded": True,
        "documents_loaded": len(retriever.documents),
        "chunks_indexed": len(retriever.chunks),
        "dense_ready": retriever.dense_ready,
    }
