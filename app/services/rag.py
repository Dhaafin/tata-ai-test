"""RAG orchestration service: idempotent ingest, hybrid retrieval, grounded generation."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import httpx

from app.core.config import (
    DEFAULT_KEEP_ALIVE,
    DEFAULT_MODEL,
    DOCUMENTS_DIR,
    EMBED_MODEL,
    RAG_DB_PATH,
    RAG_PROMPT_PATH,
    RAG_TOP_K,
)
from app.core.ollama import request_chat_completion, request_embeddings
from app.services.documents import load_and_prepare_documents
from app.services.vector_store import RetrievedChunk, SQLiteHybridStore

logger = logging.getLogger("private-ai-server")


def _load_system_prompt(path: str | Path = RAG_PROMPT_PATH) -> str:
    prompt_file = Path(path)
    if not prompt_file.exists():
        raise FileNotFoundError(f"RAG system prompt file not found: '{prompt_file}'.")
    return prompt_file.read_text(encoding="utf-8").strip()


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for c in chunks:
        superseded_attr = f' superseded_by="{c.superseded_by}"' if c.superseded_by else ""
        blocks.append(
            f'<context id="{c.doc_id}" source="{c.source}" status="{c.status}"{superseded_attr}>\n'
            f"{c.content}\n"
            f"</context>"
        )
    return "\n\n".join(blocks)


def _is_relevant(chunks: list[RetrievedChunk], min_dense: float = 0.25) -> bool:
    if not chunks:
        return False
    best = chunks[0]
    return best.dense_score >= min_dense or best.bm25_score > 0.0


async def ingest_documents(
    client: httpx.AsyncClient,
    store: SQLiteHybridStore,
    documents_dir: str = DOCUMENTS_DIR,
    embed_model: str = EMBED_MODEL,
) -> dict[str, int]:
    """Load, sanitize, embed changed chunks only, and sync SQLite hybrid store."""
    all_chunks = load_and_prepare_documents(documents_dir)
    existing = store.existing_hashes()
    to_embed = [c for c in all_chunks if existing.get(c.chunk_id) != c.content_hash]

    embedded_pairs = []
    if to_embed:
        vectors = await request_embeddings(client, embed_model, [c.content for c in to_embed])
        embedded_pairs = list(zip(to_embed, vectors))

    return store.sync_with_embeddings(all_chunks, embedded_pairs)


async def answer_question(
    client: httpx.AsyncClient,
    store: SQLiteHybridStore,
    question: str,
    *,
    top_k: int = RAG_TOP_K,
    model: str = DEFAULT_MODEL,
    embed_model: str = EMBED_MODEL,
) -> dict:
    """Retrieve relevant sanitized context via Hybrid RRF and generate a cited answer."""
    start = time.perf_counter()

    # Auto-index on first query if the store is empty
    if store.count() == 0:
        await ingest_documents(client, store, DOCUMENTS_DIR, embed_model)

    query_embedding = (await request_embeddings(client, embed_model, [question]))[0]
    retrieved = store.hybrid_search(question, query_embedding, top_k=top_k)

    if not _is_relevant(retrieved):
        latency_ms = int((time.perf_counter() - start) * 1000)
        return {
            "answer": "Saya tidak menemukan dasar informasi tersebut di dokumen yang tersedia.",
            "abstained": True,
            "model": model,
            "sources": [],
            "metrics": {
                "latency_ms": latency_ms,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "tokens_per_sec": 0.0,
            },
        }

    system_prompt = _load_system_prompt()
    context_xml = _format_context(retrieved)
    user_message = (
        f"Available document context:\n\n{context_xml}\n\n"
        f"Question: {question}"
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "stream": False,
        "keep_alive": DEFAULT_KEEP_ALIVE,
        "options": {"temperature": 0.0},
    }

    data = await request_chat_completion(client, payload)
    latency_ms = int((time.perf_counter() - start) * 1000)

    reply = data.get("message", {}).get("content", "").strip()
    prompt_tokens = int(data.get("prompt_eval_count") or 0)
    completion_tokens = int(data.get("eval_count") or 0)
    eval_duration_ns = int(data.get("eval_duration") or 0)
    tokens_per_sec = (
        round(completion_tokens / (eval_duration_ns / 1e9), 2)
        if eval_duration_ns > 0 and completion_tokens > 0
        else 0.0
    )

    sources = [
        {
            "doc_id": c.doc_id,
            "source": c.source,
            "status": c.status,
            "superseded_by": c.superseded_by,
            "dense_score": c.dense_score,
            "bm25_score": c.bm25_score,
            "rrf_score": c.rrf_score,
        }
        for c in retrieved
    ]

    logger.info(
        "RAG /v1/ask 200 | model=%s | sources=%s | latency_ms=%d | tok_s=%.2f",
        model,
        [c.doc_id for c in retrieved],
        latency_ms,
        tokens_per_sec,
    )

    return {
        "answer": reply,
        "abstained": False,
        "model": model,
        "sources": sources,
        "metrics": {
            "latency_ms": latency_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tokens_per_sec": tokens_per_sec,
        },
    }
