"""Grounded document assistant with nonce-wrapped context, abstention, and citation verification."""

import secrets
from typing import Any, Optional

from app.rag.guardrails import ABSTENTION_ANSWER, build_system_prompt
from app.rag.retriever import HybridRRFRetriever, RetrievalHit, retriever
from app.services.ollama import OllamaClient, ollama_client


def _format_context(hits: list[RetrievalHit], nonce: str) -> str:
    blocks = []
    for hit in hits:
        chunk = hit.chunk
        status_note = (
            f"STATUS: REVOKED by {chunk.superseded_by} (NOT ACTIVE)"
            if chunk.status == "revoked"
            else "STATUS: ACTIVE"
        )
        blocks.append(
            f"[Source: {chunk.filename} | {status_note}]\n{chunk.text}"
        )
    joined = "\n\n---\n\n".join(blocks)
    return f'<retrieved_documents nonce="{nonce}">\n{joined}\n</retrieved_documents>'


class DocumentAssistant:
    def __init__(
        self,
        rag_retriever: Optional[HybridRRFRetriever] = None,
        client: Optional[OllamaClient] = None,
    ) -> None:
        self.retriever = rag_retriever or retriever
        self.client = client or ollama_client

    async def ask(
        self,
        question: str,
        top_k: int = 3,
        model: Optional[str] = None,
    ) -> dict[str, Any]:
        retrieval = await self.retriever.retrieve(question, top_k=top_k)
        retrieved_chunks = [
            {
                "filename": h.chunk.filename,
                "status": h.chunk.status,
                "rrf_score": h.rrf_score,
                "bm25_score": h.bm25_score,
                "dense_score": h.dense_score,
            }
            for h in retrieval.hits
        ]

        if not retrieval.has_sufficient_evidence or not retrieval.hits:
            return {
                "question": question,
                "answer": ABSTENTION_ANSWER,
                "sources": [],
                "abstained": True,
                "retrieval_mode": retrieval.mode,
                "retrieved_chunks": retrieved_chunks,
                "metrics": {
                    "latency_ms": 0.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "tokens_per_sec": 0.0,
                },
            }

        nonce = secrets.token_hex(6)
        system_prompt = build_system_prompt(nonce)
        context_block = _format_context(retrieval.hits, nonce)

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"{context_block}\n\nQuestion: {question}",
            },
        ]

        llm_result = await self.client.chat(messages=messages, model=model, temperature=0.0)
        answer = llm_result["content"]

        # Detect model-side abstention (Indonesian + English)
        answer_lower = answer.lower()
        abstained = any(
            phrase in answer_lower
            for phrase in ("tidak tahu", "tidak ditemukan", "i do not know", "i don't know", "not found")
        )

        # Verify citations against actually retrieved files
        retrieved_filenames = []
        for h in retrieval.hits:
            if h.chunk.filename not in retrieved_filenames:
                retrieved_filenames.append(h.chunk.filename)

        cited = [fn for fn in retrieved_filenames if fn.lower() in answer.lower() or fn.split("_")[0].lower() in answer.lower()]
        if abstained:
            sources = []
        elif cited:
            sources = cited
        else:
            # Ensure traceability if small model omitted explicit bracket filename
            sources = [retrieval.hits[0].chunk.filename]
            answer = f"{answer}\n\n(Source: {', '.join(sources)})"

        return {
            "question": question,
            "answer": answer,
            "model": llm_result["model"],
            "sources": sources,
            "abstained": abstained,
            "retrieval_mode": retrieval.mode,
            "retrieved_chunks": retrieved_chunks,
            "metrics": llm_result["metrics"],
        }


assistant = DocumentAssistant()
