"""Persistent SQLite hybrid vector + BM25 store with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import logging
import math
import re
import sqlite3
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from app.services.documents import DocumentChunk

logger = logging.getLogger("private-ai-server")

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_RRF_K = 60


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    source: str
    title: str
    status: str
    superseded_by: str | None
    content: str
    dense_score: float
    bm25_score: float
    rrf_score: float


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _pack_vector(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def _unpack_vector(blob: bytes) -> list[float]:
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _bm25_scores(query_tokens: list[str], docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    n_docs = len(docs_tokens)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    avgdl = sum(len(d) for d in docs_tokens) / n_docs
    df: Counter[str] = Counter()
    for tokens in docs_tokens:
        for tok in set(tokens):
            df[tok] += 1

    scores: list[float] = []
    for tokens in docs_tokens:
        dl = len(tokens)
        tf = Counter(tokens)
        score = 0.0
        for q in query_tokens:
            if q not in tf:
                continue
            idf = math.log((n_docs - df[q] + 0.5) / (df[q] + 0.5) + 1.0)
            freq = tf[q]
            denom = freq + k1 * (1.0 - b + b * (dl / avgdl)) if avgdl > 0 else freq + k1
            score += idf * ((freq * (k1 + 1.0)) / denom)
        scores.append(score)
    return scores


class SQLiteHybridStore:
    """Lightweight SQLite store supporting idempotent upserts and Hybrid RRF search."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    superseded_by TEXT,
                    injection_detected INTEGER NOT NULL DEFAULT 0,
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    embedding BLOB NOT NULL
                )
                """
            )
            conn.commit()

    def existing_hashes(self) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT chunk_id, content_hash FROM chunks").fetchall()
        return {row["chunk_id"]: row["content_hash"] for row in rows}

    def sync_with_embeddings(
        self,
        all_chunks: list[DocumentChunk],
        embedded_chunks: list[tuple[DocumentChunk, list[float]]],
    ) -> dict[str, int]:
        """Delete stale chunks and upsert newly embedded chunks inside one transaction."""
        current_ids = {c.chunk_id for c in all_chunks}
        existing_ids = set(self.existing_hashes().keys())
        stale_ids = existing_ids - current_ids

        with self._connect() as conn:
            if stale_ids:
                conn.executemany(
                    "DELETE FROM chunks WHERE chunk_id = ?",
                    [(cid,) for cid in stale_ids],
                )
            for chunk, vector in embedded_chunks:
                conn.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, doc_id, source, title, status,
                        superseded_by, injection_detected, content,
                        content_hash, embedding
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(chunk_id) DO UPDATE SET
                        doc_id = excluded.doc_id,
                        source = excluded.source,
                        title = excluded.title,
                        status = excluded.status,
                        superseded_by = excluded.superseded_by,
                        injection_detected = excluded.injection_detected,
                        content = excluded.content,
                        content_hash = excluded.content_hash,
                        embedding = excluded.embedding
                    """,
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.source,
                        chunk.title,
                        chunk.status,
                        chunk.superseded_by,
                        int(chunk.injection_detected),
                        chunk.content,
                        chunk.content_hash,
                        _pack_vector(vector),
                    ),
                )
            conn.commit()

        stats = {
            "total_chunks": len(all_chunks),
            "embedded": len(embedded_chunks),
            "skipped_unchanged": len(all_chunks) - len(embedded_chunks),
            "deleted_stale": len(stale_ids),
        }
        logger.info("SQLite RAG store synced | %s", stats)
        return stats

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def hybrid_search(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 4,
        include_superseded: bool = True,
    ) -> list[RetrievedChunk]:
        """Rank chunks using Dense Cosine + BM25 fused via Reciprocal Rank Fusion (RRF)."""
        with self._connect() as conn:
            if include_superseded:
                rows = conn.execute("SELECT * FROM chunks").fetchall()
            else:
                rows = conn.execute("SELECT * FROM chunks WHERE status = 'active'").fetchall()

        if not rows:
            return []

        query_tokens = _tokenize(query)
        docs_tokens = [_tokenize(f"{r['doc_id']} {r['title']} {r['content']}") for r in rows]

        bm25_list = _bm25_scores(query_tokens, docs_tokens)
        dense_list = [_cosine_similarity(query_embedding, _unpack_vector(r["embedding"])) for r in rows]

        # Convert raw scores to ranks (1-indexed)
        dense_order = sorted(range(len(rows)), key=lambda i: dense_list[i], reverse=True)
        bm25_order = sorted(range(len(rows)), key=lambda i: bm25_list[i], reverse=True)

        dense_ranks = {idx: rank + 1 for rank, idx in enumerate(dense_order)}
        bm25_ranks = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}

        results: list[RetrievedChunk] = []
        for i, r in enumerate(rows):
            rrf = (1.0 / (_RRF_K + dense_ranks[i])) + (1.0 / (_RRF_K + bm25_ranks[i]))
            # Lightly prioritize active policy documents over superseded ones
            if r["status"] == "active":
                rrf *= 1.15
            results.append(
                RetrievedChunk(
                    chunk_id=r["chunk_id"],
                    doc_id=r["doc_id"],
                    source=r["source"],
                    title=r["title"],
                    status=r["status"],
                    superseded_by=r["superseded_by"],
                    content=r["content"],
                    dense_score=round(dense_list[i], 4),
                    bm25_score=round(bm25_list[i], 4),
                    rrf_score=round(rrf, 6),
                )
            )

        results.sort(key=lambda c: c.rrf_score, reverse=True)
        return results[:top_k]
