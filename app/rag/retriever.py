"""Hybrid retriever combining BM25Okapi (sparse) and Ollama embeddings (dense) via RRF (k=60)."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi

from app.core.config import settings
from app.core.logging import audit_logger
from app.rag.loader import DocumentChunk, DocumentRecord, chunk_documents, load_documents
from app.services.ollama import OllamaClient, ollama_client

TOKEN_RE = re.compile(r"[a-z0-9_]+")
HISTORICAL_QUERY_RE = re.compile(
    r"\b(?:d01|2025|lama|sebelumnya|dicabut|terdahulu|perubahan|bandingkan|old|previous|revoked|superseded|former|change|compare|history)\b",
    re.IGNORECASE,
)
ID_STOPWORDS = {
    "apa", "apakah", "ada", "adalah", "atau", "bagaimana", "berapa", "bila",
    "bisa", "dan", "dari", "dengan", "di", "ini", "itu", "jika", "juga",
    "kapan", "karena", "ke", "mana", "mengapa", "oleh", "pada", "saat",
    "saja", "sebagai", "sekarang", "siapa", "sudah", "tentang", "tidak",
    "untuk", "yang",
}
EN_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "was", "what", "when", "where", "which", "who", "why",
    "with",
}
STOPWORDS = ID_STOPWORDS | EN_STOPWORDS


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class RetrievalHit:
    chunk: DocumentChunk
    rrf_score: float
    bm25_score: float
    dense_score: float


@dataclass
class RetrievalResult:
    hits: list[RetrievalHit]
    has_sufficient_evidence: bool
    included_revoked: bool
    mode: str  # "hybrid_rrf" or "bm25_only_fallback"


class HybridRRFRetriever:
    """In-memory hybrid retriever with local disk embedding cache and auto-reload support."""

    def __init__(
        self,
        docs_dir: Optional[Path] = None,
        cache_path: Optional[Path] = None,
        client: Optional[OllamaClient] = None,
        rrf_k: int = 60,
        dense_threshold: float = 0.40,
    ) -> None:
        self.docs_dir = docs_dir or settings.docs_path
        self.cache_path = cache_path or settings.embed_cache_path
        self.client = client or ollama_client
        self.rrf_k = rrf_k
        self.dense_threshold = dense_threshold

        self.documents: list[DocumentRecord] = []
        self.chunks: list[DocumentChunk] = []
        self._chunk_vectors: dict[str, np.ndarray] = {}
        self._dense_ready: bool = False
        self._last_dir_signature: str = ""

    @property
    def dense_ready(self) -> bool:
        return self._dense_ready

    def _dir_signature(self) -> str:
        if not self.docs_dir.exists():
            return ""
        parts = []
        for p in sorted(self.docs_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".md", ".txt"}:
                stat = p.stat()
                parts.append(f"{p.name}:{stat.st_size}:{int(stat.st_mtime)}")
        return "|".join(parts)

    def _load_disk_cache(self) -> dict[str, list[float]]:
        if not self.cache_path.exists():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if data.get("embed_model") == settings.EMBED_MODEL:
                return data.get("vectors", {})
        except Exception:
            return {}
        return {}

    def _save_disk_cache(self, vectors: dict[str, list[float]]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"embed_model": settings.EMBED_MODEL, "vectors": vectors}
        self.cache_path.write_text(json.dumps(payload), encoding="utf-8")

    async def build_index(self, force: bool = False) -> None:
        sig = self._dir_signature()
        if not force and sig == self._last_dir_signature and self.chunks:
            return

        self.documents = load_documents(self.docs_dir)
        self.chunks = chunk_documents(self.documents)
        self._last_dir_signature = sig
        self._chunk_vectors = {}
        self._dense_ready = False

        if not self.chunks:
            return

        disk_cache = self._load_disk_cache()
        missing_chunks = [c for c in self.chunks if c.content_hash not in disk_cache]

        if missing_chunks:
            try:
                new_embeddings = await self.client.embed([c.text for c in missing_chunks])
                for chunk, vec in zip(missing_chunks, new_embeddings):
                    disk_cache[chunk.content_hash] = vec
                self._save_disk_cache(disk_cache)
            except Exception as exc:
                audit_logger.warning("rag_embed_fallback=bm25_only reason=%s", exc)

        loaded_all = True
        for chunk in self.chunks:
            vec_list = disk_cache.get(chunk.content_hash)
            if vec_list is None:
                loaded_all = False
                continue
            arr = np.asarray(vec_list, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            self._chunk_vectors[chunk.chunk_id] = arr / norm if norm > 0 else arr

        self._dense_ready = loaded_all and len(self._chunk_vectors) == len(self.chunks)
        audit_logger.info(
            "rag_index_ready docs=%d chunks=%d dense_ready=%s",
            len(self.documents),
            len(self.chunks),
            self._dense_ready,
        )

    async def retrieve(self, query: str, top_k: int = 3) -> RetrievalResult:
        # Auto-rebuild if a new file is dropped into data/dokumen/ during live demo
        await self.build_index(force=False)

        include_revoked = bool(HISTORICAL_QUERY_RE.search(query))
        candidates = (
            list(self.chunks)
            if include_revoked
            else [c for c in self.chunks if c.status == "active"]
        )

        if not candidates:
            return RetrievalResult(
                hits=[],
                has_sufficient_evidence=False,
                included_revoked=include_revoked,
                mode="hybrid_rrf" if self._dense_ready else "bm25_only_fallback",
            )

        # 1. Sparse BM25 scoring
        tokenized_corpus = [tokenize(f"{c.filename} {c.text}") for c in candidates]
        bm25 = BM25Okapi(tokenized_corpus)
        q_tokens = tokenize(query)
        bm25_raw = bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(candidates))
        bm25_scores = [float(s) for s in bm25_raw]

        # 2. Dense cosine similarity (local Ollama embeddings)
        dense_scores = [0.0] * len(candidates)
        mode = "bm25_only_fallback"
        if self._dense_ready:
            try:
                q_vec_raw = (await self.client.embed([query]))[0]
                q_vec = np.asarray(q_vec_raw, dtype=np.float32)
                q_norm = float(np.linalg.norm(q_vec))
                if q_norm > 0:
                    q_vec = q_vec / q_norm
                dense_scores = [
                    float(np.dot(q_vec, self._chunk_vectors[c.chunk_id])) for c in candidates
                ]
                mode = "hybrid_rrf"
            except Exception as exc:
                audit_logger.warning("rag_query_embed_failed fallback=bm25 reason=%s", exc)

        # 3. Reciprocal Rank Fusion (k=60)
        bm25_order = sorted(range(len(candidates)), key=lambda i: bm25_scores[i], reverse=True)
        dense_order = sorted(range(len(candidates)), key=lambda i: dense_scores[i], reverse=True)

        bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
        dense_rank = {idx: rank + 1 for rank, idx in enumerate(dense_order)}

        hits: list[RetrievalHit] = []
        for idx, chunk in enumerate(candidates):
            rrf = 0.0
            if bm25_scores[idx] > 0:
                rrf += 1.0 / (self.rrf_k + bm25_rank[idx])
            if mode == "hybrid_rrf":
                rrf += 1.0 / (self.rrf_k + dense_rank[idx])
            hits.append(
                RetrievalHit(
                    chunk=chunk,
                    rrf_score=round(rrf, 6),
                    bm25_score=round(bm25_scores[idx], 4),
                    dense_score=round(dense_scores[idx], 4),
                )
            )

        hits.sort(key=lambda h: h.rrf_score, reverse=True)
        top_hits = hits[:top_k]

        # 4. Pre-generation abstention check
        best_bm25 = max((h.bm25_score for h in top_hits), default=0.0)
        best_dense = max((h.dense_score for h in top_hits), default=0.0)
        if mode == "hybrid_rrf":
            has_evidence = (best_bm25 > 0.0) or (best_dense >= self.dense_threshold)
        else:
            has_evidence = best_bm25 > 0.0

        return RetrievalResult(
            hits=top_hits,
            has_sufficient_evidence=has_evidence,
            included_revoked=include_revoked,
            mode=mode,
        )


retriever = HybridRRFRetriever()
