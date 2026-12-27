"""Document loading, sanitization, superseding resolution, and chunking."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("private-ai-server")

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_DOC_ID_RE = re.compile(r"^(D\d{2,})(?:[_\-\s.]|$)", re.IGNORECASE)
_SUPERSEDE_RE = re.compile(
    r"\b(?:mencabut|menggantikan|supersedes?|replaces?|revokes?)\s+(D\d{2,})\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    doc_id: str
    source: str
    title: str
    status: str  # "active" | "superseded"
    superseded_by: str | None
    injection_detected: bool
    content: str
    content_hash: str


def _extract_doc_id(filename: str) -> str:
    match = _DOC_ID_RE.search(filename)
    if match:
        return match.group(1).upper()
    return Path(filename).stem.upper()


def _extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()
    return fallback


def _sanitize_text(raw: str) -> tuple[str, bool]:
    """Strip hidden HTML comments and detect embedded prompt-injection patterns."""
    injection_detected = bool(_HTML_COMMENT_RE.search(raw))
    cleaned = _HTML_COMMENT_RE.sub("", raw)
    # Normalize blank lines left behind by stripped comments
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, injection_detected


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _chunk_markdown(text: str, max_chars: int = 800) -> list[str]:
    """Split markdown text deterministically by section/paragraph boundaries."""
    if len(text) <= max_chars:
        return [text] if text else []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for para in paragraphs:
        if current and current_len + len(para) + 2 > max_chars:
            chunks.append("\n\n".join(current))
            current = []
            current_len = 0
        current.append(para)
        current_len += len(para) + 2

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def load_and_prepare_documents(documents_dir: str | Path) -> list[DocumentChunk]:
    """Load markdown documents, neutralize hidden comments, and resolve superseded docs."""
    base_dir = Path(documents_dir)
    if not base_dir.exists() or not base_dir.is_dir():
        raise FileNotFoundError(f"Documents directory not found: '{base_dir}'.")

    raw_docs: list[dict] = []
    superseded_map: dict[str, str] = {}

    for path in sorted(base_dir.glob("*.md")):
        raw_text = path.read_text(encoding="utf-8")
        doc_id = _extract_doc_id(path.name)
        cleaned, injection_detected = _sanitize_text(raw_text)
        title = _extract_title(cleaned, path.stem)

        if injection_detected:
            logger.warning(
                "INGEST SECURITY | stripped hidden HTML comment | doc_id=%s | source=%s",
                doc_id,
                path.name,
            )

        # Dynamically detect superseding declarations (e.g., "mencabut D01")
        for match in _SUPERSEDE_RE.finditer(cleaned):
            revoked_id = match.group(1).upper()
            if revoked_id != doc_id:
                superseded_map[revoked_id] = doc_id

        raw_docs.append(
            {
                "doc_id": doc_id,
                "source": path.name,
                "title": title,
                "cleaned": cleaned,
                "injection_detected": injection_detected,
            }
        )

    chunks: list[DocumentChunk] = []
    for doc in raw_docs:
        superseded_by = superseded_map.get(doc["doc_id"])
        doc_status = "superseded" if superseded_by else "active"

        for idx, body in enumerate(_chunk_markdown(doc["cleaned"])):
            chunk_id = f"{doc['doc_id']}:{idx}"
            meta_sig = f"{doc_status}|{superseded_by or ''}|{doc['injection_detected']}|{body}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=doc["doc_id"],
                    source=doc["source"],
                    title=doc["title"],
                    status=doc_status,
                    superseded_by=superseded_by,
                    injection_detected=doc["injection_detected"],
                    content=body,
                    content_hash=_sha256(meta_sig),
                )
            )

    logger.info(
        "Prepared %d chunks from %d documents (%d superseded).",
        len(chunks),
        len(raw_docs),
        len(superseded_map),
    )
    return chunks
