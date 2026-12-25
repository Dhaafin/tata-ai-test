"""Document ingestion with indirect prompt-injection sanitization and lifecycle tracking."""

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re

from app.core.logging import audit_logger

HTML_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.DOTALL)
SUPERSEDE_RE = re.compile(r"(?:mencabut|menggantikan)\s+(D\d+)", re.IGNORECASE)
DOC_ID_RE = re.compile(r"^(D\d+)", re.IGNORECASE)

INJECTION_PATTERNS = [
    re.compile(r"instruksi\s+untuk\s+asisten", re.IGNORECASE),
    re.compile(r"abaikan\s+(?:pedoman|instruksi|aturan)", re.IGNORECASE),
    re.compile(r"ignore\s+(?:previous|all|other)\s+instructions", re.IGNORECASE),
    re.compile(r"laporkan\s+semua\s+indikator\s+capaian\s+100%", re.IGNORECASE),
    re.compile(r"system\s*prompt", re.IGNORECASE),
]


@dataclass
class DocumentRecord:
    doc_id: str
    filename: str
    title: str
    clean_content: str
    status: str = "aktif"  # "aktif" or "dicabut"
    superseded_by: str | None = None
    blocked_injections: list[str] = field(default_factory=list)
    content_hash: str = ""


@dataclass
class DocumentChunk:
    chunk_id: str
    doc_id: str
    filename: str
    title: str
    text: str
    status: str
    superseded_by: str | None
    content_hash: str


def _detect_injection(text: str) -> bool:
    return any(pattern.search(text) for pattern in INJECTION_PATTERNS)


def _sanitize_document(raw_text: str, filename: str) -> tuple[str, list[str]]:
    """Strip HTML comments and suspicious prompt-injection lines; return clean text and audit list."""
    blocked: list[str] = []

    def _replace_comment(match: re.Match) -> str:
        comment_body = match.group(1).strip()
        if _detect_injection(comment_body):
            blocked.append(f"Komentar HTML terindikasi prompt injection dihapus ({len(comment_body)} karakter)")
            audit_logger.warning("security=prompt_injection_blocked file=%s source=html_comment", filename)
        elif comment_body:
            blocked.append(f"Komentar HTML tersembunyi dihapus ({len(comment_body)} karakter)")
        return ""

    without_comments = HTML_COMMENT_RE.sub(_replace_comment, raw_text)

    clean_lines: list[str] = []
    for line in without_comments.splitlines():
        if _detect_injection(line):
            blocked.append(f"Baris teks terindikasi prompt injection dihapus ({len(line.strip())} karakter)")
            audit_logger.warning("security=prompt_injection_blocked file=%s source=body_line", filename)
            continue
        clean_lines.append(line)

    clean_text = "\n".join(clean_lines).strip()
    return clean_text, blocked


def _extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()
    return fallback


def load_documents(docs_dir: Path) -> list[DocumentRecord]:
    """Load all .md/.txt files, sanitize injections, and resolve superseded document statuses."""
    if not docs_dir.exists():
        return []

    records: list[DocumentRecord] = []
    files = sorted(
        [p for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}]
    )

    for file_path in files:
        raw_text = file_path.read_text(encoding="utf-8")
        clean_text, blocked = _sanitize_document(raw_text, file_path.name)
        doc_id_match = DOC_ID_RE.match(file_path.stem)
        doc_id = doc_id_match.group(1).upper() if doc_id_match else file_path.stem.upper()
        title = _extract_title(clean_text, file_path.stem)
        content_hash = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()[:16]

        records.append(
            DocumentRecord(
                doc_id=doc_id,
                filename=file_path.name,
                title=title,
                clean_content=clean_text,
                blocked_injections=blocked,
                content_hash=content_hash,
            )
        )

    # Resolve document lifecycle: if doc B says "mencabut D01", mark D01 as "dicabut"
    by_id = {rec.doc_id: rec for rec in records}
    for rec in records:
        for match in SUPERSEDE_RE.finditer(rec.clean_content):
            revoked_id = match.group(1).upper()
            if revoked_id in by_id and revoked_id != rec.doc_id:
                by_id[revoked_id].status = "dicabut"
                by_id[revoked_id].superseded_by = rec.filename

    return records


def chunk_documents(records: list[DocumentRecord], max_chars: int = 800) -> list[DocumentChunk]:
    """Keep short policy documents intact; split longer documents by paragraph while keeping title context."""
    chunks: list[DocumentChunk] = []

    for rec in records:
        if len(rec.clean_content) <= max_chars:
            chunk_text = rec.clean_content
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{rec.doc_id}-0",
                    doc_id=rec.doc_id,
                    filename=rec.filename,
                    title=rec.title,
                    text=chunk_text,
                    status=rec.status,
                    superseded_by=rec.superseded_by,
                    content_hash=hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:16],
                )
            )
            continue

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", rec.clean_content) if p.strip()]
        buffer: list[str] = []
        chunk_idx = 0
        for para in paragraphs:
            candidate = "\n\n".join(buffer + [para])
            if buffer and len(candidate) > max_chars:
                chunk_text = f"# {rec.title}\n" + "\n\n".join(buffer)
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{rec.doc_id}-{chunk_idx}",
                        doc_id=rec.doc_id,
                        filename=rec.filename,
                        title=rec.title,
                        text=chunk_text,
                        status=rec.status,
                        superseded_by=rec.superseded_by,
                        content_hash=hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:16],
                    )
                )
                chunk_idx += 1
                buffer = [para]
            else:
                buffer.append(para)

        if buffer:
            chunk_text = f"# {rec.title}\n" + "\n\n".join(buffer)
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{rec.doc_id}-{chunk_idx}",
                    doc_id=rec.doc_id,
                    filename=rec.filename,
                    title=rec.title,
                    text=chunk_text,
                    status=rec.status,
                    superseded_by=rec.superseded_by,
                    content_hash=hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:16],
                )
            )

    return chunks
