"""Document extraction, cleaning, recursive chunking, embedding, and indexing."""

from __future__ import annotations

import hashlib
import io
import logging
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from .config import Settings, get_settings
from .embeddings import embed_docs as default_embed_docs
from .opensearch_store import OpenSearchStore

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}
MIN_CHUNK_CHARS = 80
OCR_MIN_PAGE_CHARS = 20
HEADER_FOOTER_THRESHOLD = 0.6
HEADER_FOOTER_EDGE_LINES = 2
EMBED_BATCH_SIZE = 32
BULK_BATCH_SIZE = 200

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-[ \t]*\n[ \t]*([a-z])")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_MD_HEADING_RE = re.compile(r"(?m)^#{1,6}\s+")


class IngestionError(RuntimeError):
    """Raised when a file cannot be validated or extracted."""


@dataclass
class PageText:
    page: int
    text: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    page: int
    chunk_index: int
    text: str


@dataclass
class IngestionResult:
    doc_id: str
    filename: str
    status: str  # "indexed" | "duplicate" | "empty"
    chunks_created: int = 0
    pages: int = 0
    warnings: list[str] = field(default_factory=list)


def compute_doc_id(data: bytes) -> str:
    """Return the SHA-256 hex digest of raw file bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_chunk_id(doc_id: str, page: int, chunk_index: int, text: str) -> str:
    """Return deterministic SHA-256 chunk ID."""
    payload = f"{doc_id}:{page}:{chunk_index}:{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sanitize_filename(filename: str) -> str:
    """Strip directory components so uploads cannot escape DATA_DIR."""
    name = Path(filename).name.strip()
    if not name or name in {".", ".."}:
        raise IngestionError("Invalid filename.")
    return name


def validate_upload(filename: str, data: bytes, max_upload_bytes: int) -> str:
    """Validate file extension and size; return sanitized filename."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        supported = ", ".join(sorted(e.lstrip(".").upper() for e in ALLOWED_EXTENSIONS))
        raise IngestionError(
            f"Unsupported file type '{ext or 'none'}'. Upload one of: {supported}."
        )
    if len(data) == 0:
        raise IngestionError(f"'{safe_name}' is empty.")
    if len(data) > max_upload_bytes:
        limit_mb = max_upload_bytes / (1024 * 1024)
        raise IngestionError(
            f"'{safe_name}' exceeds the {limit_mb:.0f} MB upload limit."
        )
    return safe_name


def save_original(data_dir: Path, doc_id: str, filename: str, data: bytes) -> Path:
    """Persist the original uploaded file under DATA_DIR/<doc_id>/<filename>."""
    target_dir = Path(data_dir) / doc_id
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / filename
    target_path.write_bytes(data)
    return target_path


def _ocr_available() -> bool:
    if shutil.which("tesseract") is None:
        return False
    try:
        import pdf2image  # noqa: F401
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return True


def _ocr_pdf_page(data: bytes, page_num: int) -> str:
    from pdf2image import convert_from_bytes
    import pytesseract

    images = convert_from_bytes(
        data,
        dpi=300,
        first_page=page_num,
        last_page=page_num,
    )
    if not images:
        return ""
    return pytesseract.image_to_string(images[0]) or ""


def _extract_pdf(data: bytes, filename: str) -> tuple[list[PageText], list[str]]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception as exc:
                raise IngestionError(
                    f"'{filename}' is encrypted and cannot be read."
                ) from exc
            if decrypted == 0:
                raise IngestionError(
                    f"'{filename}' is password-protected and cannot be read."
                )
    except IngestionError:
        raise
    except (PdfReadError, Exception) as exc:
        raise IngestionError(
            f"Could not read PDF '{filename}': it may be corrupt."
        ) from exc

    pages: list[PageText] = []
    warnings: list[str] = []
    skipped_pages: list[int] = []
    ocr_ready: Optional[bool] = None

    for idx, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:
            logger.warning("Failed extracting page %d of %s: %s", idx, filename, exc)
            warnings.append(f"Skipped page {idx}: text extraction failed.")
            continue

        if len(text.strip()) < OCR_MIN_PAGE_CHARS:
            if ocr_ready is None:
                ocr_ready = _ocr_available()
            if ocr_ready:
                try:
                    ocr_text = _ocr_pdf_page(data, idx)
                    if ocr_text.strip():
                        text = ocr_text
                except Exception as exc:
                    logger.warning("OCR failed on page %d of %s: %s", idx, filename, exc)
                    warnings.append(f"OCR failed on page {idx}; kept extracted text.")
            else:
                skipped_pages.append(idx)

        pages.append(PageText(page=idx, text=text))

    if skipped_pages:
        page_list = ", ".join(str(p) for p in skipped_pages)
        warnings.append(
            f"Low-text/scanned page(s) {page_list} skipped for OCR "
            "(install Tesseract to enable OCR)."
        )

    return pages, warnings


def _split_markdown_sections(text: str) -> list[str]:
    """Split text on markdown headings, preserving headings with their sections."""
    matches = list(_MD_HEADING_RE.finditer(text))
    if not matches:
        return [text]
    sections: list[str] = []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(preamble)
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section = text[start:end].strip()
        if section:
            sections.append(section)
    return sections or [text]


def _extract_text_or_md(data: bytes) -> list[PageText]:
    raw = data.decode("utf-8", errors="replace")
    sections = _split_markdown_sections(raw)
    return [PageText(page=1, text=section) for section in sections]


def _extract_docx(data: bytes, filename: str) -> list[PageText]:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        doc = Document(io.BytesIO(data))
    except Exception as exc:
        raise IngestionError(
            f"Could not read DOCX '{filename}': it may be corrupt."
        ) from exc

    blocks: list[str] = []
    for item in doc.iter_inner_content():
        if isinstance(item, Paragraph):
            text = item.text.strip() if item.text else ""
            if text:
                blocks.append(text)
        elif isinstance(item, Table):
            table_lines: list[str] = []
            for row in item.rows:
                seen_tc = set()
                cells: list[str] = []
                for cell in row.cells:
                    tc_id = id(cell._tc)
                    if tc_id in seen_tc:
                        continue
                    seen_tc.add(tc_id)
                    cell_text = " ".join(
                        p.text.strip() for p in cell.paragraphs if p.text and p.text.strip()
                    )
                    cells.append(cell_text)
                if any(cells):
                    table_lines.append(" | ".join(cells))
            if table_lines:
                blocks.append("\n".join(table_lines))

    joined = "\n\n".join(blocks)
    return [PageText(page=1, text=joined)] if joined else []


def extract_pages(filename: str, data: bytes) -> tuple[list[PageText], list[str]]:
    """Extract page-numbered text according to file extension."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _extract_pdf(data, filename)
    if ext in {".txt", ".md"}:
        return _extract_text_or_md(data), []
    if ext == ".docx":
        return _extract_docx(data, filename), []
    raise IngestionError(f"Unsupported file type '{ext}'.")


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHAR_RE.sub("", text)
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    cleaned_lines = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(cleaned_lines)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def clean_pages(pages: list[PageText]) -> list[PageText]:
    """Remove control chars, collapse blank lines, and strip repeated headers/footers."""
    normalized = [
        PageText(page=p.page, text=p.text.replace("\r\n", "\n").replace("\r", "\n"))
        for p in pages
    ]

    # Detect repeated header/footer lines only across distinct physical pages.
    distinct_pages = {p.page for p in normalized}
    repeated_lines: set[str] = set()
    if len(distinct_pages) >= 2:
        line_counts: Counter[str] = Counter()
        for p in normalized:
            non_empty = [ln.strip() for ln in p.text.split("\n") if ln.strip()]
            edge_lines = set(
                non_empty[:HEADER_FOOTER_EDGE_LINES]
                + non_empty[-HEADER_FOOTER_EDGE_LINES:]
            )
            for line in edge_lines:
                line_counts[line] += 1
        cutoff = len(distinct_pages) * HEADER_FOOTER_THRESHOLD
        repeated_lines = {ln for ln, count in line_counts.items() if count > cutoff}

    cleaned: list[PageText] = []
    for p in normalized:
        if repeated_lines:
            lines = p.text.split("\n")
            filtered = [ln for ln in lines if ln.strip() not in repeated_lines]
            text = "\n".join(filtered)
        else:
            text = p.text
        text = _clean_text(text)
        if text:
            cleaned.append(PageText(page=p.page, text=text))
    return cleaned


def _split_atomic(text: str, chunk_size: int) -> list[str]:
    """Split text into pieces <= chunk_size without breaking mid-word.

    Prefers paragraph boundaries, then sentence boundaries, then word boundaries.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if len(paragraphs) > 1:
        pieces: list[str] = []
        for para in paragraphs:
            pieces.extend(_split_atomic(para, chunk_size))
        return pieces

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) > 1:
        pieces = []
        for sent in sentences:
            pieces.extend(_split_words(sent, chunk_size))
        return pieces

    return _split_words(text, chunk_size)


def _split_words(text: str, chunk_size: int) -> list[str]:
    """Pack words into segments up to chunk_size without ever splitting mid-word."""
    if len(text) <= chunk_size:
        return [text]
    words = text.split()
    segments: list[str] = []
    current = ""
    for word in words:
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= chunk_size:
            current = f"{current} {word}"
        else:
            segments.append(current)
            current = word
    if current:
        segments.append(current)
    return segments


def _overlap_tail(text: str, overlap_chars: int) -> str:
    """Return the trailing suffix up to overlap_chars aligned on a word boundary."""
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text
    candidate = text[-overlap_chars:]
    space_idx = candidate.find(" ")
    if space_idx != -1 and space_idx < len(candidate) - 1:
        # If the char immediately before candidate is whitespace, keep candidate whole.
        if text[-overlap_chars - 1].isspace():
            return candidate.strip()
        return candidate[space_idx + 1 :].strip()
    # Check if we landed cleanly at a word boundary
    if text[-overlap_chars - 1].isspace():
        return candidate.strip()
    return ""


def chunk_text(
    text: str,
    chunk_size: int = 1400,
    overlap: int = 200,
) -> list[str]:
    """Recursively split a single page/section into overlapping chunks.

    Prefers paragraph -> sentence -> word boundaries and never splits mid-word.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    effective_overlap = min(max(overlap, 0), max(chunk_size - 1, 0))
    pieces = _split_atomic(text, chunk_size)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if not current:
            current = piece
            continue
        sep = "\n\n" if ("\n" in piece or "\n" in current) else " "
        if len(current) + len(sep) + len(piece) <= chunk_size:
            current = f"{current}{sep}{piece}"
        else:
            chunks.append(current)
            tail = _overlap_tail(current, effective_overlap)
            if tail and len(tail) + 1 + len(piece) <= chunk_size:
                current = f"{tail} {piece}"
            else:
                current = piece
    if current:
        chunks.append(current)

    return chunks


def chunk_pages(
    pages: list[PageText],
    doc_id: str,
    filename: str,
    chunk_size: int = 1400,
    overlap: int = 200,
    min_chunk_chars: int = MIN_CHUNK_CHARS,
) -> list[Chunk]:
    """Chunk each page independently so chunks never cross page boundaries."""
    raw_chunks: list[tuple[int, str]] = []
    for page in pages:
        for text in chunk_text(page.text, chunk_size=chunk_size, overlap=overlap):
            stripped = text.strip()
            if stripped:
                raw_chunks.append((page.page, stripped))

    if not raw_chunks:
        return []

    chosen: list[tuple[int, str]] = []
    for page_num, text in raw_chunks:
        if len(text) >= min_chunk_chars:
            chosen.append((page_num, text))
            continue
        if not chosen:
            continue
        prev_page, prev_text = chosen[-1]
        combined = f"{prev_text}\n\n{text}"
        if prev_page == page_num and len(combined) <= chunk_size:
            chosen[-1] = (prev_page, combined)
    if not chosen:
        chosen = raw_chunks

    chunks: list[Chunk] = []
    for idx, (page_num, text) in enumerate(chosen):
        chunks.append(
            Chunk(
                chunk_id=compute_chunk_id(doc_id, page_num, idx, text),
                doc_id=doc_id,
                filename=filename,
                page=page_num,
                chunk_index=idx,
                text=text,
            )
        )
    return chunks


def ingest_bytes(
    filename: str,
    data: bytes,
    store: OpenSearchStore,
    settings: Optional[Settings] = None,
    embed_docs_fn: Callable[..., list[list[float]]] = default_embed_docs,
    progress_cb: Optional[Callable[[str, str], None]] = None,
) -> IngestionResult:
    """Run the full ingestion pipeline for an uploaded file."""
    cfg = settings or get_settings()
    safe_name = validate_upload(filename, data, cfg.max_upload_bytes)
    doc_id = compute_doc_id(data)

    def report(stage: str, detail: str = "") -> None:
        if progress_cb is not None:
            progress_cb(stage, detail)

    if store.doc_exists(doc_id):
        report("done", "already indexed")
        return IngestionResult(
            doc_id=doc_id,
            filename=safe_name,
            status="duplicate",
            chunks_created=0,
            pages=0,
        )

    save_original(cfg.data_dir, doc_id, safe_name, data)

    report("extracting", f"Extracting text from {safe_name}...")
    raw_pages, warnings = extract_pages(safe_name, data)
    cleaned_pages = clean_pages(raw_pages)
    if not cleaned_pages:
        report("done", "no extractable text")
        return IngestionResult(
            doc_id=doc_id,
            filename=safe_name,
            status="empty",
            chunks_created=0,
            pages=len(raw_pages),
            warnings=warnings or ["No extractable text found in document."],
        )

    report("chunking", f"Chunking {len(cleaned_pages)} page(s)...")
    chunks = chunk_pages(
        cleaned_pages,
        doc_id=doc_id,
        filename=safe_name,
        chunk_size=cfg.chunk_size_chars,
        overlap=cfg.chunk_overlap_chars,
    )
    if not chunks:
        report("done", "no chunks produced")
        return IngestionResult(
            doc_id=doc_id,
            filename=safe_name,
            status="empty",
            chunks_created=0,
            pages=len(raw_pages),
            warnings=warnings or ["No text chunks produced from document."],
        )

    texts = [c.text for c in chunks]
    total_chunks = len(texts)
    report("embedding", f"Embedding 0/{total_chunks} chunks...")

    def on_embed_progress(done: int, total: int) -> None:
        report("embedding", f"Embedding {done}/{total} chunks...")

    vectors = embed_docs_fn(
        texts,
        batch_size=EMBED_BATCH_SIZE,
        model_name=cfg.embedding_model,
        progress_cb=on_embed_progress,
    )

    if len(vectors) != len(chunks):
        raise IngestionError(
            f"Embedding count mismatch: expected {len(chunks)}, got {len(vectors)}."
        )

    ingested_at = datetime.now(timezone.utc).isoformat()
    docs: list[dict[str, Any]] = [
        {
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "filename": chunk.filename,
            "page": chunk.page,
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
            "embedding": vector,
            "ingested_at": ingested_at,
        }
        for chunk, vector in zip(chunks, vectors)
    ]

    report("indexing", f"Indexing {len(docs)} chunks into OpenSearch...")
    indexed = store.bulk_index(docs, batch_size=BULK_BATCH_SIZE)
    page_count = len({p.page for p in raw_pages}) if raw_pages else 1
    report("done", f"Indexed {indexed} chunks from {page_count} page(s).")
    return IngestionResult(
        doc_id=doc_id,
        filename=safe_name,
        status="indexed",
        chunks_created=indexed,
        pages=page_count,
        warnings=warnings,
    )


def delete_document(
    doc_id: str,
    store: OpenSearchStore,
    data_dir: Optional[Path] = None,
) -> int:
    """Delete indexed chunks and remove the saved original file directory."""
    deleted = store.delete_doc(doc_id)
    base_dir = Path(data_dir) if data_dir is not None else get_settings().data_dir
    doc_dir = base_dir / doc_id
    if doc_dir.exists() and doc_dir.is_dir():
        shutil.rmtree(doc_dir)
    return deleted


def list_documents(store: OpenSearchStore) -> list[dict[str, Any]]:
    """List all indexed documents with chunk counts and timestamps."""
    return store.list_docs()
