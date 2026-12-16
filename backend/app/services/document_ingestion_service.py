"""Turn a source document (PDF, DOCX, TXT) into knowledge-base chunks.

The output uses the same JSON record shape as the hand-written files in
knowledge_base/ (document_id, title, category, approval_status, version,
effective_date, source_note, passages). Ingested documents always start as
"pending_review"; a clinician must approve them before they count as trusted
protocol evidence.

PDF text is extracted with pypdf. It is pure Python, needs no native poppler
or pdfminer stack, runs on CPU, and reads the text layer page by page, which
is all a text-based clinical protocol needs. pdfplumber has better table and
layout reconstruction, but that costs extra dependencies and processing for a
layout we do not use. Pages with no text layer (scanned or image-only) are
skipped with an explicit "not extracted" note; no OCR model is loaded.

All parsing, cleaning and chunking runs on the CPU. No model runs here: the
protocol service calls the existing model_registry.embed() path when it
reindexes, and that path already falls back to BM25 + concept vectors when the
embedding model is unavailable.
"""

from __future__ import annotations

import re
import uuid
from datetime import date
from pathlib import Path
from typing import Any, Sequence

PENDING_REVIEW_STATUS = "pending_review"
APPROVED_STATUS = "approved_protocol"
SUPPORTED_SUFFIXES = {".pdf", ".docx", ".txt", ".md"}

# A page with fewer than this many visible characters counts as "not extracted".
_MIN_TEXT_CHARS = 20

_PARA_SPLIT_RE = re.compile(r"\n\s*\n+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+")


def not_extracted_note(page_number: int) -> str:
    return (
        f"[Page {page_number} not extracted: no text layer found. "
        "This page is probably scanned or image-only. OCR is not enabled.]"
    )


def is_not_extracted(text: str) -> bool:
    return str(text or "").lstrip().startswith("[Page ") and "not extracted:" in str(text)


def _normalise_text(text: str) -> str:
    text = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text(path: str | Path) -> list[tuple[int, str]]:
    """Return [(page_number, text)] for a PDF, DOCX, TXT or MD file.

    Page numbers start at 1. A PDF page with no readable text layer returns an
    explicit "not extracted" note instead of empty text. DOCX has no reliable
    page layout in the file format, so it is returned as page 1 (form-feed
    characters, if the author inserted any, still split pages).
    """
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported document type '{suffix or 'none'}'. Allowed: {sorted(SUPPORTED_SUFFIXES)}"
        )

    if suffix == ".pdf":
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(file_path))
        pages: list[tuple[int, str]] = []
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                raw = page.extract_text() or ""
            except Exception:
                raw = ""
            cleaned = _normalise_text(raw)
            if len(re.sub(r"\s", "", cleaned)) < _MIN_TEXT_CHARS:
                cleaned = not_extracted_note(page_number)
            pages.append((page_number, cleaned))
        return pages

    if suffix == ".docx":
        from docx import Document  # type: ignore

        document = Document(str(file_path))
        blocks = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()]
                if cells:
                    blocks.append(" | ".join(cells))
        text = "\n\n".join(blocks)
        parts = text.split("\f")
        pages = [
            (index, _normalise_text(part))
            for index, part in enumerate(parts, start=1)
            if part.strip()
        ]
        return pages or [(1, "")]

    # Plain text and Markdown: passthrough. A form feed marks a new page.
    text = file_path.read_text(encoding="utf-8", errors="replace")
    if "\f" in text:
        return [
            (index, _normalise_text(part))
            for index, part in enumerate(text.split("\f"), start=1)
            if part.strip()
        ]
    return [(1, _normalise_text(text))]


def _count_tokens(text: str) -> int:
    """Whitespace word count used as a token estimate (CPU, no tokenizer)."""
    return len(str(text or "").split())


def _page_units(page_text: str) -> list[str]:
    """Split a page into sentence units, grouping by paragraph first."""
    units: list[str] = []
    for paragraph in _PARA_SPLIT_RE.split(page_text):
        paragraph = re.sub(r"\s*\n\s*", " ", paragraph).strip()
        if not paragraph:
            continue
        for sentence in _SENTENCE_SPLIT_RE.split(paragraph):
            sentence = sentence.strip()
            if sentence:
                units.append(sentence)
    return units


def chunk_text(
    pages: Sequence[tuple[int, str]],
    target_tokens: int = 250,
    overlap: float = 0.15,
) -> list[dict[str, Any]]:
    """Build sentence-boundary chunks of about `target_tokens` words.

    Each chunk carries the page number it came from. Chunks never split a
    sentence: a single sentence longer than the target becomes its own chunk.
    The overlap repeats trailing whole sentences from the previous chunk, up
    to `overlap` of the target. Target range: 200-400 tokens, overlap about 15%.
    """
    target = max(20, int(target_tokens))
    overlap_tokens = max(0, int(round(target * max(0.0, float(overlap)))))
    chunks: list[dict[str, Any]] = []

    for page_number, page_text in pages:
        if not page_text or is_not_extracted(page_text):
            continue
        units = _page_units(page_text)
        if not units:
            continue

        current: list[str] = []
        current_tokens = 0

        def emit() -> None:
            nonlocal current, current_tokens
            if not current:
                return
            chunks.append(
                {
                    "page_number": int(page_number),
                    "text": " ".join(current).strip(),
                    "token_count": current_tokens,
                }
            )
            tail: list[str] = []
            tail_tokens = 0
            for previous in reversed(current):
                tokens = _count_tokens(previous)
                if not tail and tokens > overlap_tokens:
                    break
                if tail and tail_tokens + tokens > overlap_tokens:
                    break
                tail.insert(0, previous)
                tail_tokens += tokens
            current = tail
            current_tokens = tail_tokens

        for unit in units:
            unit_tokens = _count_tokens(unit)
            if current and current_tokens + unit_tokens > target:
                emit()
            current.append(unit)
            current_tokens += unit_tokens

        if current:
            chunks.append(
                {
                    "page_number": int(page_number),
                    "text": " ".join(current).strip(),
                    "token_count": current_tokens,
                }
            )
    return chunks


def _slug_document_id(title: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_").upper()[:40] or "DOCUMENT"
    return f"DOC_{slug}_{uuid.uuid4().hex[:6].upper()}"


def build_document_record(
    metadata: dict[str, Any],
    chunks: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Build a knowledge_base JSON record from metadata and chunks.

    The shape matches the hand-written knowledge_base/*.json files. The
    approval_status is always "pending_review": no caller input can skip the
    clinician review step.
    """
    meta = dict(metadata or {})
    title = str(meta.get("title") or "").strip()
    if not title:
        raise ValueError("title is required")
    if not chunks:
        raise ValueError("No text chunks were produced from the document.")

    category = str(meta.get("category") or "").strip() or "pending_review"
    document_id = str(meta.get("document_id") or "").strip() or _slug_document_id(title)
    if not re.fullmatch(r"[A-Za-z0-9_-]{3,80}", document_id):
        raise ValueError("document_id must use letters, digits, '_' or '-' (max 80).")

    version = str(meta.get("version") or "").strip() or "1.0-ingested"
    effective_date = str(meta.get("effective_date") or "").strip() or date.today().isoformat()
    source_note = str(meta.get("source_note") or "").strip() or (
        "Ingested document. Pending clinician review; not approved protocol evidence."
    )
    source_file = str(meta.get("source_file") or "").strip()
    if source_file:
        source_note = f"{source_note} Source file: {Path(source_file).name}."
    skipped_pages = [int(p) for p in (meta.get("skipped_pages") or [])]
    if skipped_pages:
        source_note = (
            f"{source_note} Page(s) with no text layer (not extracted): "
            f"{', '.join(str(p) for p in skipped_pages)}."
        )

    passages = [
        f"[Page {int(chunk.get('page_number') or 1)}] {str(chunk.get('text') or '').strip()}"
        for chunk in chunks
        if str(chunk.get("text") or "").strip()
    ]
    if not passages:
        raise ValueError("No non-empty passages were produced from the document.")

    return {
        "document_id": document_id,
        "title": title,
        "category": category,
        "approval_status": PENDING_REVIEW_STATUS,
        "version": version,
        "effective_date": effective_date,
        "source_note": source_note,
        "passages": passages,
    }


def ingest_file(
    path: str | Path,
    metadata: dict[str, Any],
    *,
    target_tokens: int = 250,
    overlap: float = 0.15,
) -> tuple[dict[str, Any], list[tuple[int, str]], list[dict[str, Any]]]:
    """Extract, chunk and build a pending_review record from one file."""
    pages = extract_text(path)
    skipped = [number for number, text in pages if is_not_extracted(text)]
    chunks = chunk_text(pages, target_tokens=target_tokens, overlap=overlap)
    merged_meta = dict(metadata or {})
    merged_meta.setdefault("source_file", Path(path).name)
    merged_meta["skipped_pages"] = skipped
    record = build_document_record(merged_meta, chunks)
    return record, pages, chunks
