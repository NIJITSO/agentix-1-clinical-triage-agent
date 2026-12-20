"""Knowledge-base document ingestion and review routes.

Uploaded documents become pending_review chunks in the same RAG index as the
hand-approved protocols. A clinician turns a pending document into an approved
one with POST /api/knowledge/documents/{document_id}/approve.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.config import settings
from app.safety.audit import audit_sink
from app.safety.auth import ClinicianIdentity, require_clinician
from app.services.document_ingestion_service import (
    APPROVED_STATUS,
    PENDING_REVIEW_STATUS,
    SUPPORTED_SUFFIXES,
    ingest_file,
)
from app.services.medical_protocol_service import protocol_service

router = APIRouter(prefix="/api/knowledge", tags=["Knowledge Base"])

APPROVED_FOLDER = "approved_triage_protocols"
PENDING_FOLDER = "pending_review"


def _document_summary(record: dict) -> dict:
    passages = list(record.get("passages", [])) + list(record.get("criteria", []))
    return {
        "document_id": record["document_id"],
        "title": record["title"],
        "category": record.get("category", ""),
        "approval_status": record.get("approval_status", "reference_guideline"),
        "version": record.get("version", "1.0"),
        "effective_date": record.get("effective_date", "unknown"),
        "source_note": record.get("source_note", ""),
        "chunk_count": len(passages),
    }


def _find_document_file(document_id: str) -> Optional[Path]:
    base = protocol_service.knowledge_base_dir
    if not base.exists():
        return None
    for json_file in sorted(base.rglob("*.json")):
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("document_id") == document_id:
            return json_file
    return None


def _write_document(target: Path, record: dict) -> None:
    """Publish a complete JSON document for readers in both processes."""
    temporary = target.with_suffix(f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


@router.post("/documents", status_code=201)
async def ingest_knowledge_document(
    file: UploadFile = File(...),
    title: str = Form(...),
    category: str = Form(...),
    version: Optional[str] = Form(None),
    effective_date: Optional[str] = Form(None),
    source_note: Optional[str] = Form(None),
    identity: Optional[ClinicianIdentity] = Depends(require_clinician),
) -> dict:
    """Ingest a PDF, DOCX or TXT document into knowledge_base/pending_review/."""
    name = Path(file.filename or "document").name
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported document type '{suffix or 'none'}'. Allowed: {sorted(SUPPORTED_SUFFIXES)}",
        )
    if not title.strip():
        raise HTTPException(status_code=422, detail="title is required.")

    data = await file.read(settings.max_upload_bytes + 1)
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded document is empty.")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Document is larger than the {settings.max_upload_bytes // (1024 * 1024)} MB limit.",
        )

    # Keep the original source file so a reviewer can open it later.
    sources_dir = settings.upload_dir / "knowledge"
    sources_dir.mkdir(parents=True, exist_ok=True)
    stored_path = sources_dir / f"{uuid.uuid4().hex[:12]}{suffix}"
    await asyncio.to_thread(stored_path.write_bytes, data)

    metadata = {
        "title": title.strip(),
        "category": category.strip() or PENDING_FOLDER,
        "version": version,
        "effective_date": effective_date,
        "source_note": source_note,
        "source_file": name,
    }
    try:
        record, pages, chunks = await asyncio.to_thread(ingest_file, stored_path, metadata)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # A new ingestion always gets its own pending_review file.
    pending_dir = protocol_service.knowledge_base_dir / PENDING_FOLDER
    pending_dir.mkdir(parents=True, exist_ok=True)
    target = pending_dir / f"{record['document_id']}.json"
    if target.exists():
        raise HTTPException(status_code=409, detail="document_id already exists in pending_review.")
    await asyncio.to_thread(_write_document, target, record)

    indexed_chunks = await asyncio.to_thread(protocol_service.add_document, record)

    audit_sink.record(
        encounter_id="KB_INGESTION",
        patient_id="",
        actor_id=identity.actor_id if identity else "unknown",
        actor_role=identity.role if identity else "unknown",
        event_type="KNOWLEDGE_DOCUMENT_INGESTED",
        details={
            "document_id": record["document_id"],
            "approval_status": record["approval_status"],
            "chunks": len(chunks),
            "pages": len(pages),
        },
    )

    return {
        "document": _document_summary(record),
        "pages_extracted": sum(1 for _, text in pages if "not extracted:" not in text),
        "pages_not_extracted": sum(1 for _, text in pages if "not extracted:" in text),
        "chunks": len(chunks),
        "indexed_chunks_total": indexed_chunks,
        "message": "Indexed as pending_review. It needs clinician approval before it counts as approved evidence.",
    }


@router.get("/documents")
async def list_knowledge_documents(
    identity: Optional[ClinicianIdentity] = Depends(require_clinician),
) -> dict:
    """List indexed knowledge-base documents and their approval status."""
    return {"documents": protocol_service.list_documents()}


@router.post("/documents/{document_id}/approve")
async def approve_knowledge_document(
    document_id: str,
    identity: Optional[ClinicianIdentity] = Depends(require_clinician),
) -> dict:
    """Clinician HITL step: move one pending document to approved_protocol."""
    record = protocol_service.get_document(document_id)
    source_file = _find_document_file(document_id)
    if record is None or source_file is None:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")
    if record.get("approval_status") != PENDING_REVIEW_STATUS:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Document '{document_id}' has approval_status "
                f"'{record.get('approval_status')}', not '{PENDING_REVIEW_STATUS}'."
            ),
        )

    updated = dict(record)
    updated["approval_status"] = APPROVED_STATUS

    approved_dir = protocol_service.knowledge_base_dir / APPROVED_FOLDER
    approved_dir.mkdir(parents=True, exist_ok=True)
    destination = approved_dir / f"{document_id}.json"
    if destination.exists():
        raise HTTPException(
            status_code=409,
            detail=f"An approved file for '{document_id}' already exists.",
        )
    await asyncio.to_thread(_write_document, destination, updated)
    # Remove the pending copy so the same document_id is not indexed twice.
    pending_copy = source_file.resolve() != destination.resolve()
    if pending_copy:
        await asyncio.to_thread(source_file.unlink, True)

    indexed_chunks = await asyncio.to_thread(protocol_service.add_document, updated)

    audit_sink.record(
        encounter_id="KB_APPROVAL",
        patient_id="",
        actor_id=identity.actor_id if identity else "unknown",
        actor_role=identity.role if identity else "unknown",
        event_type="KNOWLEDGE_DOCUMENT_APPROVED",
        details={"document_id": document_id, "from": PENDING_REVIEW_STATUS, "to": APPROVED_STATUS},
    )

    return {
        "document": _document_summary(updated),
        "indexed_chunks_total": indexed_chunks,
    }
