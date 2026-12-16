"""Tests for the document-ingestion pipeline (PDF/DOCX/TXT -> pending_review chunks)."""

from __future__ import annotations

from pathlib import Path

import pytest
from docx import Document
from httpx import ASGITransport, AsyncClient

from app.agents.agent_observations import build_agent_options, build_triage_observations
from app.config import settings
from app.main import app
from app.models.triage import SafetyStatus, ValidationStatus
from app.safety.report_verifier import verify_report
from app.services import document_ingestion_service as ingestion
from app.services.medical_protocol_service import MedicalProtocolService, protocol_service


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_simple_pdf(path: Path, pages: list[list[str] | None]) -> None:
    """Write a small valid text PDF. None means a page with no text layer."""
    objects: list[bytes] = []
    n_pages = len(pages)
    font_obj = 3 + 2 * n_pages
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n_pages))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())

    for i, lines in enumerate(pages):
        page_id = 3 + 2 * i
        content_id = 4 + 2 * i
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_obj} 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            ).encode()
        )
        if lines:
            ops = ["BT", "/F1 10 Tf", "50 750 Td", "14 TL"]
            for line in lines:
                ops.append(f"({_escape_pdf_text(line)}) Tj")
                ops.append("T*")
            ops.append("ET")
            stream = "\n".join(ops).encode("latin-1", errors="replace")
        else:
            stream = b""
        objects.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream"
        )

    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{number} 0 obj\n".encode())
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        out.extend(f"{offset:010d} 00000 n \n".encode())
    out.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode()
    )
    path.write_bytes(bytes(out))


PAGE_ONE = [
    "Acute Hyperkalemia Triage Protocol.",
    "Patients with potassium above 6.5 mmol/L need an urgent ECG and clinician review.",
    "Intravenous calcium gluconate stabilises the myocardium when ECG changes are present.",
]
PAGE_TWO = [
    "Hypoglycemia and Sepsis Screening.",
    "Check blood glucose early in any patient with confusion or seizure activity.",
    "Measure serum lactate and blood cultures before antibiotics when sepsis is suspected.",
]
PAGE_THREE = [
    "Escalation and Documentation.",
    "Document the exact time the clinician was notified and the vital signs at that time.",
    "Missing blood pressure in a high-risk presentation must stay listed as missing.",
]


def _three_page_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "protocol.pdf"
    write_simple_pdf(path, [PAGE_ONE, PAGE_TWO, PAGE_THREE])
    return path


def test_pdf_extraction_chunking_and_pending_review_record(tmp_path):
    pdf_path = _three_page_pdf(tmp_path)

    pages = ingestion.extract_text(pdf_path)
    assert [number for number, _ in pages] == [1, 2, 3]
    assert "Hyperkalemia" in pages[0][1]
    assert "gluconate" in pages[0][1]
    assert "Triage Results not here" not in pages[2][1]
    assert "Missing blood pressure" in pages[2][1]

    chunks = ingestion.chunk_text(pages, target_tokens=20, overlap=0.15)
    assert len(chunks) > 3
    assert {chunk["page_number"] for chunk in chunks} == {1, 2, 3}
    for chunk in chunks:
        assert chunk["text"].strip()
        assert chunk["page_number"] in (1, 2, 3)
        # Chunks end on a whole sentence, never mid-sentence.
        assert chunk["text"].strip()[-1] in ".!?;"
        assert chunk["token_count"] > 0
    # Page provenance follows page order.
    page_order = [chunk["page_number"] for chunk in chunks]
    assert page_order == sorted(page_order)

    record = ingestion.build_document_record(
        {
            "title": "Hyperkalemia Protocol",
            "category": "clinical_guidelines",
            # A caller must not be able to self-approve:
            "approval_status": "approved_protocol",
        },
        chunks,
    )
    assert record["approval_status"] == "pending_review"
    assert set(record.keys()) == {
        "document_id",
        "title",
        "category",
        "approval_status",
        "version",
        "effective_date",
        "source_note",
        "passages",
    }
    assert len(record["passages"]) == len(chunks)
    assert any(p.startswith("[Page 1]") for p in record["passages"])
    assert any(p.startswith("[Page 3]") for p in record["passages"])
    assert "Hyperkalemia Protocol" in record["title"]


def test_txt_docx_and_scanned_page_notes(tmp_path):
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("First page clinical text.\fSecond page clinical text.", encoding="utf-8")
    txt_pages = ingestion.extract_text(txt_path)
    assert txt_pages == [(1, "First page clinical text."), (2, "Second page clinical text.")]

    docx_path = tmp_path / "guideline.docx"
    document = Document()
    document.add_paragraph("Sepsis screening guideline paragraph.")
    document.add_paragraph("Lactate must be measured within one hour.")
    document.save(docx_path)
    docx_pages = ingestion.extract_text(docx_path)
    assert docx_pages[0][0] == 1
    assert "Sepsis screening" in docx_pages[0][1]

    scanned_pdf = tmp_path / "scanned.pdf"
    write_simple_pdf(scanned_pdf, [PAGE_ONE, None])
    pages = ingestion.extract_text(scanned_pdf)
    assert pages[0][1].startswith("Acute Hyperkalemia")
    assert ingestion.is_not_extracted(pages[1][1])
    assert "OCR is not enabled" in pages[1][1]

    chunks = ingestion.chunk_text(pages, target_tokens=50)
    assert all(chunk["page_number"] == 1 for chunk in chunks)
    record, _, _ = ingestion.ingest_file(
        scanned_pdf, {"title": "Scanned Protocol", "category": "clinical_guidelines"}
    )
    assert "Page(s) with no text layer (not extracted): 2" in record["source_note"]
    assert any("Acute Hyperkalemia" in passage for passage in record["passages"])


def test_add_document_is_retrievable_without_restart(tmp_path):
    service = MedicalProtocolService(knowledge_base_dir=tmp_path)
    assert service.load_protocols() == 0

    record = ingestion.build_document_record(
        {
            "document_id": "DOC_HYPERKALEMIA_TEST",
            "title": "Hyperkalemia Emergency Protocol",
            "category": "clinical_guidelines",
        },
        [
            {
                "page_number": 1,
                "text": "Hyperkalemia with ECG changes requires immediate intravenous calcium gluconate.",
            }
        ],
    )
    indexed = service.add_document(record)
    assert indexed == 1

    hits = service.retrieve("hyperkalemia ECG changes calcium gluconate", top_k=4)
    assert any(hit.document_id == "DOC_HYPERKALEMIA_TEST" for hit in hits)
    hit = next(hit for hit in hits if hit.document_id == "DOC_HYPERKALEMIA_TEST")
    assert hit.approval_status == "pending_review"
    assert "calcium gluconate" in hit.passage

    # list_documents shows the pending state.
    docs = {d["document_id"]: d for d in service.list_documents()}
    assert docs["DOC_HYPERKALEMIA_TEST"]["approval_status"] == "pending_review"
    assert docs["DOC_HYPERKALEMIA_TEST"]["chunk_count"] == 1


def test_ingestion_and_retrieval_still_work_when_embedding_model_is_unavailable(
    monkeypatch, tmp_path
):
    from app.services import model_registry

    def broken_embed(texts):
        raise RuntimeError("Simulated embedding model failure")

    monkeypatch.setattr(model_registry.registry, "embed", broken_embed)

    service = MedicalProtocolService(knowledge_base_dir=tmp_path)
    service.load_protocols()
    record = ingestion.build_document_record(
        {
            "document_id": "DOC_FALLBACK_TEST",
            "title": "Severe Hyperkalemia Guideline",
            "category": "clinical_guidelines",
        },
        [
            {
                "page_number": 1,
                "text": "Severe hyperkalemia needs calcium gluconate and urgent renal review.",
            }
        ],
    )
    # The embedding build must swallow the model error and keep BM25+concepts.
    assert service.add_document(record) == 1
    hits = service.retrieve("hyperkalemia calcium gluconate renal review", top_k=4)
    assert any(hit.document_id == "DOC_FALLBACK_TEST" for hit in hits)


@pytest.mark.asyncio
async def test_knowledge_upload_list_and_approve_routes(monkeypatch, tmp_path):
    kb_dir = tmp_path / "knowledge_base"
    kb_dir.mkdir()
    monkeypatch.setattr(protocol_service, "knowledge_base_dir", kb_dir)
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    original_docs = dict(protocol_service._documents)
    original_loaded = protocol_service._loaded

    pdf_path = _three_page_pdf(tmp_path)
    auth = {"Authorization": "Bearer test-physician-token"}

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            no_token = await client.post(
                "/api/knowledge/documents",
                files={"file": ("protocol.pdf", pdf_path.read_bytes(), "application/pdf")},
                data={"title": "Uploaded Protocol", "category": "clinical_guidelines"},
            )
            assert no_token.status_code == 401

            assert (await client.get("/api/knowledge/documents")).status_code == 401

            upload = await client.post(
                "/api/knowledge/documents",
                files={"file": ("protocol.pdf", pdf_path.read_bytes(), "application/pdf")},
                data={"title": "Uploaded Protocol", "category": "clinical_guidelines"},
                headers=auth,
            )
            assert upload.status_code == 201, upload.text
            body = upload.json()
            doc_id = body["document"]["document_id"]
            assert body["document"]["approval_status"] == "pending_review"
            assert body["pages_extracted"] == 3
            assert body["pages_not_extracted"] == 0
            assert body["chunks"] >= 3

            pending_file = kb_dir / "pending_review" / f"{doc_id}.json"
            assert pending_file.is_file()

            listed = await client.get("/api/knowledge/documents", headers=auth)
            assert listed.status_code == 200
            by_id = {d["document_id"]: d for d in listed.json()["documents"]}
            assert by_id[doc_id]["approval_status"] == "pending_review"

            # The chunks are retrievable through the same in-memory service.
            hits = protocol_service.retrieve("hyperkalemia ECG calcium gluconate", top_k=4)
            assert any(hit.document_id == doc_id for hit in hits)

            approve_no_token = await client.post(
                f"/api/knowledge/documents/{doc_id}/approve"
            )
            assert approve_no_token.status_code == 401

            approved = await client.post(
                f"/api/knowledge/documents/{doc_id}/approve", headers=auth
            )
            assert approved.status_code == 200, approved.text
            assert approved.json()["document"]["approval_status"] == "approved_protocol"
            assert not pending_file.exists()
            assert (kb_dir / "approved_triage_protocols" / f"{doc_id}.json").is_file()

            hits_after = protocol_service.retrieve(
                "hyperkalemia ECG calcium gluconate", top_k=4
            )
            approved_hit = next(hit for hit in hits_after if hit.document_id == doc_id)
            assert approved_hit.approval_status == "approved_protocol"

            again = await client.post(
                f"/api/knowledge/documents/{doc_id}/approve", headers=auth
            )
            assert again.status_code == 409
    finally:
        # Restore the real knowledge base and in-memory state for other tests.
        protocol_service.knowledge_base_dir = settings.knowledge_base_dir
        protocol_service._documents = original_docs
        protocol_service._loaded = original_loaded
        protocol_service.reindex()


def _verification_state(approval_status: str) -> dict:
    passage = (
        "[Page 1] Hyperkalemia with ECG changes requires immediate intravenous calcium gluconate."
    )
    reference = "DOC_HYPERKALEMIA: Hyperkalemia Protocol (v1.0-ingested)"
    return {
        "reported_symptoms": ["Hyperkalemia"],
        "raw_patient_description": "Patient has hyperkalemia.",
        "retrieved_protocols": {
            "retrieved_documents": [
                {
                    "document_id": "DOC_HYPERKALEMIA",
                    "title": "Hyperkalemia Protocol",
                    "category": "clinical_guidelines",
                    "approval_status": approval_status,
                    "version": "1.0-ingested",
                    "effective_date": "2026-12-16",
                    "passage": passage,
                    "relevance_score": 0.9,
                }
            ],
            "protocol_references": [reference],
            "relevant_passages": [f"[DOC_HYPERKALEMIA v1.0-ingested | {approval_status}] {passage}"],
        },
    }


def test_report_verifier_flags_pending_review_citation_distinctly():
    report = {
        "supporting_protocols": ["DOC_HYPERKALEMIA: Hyperkalemia Protocol (v1.0-ingested)"],
    }

    pending = verify_report(report=report, state=_verification_state("pending_review"))
    assert pending["supported"] is False
    assert pending["requires_review"] is True
    assert pending["unreviewed_citations"] == [
        "supporting_protocols: DOC_HYPERKALEMIA: Hyperkalemia Protocol (v1.0-ingested)"
    ]
    assert any(
        "unreviewed source" in item and "pending" in item for item in pending["unsupported"]
    )

    approved = verify_report(report=report, state=_verification_state("approved_protocol"))
    assert approved["supported"] is True
    assert approved["unreviewed_citations"] == []
    assert approved["requires_review"] is False


def test_pending_review_evidence_does_not_make_report_ready():
    base_state = {
        "patient_id": "P_TEST",
        "encounter_id": "ENC_TEST",
        "raw_patient_description": None,
        "raw_clinical_notes": None,
        "raw_medical_history": None,
        "reported_symptoms": ["Hyperkalemia"],
        "raw_vital_signs": {},
        "extracted_nlp": {"symptoms": ["Hyperkalemia"]},
        "vital_signs_analysis": {"abnormal_findings": []},
        "retrieved_protocols": {
            "retrieved_documents": [
                {"document_id": "DOC_X", "approval_status": "pending_review", "passage": "text"}
            ],
            "protocol_references": ["DOC_X: Pending (v1.0-ingested)"],
            "relevant_passages": ["[DOC_X v1.0-ingested | pending_review] text"],
        },
        "risk_assessment": {"critical_alerts": []},
        "image_references": [{"image_path": "cxr.png", "image_type": "X-ray"}],
        "image_analysis": None,
        "escalation_triggered": False,
        "safety_status": SafetyStatus.ROUTINE,
        "validation_status": ValidationStatus.PENDING_HUMAN_REVIEW,
        "iteration_count": 0,
        "max_iterations": 12,
    }
    pending_actions = build_agent_options(
        base_state, build_triage_observations(base_state)
    )["actions"]
    assert "generate_report" not in pending_actions

    approved_state = dict(base_state)
    approved_state["retrieved_protocols"] = {
        "retrieved_documents": [
            {"document_id": "DOC_X", "approval_status": "approved_protocol", "passage": "text"}
        ],
        "protocol_references": ["DOC_X: Approved (v1)"],
        "relevant_passages": ["[DOC_X v1 | approved_protocol] text"],
    }
    approved_actions = build_agent_options(
        approved_state, build_triage_observations(approved_state)
    )["actions"]
    assert "generate_report" in approved_actions
