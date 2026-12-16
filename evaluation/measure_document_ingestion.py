"""Measure a ~20-page PDF ingestion on the real local model stack.

It loads the same resident models the MCP model server holds (biomedical NER,
PubMedBERT embeddings, Qwen2.5-0.5B) on the GPU, then ingests a generated
20-page synthetic protocol PDF through document_ingestion_service and the
protocol service (batch embeddings through model_registry.embed). nvidia-smi
is polled during the job to record peak VRAM. Nothing is written to
knowledge_base/.

Run:

    .venv\\Scripts\\python.exe evaluation\\measure_document_ingestion.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
for path in (str(BACKEND), str(ROOT / "evaluation")):
    if path not in sys.path:
        sys.path.insert(0, path)

from app.config import settings  # noqa: E402
from app.services import document_ingestion_service as ingestion  # noqa: E402
from app.services.medical_protocol_service import MedicalProtocolService  # noqa: E402
from app.services.model_registry import registry  # noqa: E402


def gpu_used_mib() -> int | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_simple_pdf(path: Path, pages: list[list[str]]) -> None:
    objects: list[bytes] = []
    n_pages = len(pages)
    font_obj = 3 + 2 * n_pages
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n_pages))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    for i, lines in enumerate(pages):
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_obj} 0 R >> >> "
                f"/Contents {4 + 2 * i} 0 R >>"
            ).encode()
        )
        ops = ["BT", "/F1 10 Tf", "50 750 Td", "14 TL"]
        for line in lines:
            ops.append(f"({_escape(line)}) Tj")
            ops.append("T*")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1", errors="replace")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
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
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    )
    path.write_bytes(bytes(out))


PAGE_TEMPLATE = [
    "Emergency Department Clinical Triage Protocol - Section {n}.",
    "Patients presenting with chest pain and difficulty breathing require immediate assessment of oxygen saturation, heart rate, blood pressure and respiratory rate.",
    "Measure oxygen saturation on room air. An SpO2 at or below 92 percent is a red flag and needs rapid clinician notification without waiting for other tests.",
    "Obtain a full blood pressure when chest discomfort is present. Missing blood pressure is unknown, never normal, and must be listed as missing information.",
    "Fever with tachycardia or tachypnea warrants sepsis screening with lactate and blood cultures. Hypotension below 90 mmHg systolic with infection needs urgent escalation.",
    "Sudden facial droop, slurred speech or focal weakness is a time-sensitive neurological emergency. Record the last known well time.",
    "Record the exact time of symptom onset and the time the responsible clinician was notified of the abnormal finding.",
    "Repeat vital signs after every intervention and document the response in the clinical record.",
    "Escalate to the resuscitation bay when airway, breathing or circulation is unstable.",
    "Use a validated triage scale and document the assigned acuity together with the reason for that choice.",
    "Never copy a previous blood pressure into the current encounter as if it were a new measurement.",
    "If a measurement is missing, ask the nurse to obtain it and keep it listed as missing until it is recorded.",
    "Hypotension with tachycardia after fluid resuscitation is a red flag and needs immediate reassessment.",
    "A normal single vital sign does not cancel a red flag raised by the narrative or by another abnormal value.",
    "Escalation must not wait for optional imaging or for the language model to finish its summary.",
    "Every protocol citation must name the document and version used so a reviewer can check the source.",
    "Unreviewed documents are not approved protocol evidence and must be labelled clearly in the report.",
    "Document the revised priority when a clinician changes the proposed acuity after review.",
]


def build_pages(count: int = 20) -> list[list[str]]:
    return [[line.format(n=page) for line in PAGE_TEMPLATE] for page in range(1, count + 1)]


def main() -> None:
    target_pages = 20
    tmp_dir = Path(tempfile.mkdtemp(prefix="agentix_ingest_"))
    pdf_path = tmp_dir / "triage_protocol_20_pages.pdf"
    write_simple_pdf(pdf_path, build_pages(target_pages))

    # Resident set the MCP model server holds in one process.
    registry.preload(("clinical_ner", "biomedical_embeddings", "local_llm"))
    model_states = {m["key"]: (m["state"], m["device"]) for m in registry.status()}
    llm_reply = ""
    llm_error = None
    try:
        llm_reply = registry.chat(
            [{"role": "user", "content": "Reply with the word OK."}], max_new_tokens=4
        )
    except Exception as exc:  # report honestly
        llm_error = str(exc)

    service = MedicalProtocolService(knowledge_base_dir=settings.knowledge_base_dir)
    service.load_protocols()

    baseline = gpu_used_mib()
    peak = [baseline or 0]
    stop = threading.Event()

    def poll() -> None:
        while not stop.is_set():
            used = gpu_used_mib()
            if used is not None and used > peak[0]:
                peak[0] = used
            time.sleep(0.1)

    watcher = threading.Thread(target=poll, daemon=True)
    watcher.start()

    started = time.perf_counter()
    record, pages, chunks = ingestion.ingest_file(
        pdf_path,
        {
            "title": "Twenty Page Synthetic Triage Protocol",
            "category": "clinical_guidelines",
        },
    )
    extract_chunk_ms = (time.perf_counter() - started) * 1000.0

    reindex_started = time.perf_counter()
    oom = False
    error = None
    indexed_chunks = 0
    try:
        indexed_chunks = service.add_document(record)
    except Exception as exc:
        oom = "out of memory" in str(exc).lower()
        error = str(exc)
    reindex_ms = (time.perf_counter() - reindex_started) * 1000.0
    total_ms = (time.perf_counter() - started) * 1000.0

    stop.set()
    watcher.join(timeout=2)

    hits = service.retrieve("hyperkalemia chest pain oxygen saturation red flag", top_k=2)
    summary = {
        "pdf_pages": len(pages),
        "chunks": len(chunks),
        "chunks_existing_kb": indexed_chunks - len(chunks),
        "indexed_chunks_total": indexed_chunks,
        "embedding_batch_size": settings.embedding_batch_size,
        "extract_chunk_ms": round(extract_chunk_ms, 1),
        "reindex_ms": round(reindex_ms, 1),
        "total_ms": round(total_ms, 1),
        "baseline_vram_mib": baseline,
        "peak_vram_mib": peak[0],
        "peak_delta_mib": None if baseline is None else peak[0] - baseline,
        "gpu_total_mib": 4096,
        "oom": oom,
        "error": error,
        "model_states": model_states,
        "llm_reply": llm_reply,
        "llm_error": llm_error,
        "retrieved_after_ingest": [
            {"document_id": h.document_id, "approval_status": h.approval_status} for h in hits
        ],
    }
    print(json.dumps(summary, indent=2))

    import shutil

    shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
