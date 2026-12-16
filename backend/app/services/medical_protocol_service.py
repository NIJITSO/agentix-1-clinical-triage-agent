"""Service for loading and querying clinical protocols from knowledge_base/."""

import json
import threading
from pathlib import Path
from typing import Optional

from app.config import settings
from app.models.triage import RetrievedProtocol
from app.services.embedding_service import HybridBiomedicalRetriever, IndexedChunk


class MedicalProtocolService:
    """Loads protocol JSON documents and serves grounded hybrid RAG queries."""

    def __init__(self, knowledge_base_dir: Optional[Path] = None) -> None:
        self.knowledge_base_dir = knowledge_base_dir or settings.knowledge_base_dir
        self._index = HybridBiomedicalRetriever()
        self._documents: dict[str, dict] = {}
        self._lock = threading.RLock()
        self._loaded = False

    def _record_to_chunks(self, data: dict) -> list[IndexedChunk]:
        doc_id = data["document_id"]
        title = data["title"]
        category = data.get("category", "uncategorised")
        approval_status = data.get("approval_status", "reference_guideline")
        version = data.get("version", "1.0")
        effective_date = data.get("effective_date", "unknown")

        chunks: list[IndexedChunk] = []
        passages = list(data.get("passages", [])) + list(data.get("criteria", []))
        for idx, passage in enumerate(passages):
            searchable = f"{title}. {category}. {passage}"
            chunks.append(
                IndexedChunk(
                    chunk_id=f"{doc_id}#{idx}",
                    text=searchable,
                    metadata={
                        "document_id": doc_id,
                        "title": title,
                        "category": category,
                        "approval_status": approval_status,
                        "version": version,
                        "effective_date": effective_date,
                        "passage": passage,
                    },
                )
            )
        return chunks

    def _rebuild_index(self) -> int:
        chunks: list[IndexedChunk] = []
        for data in self._documents.values():
            chunks.extend(self._record_to_chunks(data))
        self._index.build(chunks)
        self._loaded = True
        return len(chunks)

    def load_protocols(self) -> int:
        """Scan knowledge_base_dir and index all protocol & reference docs."""
        documents: dict[str, dict] = {}
        if self.knowledge_base_dir.exists():
            for json_file in sorted(self.knowledge_base_dir.rglob("*.json")):
                data = json.loads(json_file.read_text(encoding="utf-8"))
                if "document_id" not in data or "title" not in data:
                    continue
                documents[data["document_id"]] = data
        with self._lock:
            self._documents = documents
            return self._rebuild_index()

    def add_document(self, record: dict) -> int:
        """Add or replace one document record and reindex without a restart."""
        if not isinstance(record, dict) or not record.get("document_id") or not record.get("title"):
            raise ValueError("A document record needs 'document_id' and 'title'.")
        with self._lock:
            if not self._loaded:
                # Keep documents already on disk, then add the new one.
                self.load_protocols()
            self._documents[str(record["document_id"])] = record
            self._loaded = True
            return self._rebuild_index()

    def reindex(self) -> int:
        """Rebuild the retriever index from the documents held in memory."""
        with self._lock:
            if not self._loaded:
                return self.load_protocols()
            return self._rebuild_index()

    def get_document(self, document_id: str) -> Optional[dict]:
        with self._lock:
            if not self._loaded:
                self.load_protocols()
            return self._documents.get(document_id)

    def list_documents(self) -> list[dict]:
        """List indexed documents with their approval state and chunk count."""
        with self._lock:
            if not self._loaded:
                self.load_protocols()
            rows: list[dict] = []
            for data in self._documents.values():
                passages = list(data.get("passages", [])) + list(data.get("criteria", []))
                rows.append(
                    {
                        "document_id": data["document_id"],
                        "title": data["title"],
                        "category": data.get("category", ""),
                        "approval_status": data.get("approval_status", "reference_guideline"),
                        "version": data.get("version", "1.0"),
                        "effective_date": data.get("effective_date", "unknown"),
                        "source_note": data.get("source_note", ""),
                        "chunk_count": len(passages),
                    }
                )
            return sorted(rows, key=lambda row: row["document_id"])

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievedProtocol]:
        """Return grounded protocol passages matching the clinical query."""
        if not self._loaded:
            self.load_protocols()

        hits = self._index.search(query, top_k=top_k)
        seen_docs: set[str] = set()
        results: list[RetrievedProtocol] = []
        for chunk, score in hits:
            meta = chunk.metadata
            doc_key = f"{meta['document_id']}:{meta['passage']}"
            if doc_key in seen_docs:
                continue
            seen_docs.add(doc_key)
            results.append(
                RetrievedProtocol(
                    document_id=meta["document_id"],
                    title=meta["title"],
                    category=meta["category"],
                    approval_status=meta["approval_status"],
                    version=meta["version"],
                    effective_date=meta["effective_date"],
                    passage=meta["passage"],
                    relevance_score=score,
                )
            )
        return results


protocol_service = MedicalProtocolService()
