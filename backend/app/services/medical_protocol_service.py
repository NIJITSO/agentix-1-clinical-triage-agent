"""Service for loading and querying approved clinical protocols from knowledge_base/."""

import json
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
        self._loaded = False

    def load_protocols(self) -> int:
        """Scan knowledge_base_dir and index all approved protocols & reference docs."""
        chunks: list[IndexedChunk] = []
        if not self.knowledge_base_dir.exists():
            self._index.build([])
            self._loaded = True
            return 0

        for json_file in sorted(self.knowledge_base_dir.rglob("*.json")):
            data = json.loads(json_file.read_text(encoding="utf-8"))
            doc_id = data["document_id"]
            title = data["title"]
            category = data.get("category", json_file.parent.name)
            approval_status = data.get("approval_status", "reference_guideline")
            version = data.get("version", "1.0")
            effective_date = data.get("effective_date", "unknown")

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

        self._index.build(chunks)
        self._loaded = True
        return len(chunks)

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
