"""Unit tests for TOOL_04: Hybrid BM25 + Biomedical Embeddings RAG."""

from app.tools.medical_rag_tool import MedicalRAGInput, run_medical_knowledge_retrieval


def test_rag_retrieves_chest_pain_and_respiratory_protocols():
    result = run_medical_knowledge_retrieval(
        MedicalRAGInput(
            clinical_question="Emergency triage protocol for acute chest pain and difficulty breathing",
            symptoms=["Chest pain", "Difficulty breathing"],
            observations=["Low oxygen saturation", "Elevated heart rate"],
        )
    )

    assert result.retrieval_method == "hybrid_bm25_biomedical_embeddings"
    assert len(result.retrieved_documents) > 0
    assert any("PROTO_CARDIO_001" in ref for ref in result.protocol_references)
    assert result.retrieval_confidence is not None and result.retrieval_confidence > 0.0
    assert all(doc.approval_status in ("approved_protocol", "reference_guideline") for doc in result.retrieved_documents)


def test_rag_hybrid_biomedical_embeddings_match_synonyms_and_french_concepts():
    # Surface words differ from English protocol text, but biomedical concept embeddings align
    result = run_medical_knowledge_retrieval(
        MedicalRAGInput(
            clinical_question="Patient presents with essoufflement and douleur thoracique",
            symptoms=["dyspnea", "angina"],
            observations=[],
        )
    )

    assert len(result.retrieved_documents) > 0
    assert any(
        "PROTO_CARDIO_001" in ref or "PROTO_RESP_002" in ref
        for ref in result.protocol_references
    )


def test_rag_retrieves_neuro_protocol_on_stroke_signs():
    result = run_medical_knowledge_retrieval(
        MedicalRAGInput(
            clinical_question="Sudden facial droop and slurred speech",
            symptoms=["Facial droop", "Slurred speech"],
            observations=[],
        )
    )

    assert any("REF_NEURO_004" in ref for ref in result.protocol_references)
