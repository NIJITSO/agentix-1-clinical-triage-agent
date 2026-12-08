"""Unit tests for TOOL_04: Medical Knowledge Retrieval (RAG)."""

from app.tools.medical_rag_tool import MedicalRAGInput, run_medical_knowledge_retrieval


def test_rag_retrieves_chest_pain_and_respiratory_protocols():
    result = run_medical_knowledge_retrieval(
        MedicalRAGInput(
            clinical_question="Emergency triage protocol for acute chest pain and difficulty breathing",
            symptoms=["Chest pain", "Difficulty breathing"],
            observations=["Low oxygen saturation", "Elevated heart rate"],
        )
    )

    assert len(result.retrieved_documents) > 0
    assert any("PROTO_CARDIO_001" in ref for ref in result.protocol_references)
    assert result.retrieval_confidence is not None and result.retrieval_confidence > 0.0
    assert all(doc.approval_status in ("approved_protocol", "reference_guideline") for doc in result.retrieved_documents)
