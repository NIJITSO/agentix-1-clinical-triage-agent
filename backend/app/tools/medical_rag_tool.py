"""TOOL_04: Medical Knowledge Retrieval (RAG over approved local protocol documents)."""

from typing import Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.models.triage import KnowledgeRetrievalOutput
from app.services.medical_protocol_service import protocol_service


class MedicalRAGInput(BaseModel):
    clinical_question: str = Field(..., description="Clinical question or triage query")
    symptoms: list[str] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)
    protocol_category: str = Field(default="Emergency triage")


def run_medical_knowledge_retrieval(input_data: MedicalRAGInput) -> KnowledgeRetrievalOutput:
    """Retrieve grounded passages from approved protocols and medical reference documents."""
    query_parts = [input_data.clinical_question]
    if input_data.symptoms:
        query_parts.append("Symptoms: " + ", ".join(input_data.symptoms))
    if input_data.observations:
        query_parts.append("Observations: " + ", ".join(input_data.observations))
    full_query = ". ".join(part for part in query_parts if part)

    docs = protocol_service.retrieve(full_query, top_k=4)
    passages = [f"[{d.document_id} v{d.version} | {d.approval_status}] {d.passage}" for d in docs]
    references = list(dict.fromkeys(f"{d.document_id}: {d.title} (v{d.version})" for d in docs))
    top_score: Optional[float] = max((d.relevance_score for d in docs), default=None)

    return KnowledgeRetrievalOutput(
        retrieved_documents=docs,
        relevant_passages=passages,
        protocol_references=references,
        retrieval_confidence=top_score,
    )


@tool("medical_knowledge_retrieval", args_schema=MedicalRAGInput)
def medical_knowledge_retrieval_tool(
    clinical_question: str,
    symptoms: Optional[list[str]] = None,
    observations: Optional[list[str]] = None,
    protocol_category: str = "Emergency triage",
) -> dict:
    """Search approved emergency triage protocols and return grounded passages with citations."""
    result = run_medical_knowledge_retrieval(
        MedicalRAGInput(
            clinical_question=clinical_question,
            symptoms=symptoms or [],
            observations=observations or [],
            protocol_category=protocol_category,
        )
    )
    return result.model_dump()
