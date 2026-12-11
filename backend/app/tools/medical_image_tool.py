"""TOOL_03: Medical Image Analyzer (Preprocessing, DICOM Metadata, Task-Routed CV Pipeline)."""

from pathlib import Path
from typing import Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.models.triage import MedicalImageAnalysisOutput
from app.services.medical_imaging_service import (
    preprocess_medical_image,
    run_cv_inference_if_available,
    select_imaging_pipeline,
)

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".dcm", ".dicom"}


class MedicalImageInput(BaseModel):
    image_path: str = Field(..., description="Authorized path or reference to medical image")
    image_type: Literal["X-ray", "CT", "MRI", "Other"] = "X-ray"
    clinical_context: Optional[str] = None


def run_medical_image_analyzer(input_data: MedicalImageInput) -> MedicalImageAnalysisOutput:
    """Validate image, run preprocessing/DICOM extraction, and invoke CV pipeline if available."""
    path = Path(input_data.image_path)
    ext = path.suffix.lower()
    pipeline_name = select_imaging_pipeline(input_data.image_type, input_data.clinical_context)

    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        return MedicalImageAnalysisOutput(
            image_type=input_data.image_type,
            selected_pipeline=pipeline_name,
            candidate_findings=[],
            model_confidence=None,
            requires_radiologist_review=True,
            limitations=[
                f"Unsupported image extension '{ext or 'none'}'. Supported: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"
            ],
            analysis_status="failed",
        )

    if not path.exists():
        return MedicalImageAnalysisOutput(
            image_type=input_data.image_type,
            selected_pipeline=pipeline_name,
            candidate_findings=[],
            model_confidence=None,
            requires_radiologist_review=True,
            limitations=[
                "Image file not present on local server storage; automated CV model not executed.",
                "Radiology interpretation by a qualified clinician is required.",
            ],
            analysis_status="skipped",
        )

    try:
        preprocessed = preprocess_medical_image(path)
    except Exception as exc:
        return MedicalImageAnalysisOutput(
            image_type=input_data.image_type,
            selected_pipeline=pipeline_name,
            candidate_findings=[],
            model_confidence=None,
            requires_radiologist_review=True,
            limitations=[f"Image preprocessing / DICOM parsing failed: {exc}"],
            analysis_status="failed",
        )

    backend_used, predictions, top_conf = run_cv_inference_if_available(
        preprocessed=preprocessed,
        pipeline_name=pipeline_name,
    )

    candidate_findings = [
        f"{p['abnormality']} (probability: {p['probability']:.2f})" for p in predictions
    ]
    limitations: list[str] = []
    if not predictions:
        candidate_findings = [
            f"{input_data.image_type} image preprocessed ({path.name}, normalized 224x224); queued for radiologist reading."
        ]
        limitations.append(
            f"CV inference weights not active ({backend_used}); no automated pathology classification performed."
        )

    return MedicalImageAnalysisOutput(
        image_type=input_data.image_type,
        selected_pipeline=pipeline_name,
        model_backend=backend_used,
        dicom_metadata=preprocessed.dicom_metadata,
        preprocessing_summary=preprocessed.preprocessing_summary,
        abnormality_predictions=predictions,
        candidate_findings=candidate_findings,
        heatmap_available=False,
        model_confidence=top_conf,
        requires_radiologist_review=True,
        limitations=limitations,
        analysis_status="completed",
    )


@tool("medical_image_analyzer", args_schema=MedicalImageInput)
def medical_image_analyzer_tool(
    image_path: str,
    image_type: Literal["X-ray", "CT", "MRI", "Other"] = "X-ray",
    clinical_context: Optional[str] = None,
) -> dict:
    """Preprocess medical images (PNG/JPEG/DICOM), extract metadata, and run CV pipeline when configured."""
    result = run_medical_image_analyzer(
        MedicalImageInput(
            image_path=image_path,
            image_type=image_type,
            clinical_context=clinical_context,
        )
    )
    return result.model_dump()
