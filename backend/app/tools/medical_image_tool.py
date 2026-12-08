"""TOOL_03: Optional Medical Image Analyzer (MVP boundary with format validation)."""

from pathlib import Path
from typing import Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.models.triage import MedicalImageAnalysisOutput


SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".dcm", ".dicom"}


class MedicalImageInput(BaseModel):
    image_path: str = Field(..., description="Authorized path or reference to medical image")
    image_type: Literal["X-ray", "CT", "MRI", "Other"] = "X-ray"
    clinical_context: Optional[str] = None


def run_medical_image_analyzer(input_data: MedicalImageInput) -> MedicalImageAnalysisOutput:
    """Validate image modality/format and return safe preliminary imaging status.

    Note: In the MVP prototype, heavy MONAI/PyTorch inference models are intentionally
    decoupled; this tool validates image references, enforces safety disclaimers,
    and reports limitations cleanly without fabricating visual findings.
    """
    path = Path(input_data.image_path)
    ext = path.suffix.lower()

    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        return MedicalImageAnalysisOutput(
            image_type=input_data.image_type,
            candidate_findings=[],
            model_confidence=None,
            limitations=[f"Unsupported image extension '{ext or 'none'}'. Supported: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"],
            analysis_status="failed",
        )

    if not path.exists():
        return MedicalImageAnalysisOutput(
            image_type=input_data.image_type,
            candidate_findings=[],
            model_confidence=None,
            limitations=[
                "Image file not present on local server storage; automated CV model not executed.",
                "Radiology interpretation by a qualified clinician is required.",
            ],
            analysis_status="skipped",
        )

    return MedicalImageAnalysisOutput(
        image_type=input_data.image_type,
        candidate_findings=[
            f"{input_data.image_type} image validated ({path.name}); queued for qualified radiology/physician review."
        ],
        model_confidence=None,
        limitations=[
            "MVP prototype mode: no diagnostic CV inference model attached; never substitute for radiologist reading."
        ],
        analysis_status="completed",
    )


@tool("medical_image_analyzer", args_schema=MedicalImageInput)
def medical_image_analyzer_tool(
    image_path: str,
    image_type: Literal["X-ray", "CT", "MRI", "Other"] = "X-ray",
    clinical_context: Optional[str] = None,
) -> dict:
    """Analyze supported medical image references when available and clinically appropriate."""
    result = run_medical_image_analyzer(
        MedicalImageInput(
            image_path=image_path,
            image_type=image_type,
            clinical_context=clinical_context,
        )
    )
    return result.model_dump()
