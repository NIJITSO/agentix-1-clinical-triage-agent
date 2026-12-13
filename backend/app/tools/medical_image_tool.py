"""TOOL_03: Medical Image Analyzer (Preprocessing, DICOM/CT/MRI, Optional DenseNet-121, Honest Statuses)."""

from pathlib import Path
from typing import Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.models.triage import MedicalImageAnalysisOutput, ModelExecutionStatus
from app.services.medical_imaging_service import (
    imaging_model_runner,
    preprocess_medical_image,
    select_imaging_pipeline,
)

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".dcm", ".dicom"}


class MedicalImageInput(BaseModel):
    image_path: str = Field(..., description="Authorized path or reference to medical image")
    image_type: Literal["X-ray", "CT", "MRI", "Other"] = "X-ray"
    clinical_context: Optional[str] = None
    target_size: tuple[int, int] = (224, 224)
    preserve_rgb: bool = False
    ct_window_level: float = 40.0
    ct_window_width: float = 400.0


def run_medical_image_analyzer(input_data: MedicalImageInput) -> MedicalImageAnalysisOutput:
    """Validate image, run modality-specific preprocessing, and invoke CV model if genuinely loaded."""
    path = Path(input_data.image_path)
    ext = path.suffix.lower()
    pipeline_name = select_imaging_pipeline(input_data.image_type, input_data.clinical_context)

    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        return MedicalImageAnalysisOutput(
            image_type=input_data.image_type,
            selected_pipeline=pipeline_name,
            model_status=ModelExecutionStatus(
                model_identifier=pipeline_name,
                inference_status="unavailable",
                fallback_reason="Unsupported image format.",
            ),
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
            model_status=ModelExecutionStatus(
                model_identifier=pipeline_name,
                inference_status="unavailable",
                fallback_reason="Image file not present on local server storage.",
            ),
            requires_radiologist_review=True,
            limitations=[
                "Image file not present on local server storage; automated CV model not executed.",
                "Radiology interpretation by a qualified clinician is required.",
            ],
            analysis_status="skipped",
        )

    try:
        preprocessed = preprocess_medical_image(
            path,
            image_type=input_data.image_type,
            target_size=input_data.target_size,
            preserve_rgb=input_data.preserve_rgb,
            ct_window_level=input_data.ct_window_level,
            ct_window_width=input_data.ct_window_width,
        )
    except Exception as exc:
        return MedicalImageAnalysisOutput(
            image_type=input_data.image_type,
            selected_pipeline=pipeline_name,
            model_status=ModelExecutionStatus(
                model_identifier=pipeline_name,
                inference_status="failed",
                fallback_reason=f"Preprocessing failed: {exc}",
            ),
            requires_radiologist_review=True,
            limitations=[f"Image preprocessing / DICOM parsing failed: {exc}"],
            analysis_status="failed",
        )

    backend_used, predictions, top_conf, model_status = imaging_model_runner.run_inference(
        preprocessed=preprocessed,
        pipeline_name=pipeline_name,
    )

    limitations: list[str] = list(preprocessed.warnings or [])
    # Only findings at or above the screening threshold are shown as candidates
    above_threshold = [p for p in predictions if float(p.get("raw_score", 0.0)) >= 0.5]
    if above_threshold:
        candidate_findings = [
            f"{p['abnormality']} (raw uncalibrated score: {p['raw_score']:.2f})" for p in above_threshold
        ]
    else:
        candidate_findings = []
        if predictions:
            limitations.append(
                "No pathology reached the 0.50 screening threshold; this does not rule out disease."
            )
        else:
            limitations.append(
                f"Automated pathology inference did not run ({model_status.inference_status}: {model_status.fallback_reason})."
            )

    if model_status.inference_status == "completed":
        limitations.append(
            "Raw model scores are not calibrated clinical probabilities and require radiologist review."
        )

    return MedicalImageAnalysisOutput(
        image_type=input_data.image_type,
        selected_pipeline=pipeline_name,
        model_backend=backend_used,
        model_status=model_status,
        dicom_metadata=preprocessed.dicom_metadata,
        preprocessing_summary=preprocessed.preprocessing_summary,
        ct_windowing=preprocessed.ct_windowing,
        mri_metadata=preprocessed.mri_metadata,
        abnormality_predictions=predictions,
        candidate_findings=candidate_findings,
        heatmap_available=False,
        grad_cam_available=False,
        segmentation_status="unavailable",
        model_confidence=top_conf,
        requires_radiologist_review=True,
        pacs_study_uid=preprocessed.dicom_metadata.get("StudyInstanceUID"),
        limitations=limitations,
        analysis_status="completed",
    )


@tool("medical_image_analyzer", args_schema=MedicalImageInput)
def medical_image_analyzer_tool(
    image_path: str,
    image_type: Literal["X-ray", "CT", "MRI", "Other"] = "X-ray",
    clinical_context: Optional[str] = None,
) -> dict:
    """Preprocess medical images (PNG/JPEG/DICOM/CT/MRI), extract metadata, and run CV model when genuinely available."""
    result = run_medical_image_analyzer(
        MedicalImageInput(
            image_path=image_path,
            image_type=image_type,
            clinical_context=clinical_context,
        )
    )
    return result.model_dump()
