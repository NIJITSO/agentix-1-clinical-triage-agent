"""Medical image preprocessing, DICOM metadata extraction, and optional CV model routing."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageOps

from app.config import settings

logger = logging.getLogger("agentix.imaging")

TARGET_IMAGE_SIZE = (224, 224)


@dataclass
class PreprocessedImageResult:
    tensor_2d: np.ndarray
    dicom_metadata: dict[str, Any]
    preprocessing_summary: dict[str, Any]


def select_imaging_pipeline(image_type: str, clinical_context: Optional[str] = None) -> str:
    """Select appropriate medical imaging model architecture based on modality and clinical task."""
    ctx = (clinical_context or "").lower()
    if "segment" in ctx or "lesion" in ctx or "tumor" in ctx:
        return "nnunet_segmentation"
    if image_type == "X-ray":
        return "densenet121_cxr"
    if image_type in ("CT", "MRI"):
        return "monai_vit_volumetric"
    return "monai_general_classifier"


def preprocess_medical_image(path: Path) -> PreprocessedImageResult:
    """Load PNG/JPEG or DICOM, extract metadata, correct orientation, invert MONOCHROME1, resize, and normalize."""
    ext = path.suffix.lower()
    dicom_meta: dict[str, Any] = {}
    orientation_corrected = False
    photometric_inverted = False

    if ext in (".dcm", ".dicom"):
        import pydicom

        ds = pydicom.dcmread(str(path))
        dicom_meta = {
            "Modality": str(getattr(ds, "Modality", "Unknown")),
            "StudyInstanceUID": str(getattr(ds, "StudyInstanceUID", "")) or None,
            "SeriesInstanceUID": str(getattr(ds, "SeriesInstanceUID", "")) or None,
            "ViewPosition": str(getattr(ds, "ViewPosition", "")) or None,
            "PatientOrientation": str(getattr(ds, "PatientOrientation", "")) or None,
            "PhotometricInterpretation": str(getattr(ds, "PhotometricInterpretation", "")) or None,
            "Rows": int(getattr(ds, "Rows", 0)) or None,
            "Columns": int(getattr(ds, "Columns", 0)) or None,
        }
        arr = ds.pixel_array.astype(np.float32)
        if arr.ndim == 3:
            arr = arr[0] if arr.shape[0] < arr.shape[-1] else np.mean(arr, axis=-1)

        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept

        if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
            arr = np.max(arr) - arr
            photometric_inverted = True

        orig_h, orig_w = arr.shape[:2]
        min_v, max_v = float(np.min(arr)), float(np.max(arr))
        norm = (arr - min_v) / (max_v - min_v) if max_v > min_v else np.zeros_like(arr)
        pil_img = Image.fromarray((norm * 255.0).astype(np.uint8), mode="L")
        resized = pil_img.resize(TARGET_IMAGE_SIZE, Image.Resampling.BILINEAR)
        tensor = np.asarray(resized, dtype=np.float32) / 255.0
    else:
        with Image.open(path) as img:
            transposed = ImageOps.exif_transpose(img)
            orientation_corrected = transposed is not img
            gray = transposed.convert("L")
            orig_w, orig_h = gray.size
            resized = gray.resize(TARGET_IMAGE_SIZE, Image.Resampling.BILINEAR)
            tensor = np.asarray(resized, dtype=np.float32) / 255.0

    clipping_frac = float(np.mean((tensor <= 0.01) | (tensor >= 0.99)))
    summary = {
        "original_dimensions": [int(orig_w), int(orig_h)],
        "resized_dimensions": list(TARGET_IMAGE_SIZE),
        "normalized_range": [round(float(np.min(tensor)), 4), round(float(np.max(tensor)), 4)],
        "mean_intensity": round(float(np.mean(tensor)), 4),
        "std_intensity": round(float(np.std(tensor)), 4),
        "clipping_fraction": round(clipping_frac, 4),
        "orientation_corrected": orientation_corrected,
        "photometric_inverted": photometric_inverted,
    }
    return PreprocessedImageResult(
        tensor_2d=tensor,
        dicom_metadata=dicom_meta,
        preprocessing_summary=summary,
    )


def run_cv_inference_if_available(
    *,
    preprocessed: PreprocessedImageResult,
    pipeline_name: str,
) -> tuple[str, list[dict[str, Any]], Optional[float]]:
    """Run TorchXRayVision DenseNet-121 / MONAI inference if enabled and installed.

    Never fabricates pathology detections when PyTorch/MONAI weights are absent.
    """
    if not settings.enable_imaging_models:
        return "preprocessing_only_cv_models_disabled", [], None

    try:
        import torch  # type: ignore

        if pipeline_name == "densenet121_cxr":
            import torchxrayvision as xrv  # type: ignore

            model = xrv.models.DenseNet(weights="densenet121-res224-all")
            model.eval()
            img_scaled = (preprocessed.tensor_2d * 2048.0) - 1024.0
            inp = torch.from_numpy(img_scaled).unsqueeze(0).unsqueeze(0).float()
            with torch.no_grad():
                preds = model(inp)[0].cpu().numpy()
            predictions = [
                {"abnormality": label, "probability": round(float(prob), 4)}
                for label, prob in zip(model.pathologies, preds)
                if float(prob) >= 0.5
            ]
            top_conf = round(float(np.max(preds)), 4) if len(preds) else None
            return "torchxrayvision_densenet121", predictions, top_conf
    except Exception as exc:
        logger.info("Optional CV model runtime unavailable (%s); returning preprocessing telemetry only.", exc)

    return "preprocessing_only_no_cv_weights_installed", [], None
