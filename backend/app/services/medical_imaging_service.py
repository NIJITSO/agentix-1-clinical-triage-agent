"""Medical image preprocessing (PNG/JPEG, DICOM, CT HU windowing, MRI z-score) and optional CV inference."""

import importlib.util
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageOps

from app.config import settings
from app.models.triage import ModelExecutionStatus

logger = logging.getLogger("agentix.imaging")


@dataclass
class PreprocessedImageResult:
    tensor: np.ndarray
    dicom_metadata: dict[str, Any]
    preprocessing_summary: dict[str, Any]
    ct_windowing: Optional[dict[str, Any]] = None
    mri_metadata: Optional[dict[str, Any]] = None
    warnings: list[str] | None = None
    model_input: Optional[np.ndarray] = None


def select_imaging_pipeline(image_type: str, clinical_context: Optional[str] = None) -> str:
    """Select intended imaging pipeline by modality and clinical task."""
    ctx = (clinical_context or "").lower()
    if "segment" in ctx or "lesion" in ctx or "tumor" in ctx:
        return "nnunet_segmentation"
    if image_type == "X-ray":
        return "densenet121_cxr"
    if image_type == "CT":
        return "ct_volumetric_model"
    if image_type == "MRI":
        return "mri_sequence_model"
    return "general_imaging_model"


def _compute_edge_sharpness_proxy(gray_2d: np.ndarray) -> float:
    if gray_2d.shape[0] < 3 or gray_2d.shape[1] < 3:
        return 0.0
    dx = np.diff(gray_2d, axis=1)
    dy = np.diff(gray_2d, axis=0)
    return round(float(0.5 * (np.mean(np.abs(dx)) + np.mean(np.abs(dy)))), 4)


def _preprocess_standard_image(
    path: Path,
    *,
    target_size: tuple[int, int] = (224, 224),
    preserve_rgb: bool = False,
) -> PreprocessedImageResult:
    """Validate, verify corruption, correct EXIF, preserve aspect ratio (pad), and normalize PNG/JPEG."""
    # Verify file is not corrupted before full decode
    with Image.open(path) as probe:
        probe.verify()

    warnings = []
    intensity_window = None
    with Image.open(path) as img:
        transposed = ImageOps.exif_transpose(img)
        orientation_corrected = transposed is not img
        orig_w, orig_h = transposed.size
        orig_mode = transposed.mode

        # Pillow's direct conversion to L or RGB clips integer samples above 255.
        if orig_mode == "I" or orig_mode.startswith("I;16"):
            pixels = np.asarray(transposed, dtype=np.float32)
            low, high = np.percentile(pixels, (0.5, 99.5))
            if low == high:
                low, high = pixels.min(), pixels.max()
            if low == high:
                scaled = np.zeros_like(pixels, dtype=np.uint8)
                warnings.append("The grayscale image has no intensity variation.")
            else:
                scaled = np.rint(np.clip((pixels - low) / (high - low), 0, 1) * 255).astype(np.uint8)
            intensity_window = [float(low), float(high)]
            transposed = Image.fromarray(scaled)

        if preserve_rgb:
            converted = transposed.convert("RGB")
            padded = ImageOps.pad(converted, target_size, method=Image.Resampling.BILINEAR, color=(0, 0, 0))
            tensor = np.asarray(padded, dtype=np.float32) / 255.0
            gray_for_metrics = np.mean(tensor, axis=-1)
            channels = 3
            model_input = np.asarray(converted.convert("L"), dtype=np.float32) / 255.0
        else:
            converted = transposed.convert("L")
            padded = ImageOps.pad(converted, target_size, method=Image.Resampling.BILINEAR, color=0)
            tensor = np.asarray(padded, dtype=np.float32) / 255.0
            gray_for_metrics = tensor
            channels = 1
            model_input = np.asarray(converted, dtype=np.float32) / 255.0

    clipping_frac = float(np.mean((gray_for_metrics <= 0.01) | (gray_for_metrics >= 0.99)))
    summary = {
        "pipeline": "standard_2d_aspect_preserved",
        "original_dimensions": [int(orig_w), int(orig_h)],
        "original_mode": orig_mode,
        "resized_dimensions": [int(target_size[0]), int(target_size[1])],
        "channels": channels,
        "aspect_ratio_preserved": True,
        "normalized_range": [round(float(np.min(tensor)), 4), round(float(np.max(tensor)), 4)],
        "mean_intensity": round(float(np.mean(gray_for_metrics)), 4),
        "std_intensity": round(float(np.std(gray_for_metrics)), 4),
        "clipping_fraction": round(clipping_frac, 4),
        "edge_sharpness_proxy": _compute_edge_sharpness_proxy(gray_for_metrics),
        "orientation_corrected": orientation_corrected,
        "photometric_inverted": False,
    }
    if intensity_window is not None:
        summary["grayscale_intensity_window"] = intensity_window
    return PreprocessedImageResult(
        tensor=tensor, dicom_metadata={}, preprocessing_summary=summary,
        warnings=warnings or None, model_input=model_input,
    )


def _preprocess_dicom(
    path: Path,
    *,
    image_type: str,
    target_size: tuple[int, int] = (224, 224),
    ct_window_level: float = 40.0,
    ct_window_width: float = 400.0,
) -> PreprocessedImageResult:
    """Decode DICOM (without exposing PHI), apply slope/intercept, padding, VOI LUT, and modality-specific normalization."""
    import pydicom
    from pydicom.pixels import apply_voi_lut

    ds = pydicom.dcmread(str(path))
    modality = str(getattr(ds, "Modality", image_type)).upper()
    warnings: list[str] = []

    # Scrubbed technical/structural DICOM metadata (no PatientName, PatientID, DOB)
    num_frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
    pixel_spacing = [float(x) for x in getattr(ds, "PixelSpacing", [])] if hasattr(ds, "PixelSpacing") else None
    slice_thickness = float(getattr(ds, "SliceThickness", 0.0)) if hasattr(ds, "SliceThickness") else None

    dicom_meta: dict[str, Any] = {
        "Modality": modality,
        "StudyInstanceUID": str(getattr(ds, "StudyInstanceUID", "")) or None,
        "SeriesInstanceUID": str(getattr(ds, "SeriesInstanceUID", "")) or None,
        "SOPInstanceUID": str(getattr(ds, "SOPInstanceUID", "")) or None,
        "ViewPosition": str(getattr(ds, "ViewPosition", "")) or None,
        "BodyPartExamined": str(getattr(ds, "BodyPartExamined", "")) or None,
        "PatientOrientation": [str(x) for x in getattr(ds, "PatientOrientation", [])] if hasattr(ds, "PatientOrientation") else None,
        "ImageOrientationPatient": [float(x) for x in getattr(ds, "ImageOrientationPatient", [])] if hasattr(ds, "ImageOrientationPatient") else None,
        "PhotometricInterpretation": str(getattr(ds, "PhotometricInterpretation", "")) or None,
        "PixelSpacing": pixel_spacing,
        "SliceThickness": slice_thickness,
        "NumberOfFrames": num_frames,
        "Rows": int(getattr(ds, "Rows", 0)) or None,
        "Columns": int(getattr(ds, "Columns", 0)) or None,
    }

    try:
        raw_arr = ds.pixel_array
    except Exception as exc:
        raise RuntimeError(
            f"Unable to decode DICOM pixel data (TransferSyntax={getattr(ds.file_meta, 'TransferSyntaxUID', 'unknown')}): {exc}"
        ) from exc

    # Handle multi-frame DICOM by taking middle frame for 2D preview while recording frame count
    arr = raw_arr.astype(np.float32)
    if arr.ndim == 3 and num_frames > 1:
        arr = arr[arr.shape[0] // 2]
    elif arr.ndim == 3:
        arr = np.mean(arr, axis=-1)

    # PixelPaddingValue masking
    padding_val = getattr(ds, "PixelPaddingValue", None)
    if padding_val is not None:
        arr = np.where(arr == float(padding_val), np.min(arr), arr)

    photometric = str(getattr(ds, "PhotometricInterpretation", "")).upper()
    photometric_inverted = False
    ct_windowing_info: Optional[dict[str, Any]] = None
    mri_info: Optional[dict[str, Any]] = None

    # Modality-specific pipelines
    if modality == "CT" or image_type == "CT":
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        hu_arr = arr * slope + intercept
        low_hu = ct_window_level - ct_window_width / 2.0
        high_hu = ct_window_level + ct_window_width / 2.0
        windowed = np.clip((hu_arr - low_hu) / (high_hu - low_hu), 0.0, 1.0)
        ct_windowing_info = {
            "hounsfield_units_applied": True,
            "rescale_slope": slope,
            "rescale_intercept": intercept,
            "window_level": ct_window_level,
            "window_width": ct_window_width,
            "hu_range_observed": [round(float(np.min(hu_arr)), 1), round(float(np.max(hu_arr)), 1)],
        }
        norm_2d = windowed
        pipeline_label = "ct_hounsfield_windowing"
    elif modality in ("MR", "MRI") or image_type == "MRI":
        seq = str(getattr(ds, "ScanningSequence", "")) or None
        series_desc = str(getattr(ds, "SeriesDescription", "")) or None
        tr = float(getattr(ds, "RepetitionTime", 0.0)) if hasattr(ds, "RepetitionTime") else None
        te = float(getattr(ds, "EchoTime", 0.0)) if hasattr(ds, "EchoTime") else None
        if not seq and not series_desc:
            warnings.append("Missing MRI sequence metadata (ScanningSequence / SeriesDescription).")
        mri_info = {
            "SeriesDescription": series_desc,
            "ScanningSequence": seq,
            "RepetitionTime_ms": tr,
            "EchoTime_ms": te,
            "normalization": "sequence_z_score_clipped",
        }
        mean_v, std_v = float(np.mean(arr)), float(np.std(arr))
        z = (arr - mean_v) / std_v if std_v > 1e-6 else np.zeros_like(arr)
        norm_2d = np.clip((z + 3.0) / 6.0, 0.0, 1.0)
        pipeline_label = "mri_sequence_zscore"
    else:
        # X-ray / CR / DX: Rescale + VOI LUT + MONOCHROME1/2
        if hasattr(ds, "WindowCenter") and hasattr(ds, "WindowWidth"):
            try:
                voi = apply_voi_lut(raw_arr, ds).astype(np.float32)
                if voi.ndim == 3:
                    voi = voi[0]
                arr = voi
            except Exception:
                pass
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept
        if photometric == "MONOCHROME1":
            arr = np.max(arr) - arr
            photometric_inverted = True
        min_v, max_v = float(np.min(arr)), float(np.max(arr))
        norm_2d = (arr - min_v) / (max_v - min_v) if max_v > min_v else np.zeros_like(arr)
        pipeline_label = "xray_dicom_voi_normalized"

    orig_h, orig_w = norm_2d.shape[:2]
    pil_img = Image.fromarray((np.clip(norm_2d, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    padded = ImageOps.pad(pil_img, target_size, method=Image.Resampling.BILINEAR, color=0)
    tensor = np.asarray(padded, dtype=np.float32) / 255.0

    summary = {
        "pipeline": pipeline_label,
        "original_dimensions": [int(orig_w), int(orig_h)],
        "resized_dimensions": [int(target_size[0]), int(target_size[1])],
        "channels": 1,
        "aspect_ratio_preserved": True,
        "normalized_range": [round(float(np.min(tensor)), 4), round(float(np.max(tensor)), 4)],
        "mean_intensity": round(float(np.mean(tensor)), 4),
        "std_intensity": round(float(np.std(tensor)), 4),
        "clipping_fraction": round(float(np.mean((tensor <= 0.01) | (tensor >= 0.99))), 4),
        "edge_sharpness_proxy": _compute_edge_sharpness_proxy(tensor),
        "orientation_corrected": False,
        "photometric_inverted": photometric_inverted,
    }
    return PreprocessedImageResult(
        tensor=tensor,
        dicom_metadata=dicom_meta,
        preprocessing_summary=summary,
        ct_windowing=ct_windowing_info,
        mri_metadata=mri_info,
        warnings=warnings or None,
        model_input=norm_2d,
    )


def preprocess_medical_image(
    path: Path,
    *,
    image_type: str = "X-ray",
    target_size: tuple[int, int] = (224, 224),
    preserve_rgb: bool = False,
    ct_window_level: float = 40.0,
    ct_window_width: float = 400.0,
) -> PreprocessedImageResult:
    """Dispatch to DICOM or PNG/JPEG preprocessing with aspect-ratio preservation."""
    ext = path.suffix.lower()
    if ext in (".dcm", ".dicom"):
        return _preprocess_dicom(
            path,
            image_type=image_type,
            target_size=target_size,
            ct_window_level=ct_window_level,
            ct_window_width=ct_window_width,
        )
    return _preprocess_standard_image(path, target_size=target_size, preserve_rgb=preserve_rgb)


def chest_xray_input_issue(image: PreprocessedImageResult) -> str | None:
    """Reject obvious non-radiographs or unsupported inputs before inference."""
    metadata = image.dicom_metadata
    if metadata:
        modality = str(metadata.get("Modality") or "").strip().upper()
        body_part = str(metadata.get("BodyPartExamined") or "").strip().upper()
        view = str(metadata.get("ViewPosition") or "").strip().upper()
        if modality not in {"CR", "DX"} or metadata.get("NumberOfFrames", 1) != 1:
            return "Expected a single-frame CR or DX radiograph."
        if body_part and body_part not in {"CHEST", "THORAX", "LUNG", "LUNGS"}:
            return "DICOM metadata lists a body part other than the chest."
        if view and view not in {"AP", "PA"}:
            return "The chest X-ray model accepts frontal AP or PA views."

    pixels = image.model_input if image.model_input is not None else image.tensor
    if pixels.ndim != 2 or min(pixels.shape) < 64 or not np.isfinite(pixels).all():
        return "Expected a usable grayscale radiograph of at least 64 × 64 pixels."
    y = np.linspace(0, pixels.shape[0] - 1, 64, dtype=int)
    x = np.linspace(0, pixels.shape[1] - 1, 64, dtype=int)
    sample = pixels[np.ix_(y, x)]
    # A flat field or row/column intensity ramp contains no usable image structure.
    residual = sample - sample.mean(axis=0) - sample.mean(axis=1, keepdims=True) + sample.mean()
    if float(sample.std()) < 0.02 or float(np.mean(np.abs(residual))) < 0.012:
        return "The image has insufficient structural variation for chest X-ray screening."
    return None


class MedicalImagingModelRunner:
    """Lazy loader & honest inference runner for optional DenseNet-121 / CT / MRI / nnU-Net models."""

    def __init__(self) -> None:
        self._cxr_model: Any = None
        self._cxr_labels: list[str] = []
        self._cxr_device: str = "cpu"
        self._cxr_checked: bool = False
        self._cxr_loaded: bool = False
        self._cxr_load_ms: Optional[float] = None
        self._cxr_error: Optional[str] = None

    @staticmethod
    def _prepare_model_input(preprocessed: PreprocessedImageResult) -> np.ndarray:
        """Return the full-resolution grayscale image scaled to 0..1 (pre-resize)."""
        base = preprocessed.model_input if preprocessed.model_input is not None else preprocessed.tensor
        arr = np.asarray(base, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr.mean(axis=-1)
        return arr

    @staticmethod
    def _cxr_deps_installed() -> bool:
        return (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("torchxrayvision") is not None
        )

    def run_inference(
        self,
        *,
        preprocessed: PreprocessedImageResult,
        pipeline_name: str,
    ) -> tuple[str, list[dict[str, Any]], Optional[float], ModelExecutionStatus]:
        """Execute CV model inference when genuinely installed, weighted, and loaded."""
        if pipeline_name in ("ct_volumetric_model", "mri_sequence_model", "nnunet_segmentation", "general_imaging_model"):
            reason = (
                f"Pipeline '{pipeline_name}' has no trained model weights or runtime configured."
            )
            return (
                "preprocessing_only",
                [],
                None,
                ModelExecutionStatus(
                    model_identifier=pipeline_name,
                    model_configured=False,
                    dependencies_installed=False,
                    weights_available=False,
                    model_loaded=False,
                    device="cpu",
                    inference_status="unavailable",
                    fallback_reason=reason,
                ),
            )

        # Chest X-ray DenseNet-121 via torchxrayvision
        checkpoint = settings.imaging_checkpoint
        deps_ok = self._cxr_deps_installed()

        if not settings.enable_imaging_models:
            return (
                "preprocessing_only",
                [],
                None,
                ModelExecutionStatus(
                    model_identifier=checkpoint,
                    model_configured=False,
                    dependencies_installed=deps_ok,
                    weights_available=False,
                    model_loaded=False,
                    device="cpu",
                    inference_status="disabled",
                    fallback_reason="AGENTIX_ENABLE_IMAGING_MODELS is false.",
                ),
            )

        if not deps_ok:
            return (
                "preprocessing_only",
                [],
                None,
                ModelExecutionStatus(
                    model_identifier=checkpoint,
                    model_configured=True,
                    dependencies_installed=False,
                    weights_available=False,
                    model_loaded=False,
                    device="cpu",
                    inference_status="unavailable",
                    fallback_reason="Optional imaging dependencies ('torch', 'torchxrayvision') are not installed.",
                ),
            )

        issue = chest_xray_input_issue(preprocessed)
        if issue:
            return (
                "preprocessing_only", [], None,
                ModelExecutionStatus(
                    model_identifier=checkpoint,
                    model_configured=True,
                    dependencies_installed=True,
                    inference_status="unavailable",
                    fallback_reason=issue,
                ),
            )

        try:
            import torch  # type: ignore
            import torchvision  # type: ignore
            import torchxrayvision as xrv  # type: ignore

            if not self._cxr_checked:
                self._cxr_checked = True
                load_start = time.perf_counter()
                self._cxr_device = "cuda" if torch.cuda.is_available() else "cpu"
                self._cxr_model = xrv.models.DenseNet(weights=checkpoint)
                self._cxr_model.eval()
                self._cxr_model.to(self._cxr_device)
                self._cxr_labels = list(getattr(self._cxr_model, "pathologies", []))
                self._cxr_load_ms = round((time.perf_counter() - load_start) * 1000.0, 2)
                self._cxr_loaded = True

            if not self._cxr_loaded or self._cxr_model is None:
                raise RuntimeError(self._cxr_error or "DenseNet-121 model failed to load.")

            # Same preprocessing as the model card: [-1024, 1024] range, center crop, resize to 224
            arr = self._prepare_model_input(preprocessed)
            arr = xrv.datasets.normalize(arr, 1)
            arr = arr[None, ...]  # add the channel axis the xrv transforms expect
            transform = torchvision.transforms.Compose(
                [xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(224)]
            )
            arr = transform(arr)

            t0 = time.perf_counter()
            inp = torch.from_numpy(arr).float().to(self._cxr_device)
            inp = inp.unsqueeze(0)
            with torch.no_grad():
                preds = self._cxr_model(inp)[0].detach().cpu().numpy()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            all_scores = sorted(
                [
                    {"abnormality": label, "raw_score": round(float(prob), 4)}
                    for label, prob in zip(self._cxr_labels, preds)
                    if label
                ],
                key=lambda x: x["raw_score"],
                reverse=True,
            )
            predictions = all_scores[:5]
            top_score = all_scores[0]["raw_score"] if all_scores else None
            return (
                f"torchxrayvision:{checkpoint}",
                predictions,
                top_score,
                ModelExecutionStatus(
                    model_identifier=checkpoint,
                    model_configured=True,
                    dependencies_installed=True,
                    weights_available=True,
                    model_loaded=True,
                    device=self._cxr_device,
                    inference_status="completed",
                    inference_duration_ms=elapsed_ms,
                    load_duration_ms=self._cxr_load_ms,
                    model_labels=self._cxr_labels,
                ),
            )
        except Exception as exc:
            self._cxr_loaded = False
            self._cxr_error = f"DenseNet-121 loading/inference failed: {exc}"
            logger.warning("%s", self._cxr_error)
            return (
                "preprocessing_only",
                [],
                None,
                ModelExecutionStatus(
                    model_identifier=checkpoint,
                    model_configured=True,
                    dependencies_installed=True,
                    weights_available=False,
                    model_loaded=False,
                    device=self._cxr_device,
                    inference_status="failed",
                    fallback_reason=self._cxr_error,
                ),
            )


imaging_model_runner = MedicalImagingModelRunner()
