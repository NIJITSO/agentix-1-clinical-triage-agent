"""Comprehensive tests for TOOL_03: Preprocessing, DICOM/CT/MRI, DenseNet-121, Upload Limits, and PACS DICOMweb."""

import sys
import types

import numpy as np
import pydicom
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from httpx import ASGITransport, AsyncClient
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from app.config import settings
from app.main import app
from app.services.medical_imaging_service import (
    MedicalImagingModelRunner,
    preprocess_medical_image,
    select_imaging_pipeline,
)
from app.services.pacs_service import PACSClient
from app.tools.medical_image_tool import MedicalImageInput, run_medical_image_analyzer


def _apply_steps(steps, arr):
    for step in steps:
        arr = step(arr)
    return arr


def _create_synthetic_dicom(
    path,
    *,
    modality: str = "CR",
    photometric: str = "MONOCHROME1",
    slope: float = 1.0,
    intercept: float = 0.0,
    extra_tags: dict | None = None,
) -> None:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.Modality = modality
    ds.StudyInstanceUID = "1.2.826.0.1.3680043.8.498.1"
    ds.SeriesInstanceUID = "1.2.826.0.1.3680043.8.498.2"
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.PhotometricInterpretation = photometric
    ds.RescaleSlope = slope
    ds.RescaleIntercept = intercept
    ds.SamplesPerPixel = 1
    ds.Rows = 64
    ds.Columns = 64
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    for k, v in (extra_tags or {}).items():
        setattr(ds, k, v)
    arr = np.linspace(0, 2000, 64 * 64, dtype=np.uint16).reshape((64, 64))
    ds.PixelData = arr.tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def test_png_jpeg_aspect_ratio_exif_and_corrupted(tmp_path):
    # Rectangular PNG (400x200) -> aspect-ratio preserved inside 256x256
    rect_png = tmp_path / "rect.png"
    Image.fromarray(np.full((200, 400), 180, dtype=np.uint8), mode="L").save(rect_png)
    out = run_medical_image_analyzer(
        MedicalImageInput(image_path=str(rect_png), image_type="X-ray", target_size=(256, 256))
    )
    assert out.analysis_status == "completed"
    assert out.preprocessing_summary["aspect_ratio_preserved"] is True
    assert out.preprocessing_summary["resized_dimensions"] == [256, 256]

    # Valid JPEG
    jpg = tmp_path / "scan.jpg"
    Image.fromarray(np.full((120, 120, 3), 140, dtype=np.uint8), mode="RGB").save(jpg)
    out_jpg = run_medical_image_analyzer(
        MedicalImageInput(image_path=str(jpg), image_type="Other", preserve_rgb=True)
    )
    assert out_jpg.analysis_status == "completed"
    assert out_jpg.preprocessing_summary["channels"] == 3

    # Corrupted image file
    bad_img = tmp_path / "corrupt.png"
    bad_img.write_bytes(b"not-a-valid-png")
    out_bad = run_medical_image_analyzer(MedicalImageInput(image_path=str(bad_img), image_type="X-ray"))
    assert out_bad.analysis_status == "failed"


@pytest.mark.parametrize("preserve_rgb", [False, True])
def test_16_bit_png_preserves_grayscale_contrast(tmp_path, preserve_rgb):
    image_path = tmp_path / "high_bit.png"
    pixels = np.tile(np.array([1000, 2000, 3000, 4000, 5000], dtype=np.uint16), (5, 1))
    Image.fromarray(pixels).save(image_path)

    result = preprocess_medical_image(
        image_path, image_type="X-ray", target_size=(5, 5), preserve_rgb=preserve_rgb
    )

    expected = np.tile(np.array([0, 64, 128, 191, 255]) / 255, (5, 1))
    np.testing.assert_allclose(result.model_input, expected)
    if preserve_rgb:
        np.testing.assert_allclose(result.tensor, np.repeat(expected[..., None], 3, axis=2))
    else:
        np.testing.assert_allclose(result.tensor, expected)
    assert result.preprocessing_summary["grayscale_intensity_window"] == [1000, 5000]


@pytest.mark.parametrize("has_signal", [False, True])
def test_16_bit_png_handles_collapsed_percentile_window(tmp_path, has_signal):
    image_path = tmp_path / "narrow.png"
    pixels = np.full((32, 32), 4096, dtype=np.uint16)
    if has_signal:
        pixels[15, 15] = 8192
    Image.fromarray(pixels).save(image_path)

    result = preprocess_medical_image(image_path, image_type="X-ray", target_size=(32, 32))

    assert result.model_input[0, 0] == 0
    assert result.model_input[15, 15] == int(has_signal)
    assert bool(result.warnings) is not has_signal


def test_dicom_monochrome1_monochrome2_ct_and_mri_pipelines(tmp_path):
    # MONOCHROME1 X-ray
    cxr_m1 = tmp_path / "m1.dcm"
    _create_synthetic_dicom(cxr_m1, modality="CR", photometric="MONOCHROME1", extra_tags={"ViewPosition": "PA"})
    out_m1 = run_medical_image_analyzer(MedicalImageInput(image_path=str(cxr_m1), image_type="X-ray"))
    assert out_m1.preprocessing_summary["photometric_inverted"] is True
    assert out_m1.dicom_metadata["ViewPosition"] == "PA"

    # MONOCHROME2 X-ray
    cxr_m2 = tmp_path / "m2.dcm"
    _create_synthetic_dicom(cxr_m2, modality="DX", photometric="MONOCHROME2")
    out_m2 = run_medical_image_analyzer(MedicalImageInput(image_path=str(cxr_m2), image_type="X-ray"))
    assert out_m2.preprocessing_summary["photometric_inverted"] is False

    # CT Hounsfield Unit windowing & unavailable CT model status
    ct_dcm = tmp_path / "ct.dcm"
    _create_synthetic_dicom(ct_dcm, modality="CT", photometric="MONOCHROME2", slope=1.0, intercept=-1024.0)
    out_ct = run_medical_image_analyzer(
        MedicalImageInput(image_path=str(ct_dcm), image_type="CT", ct_window_level=-600.0, ct_window_width=1500.0)
    )
    assert out_ct.ct_windowing is not None
    assert out_ct.ct_windowing["hounsfield_units_applied"] is True
    assert out_ct.ct_windowing["hu_range_observed"][0] == -1024.0
    assert out_ct.model_status.inference_status == "unavailable"
    assert out_ct.candidate_findings == []

    # MRI sequence metadata + z-score normalization + missing sequence warning
    mri_dcm = tmp_path / "mri.dcm"
    _create_synthetic_dicom(mri_dcm, modality="MR", photometric="MONOCHROME2")
    out_mri = run_medical_image_analyzer(MedicalImageInput(image_path=str(mri_dcm), image_type="MRI"))
    assert out_mri.mri_metadata is not None
    assert out_mri.mri_metadata["normalization"] == "sequence_z_score_clipped"
    assert any("Missing MRI sequence metadata" in w for w in out_mri.limitations)
    assert out_mri.model_status.inference_status == "unavailable"

    # nnU-Net segmentation unavailable
    assert select_imaging_pipeline("MRI", "Lesion segmentation") == "nnunet_segmentation"
    out_seg = run_medical_image_analyzer(
        MedicalImageInput(image_path=str(mri_dcm), image_type="MRI", clinical_context="Lesion segmentation")
    )
    assert out_seg.segmentation_status == "unavailable"
    assert out_seg.model_status.inference_status == "unavailable"


def test_densenet_model_status_and_mocked_inference(monkeypatch, tmp_path):
    img_path = tmp_path / "cxr.png"
    img_array = np.zeros((224, 224), dtype=np.uint8)
    img_array[40:160, 65:165] = 180
    Image.fromarray(img_array).save(img_path)

    # 1. Disabled
    monkeypatch.setattr(settings, "enable_imaging_models", False)
    out_dis = run_medical_image_analyzer(MedicalImageInput(image_path=str(img_path), image_type="X-ray"))
    assert out_dis.model_status.inference_status == "disabled"

    # 2. Dependencies missing
    monkeypatch.setattr(settings, "enable_imaging_models", True)
    monkeypatch.setattr(MedicalImagingModelRunner, "_cxr_deps_installed", staticmethod(lambda: False))
    out_nodep = run_medical_image_analyzer(MedicalImageInput(image_path=str(img_path), image_type="X-ray"))
    assert out_nodep.model_status.inference_status == "unavailable"

    # 3. Simulated DenseNet-121 inference when dependencies & weights are available
    monkeypatch.setattr(MedicalImagingModelRunner, "_cxr_deps_installed", staticmethod(lambda: True))
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.no_grad = lambda: __import__("contextlib").nullcontext()

    class _FakeTensor:
        def __init__(self, arr):
            self.arr = arr
        def unsqueeze(self, _):
            return self
        def float(self):
            return self
        def to(self, _):
            return self
        def detach(self):
            return self
        def cpu(self):
            return self
        def numpy(self):
            return self.arr

    fake_torch.from_numpy = lambda arr: _FakeTensor(arr)

    class _FakeDenseNet:
        pathologies = ["Atelectasis", "Cardiomegaly", "Effusion", "Pneumothorax"]
        def eval(self):
            return self
        def to(self, _):
            return self
        def __call__(self, _):
            return [_FakeTensor(np.array([0.12, 0.78, 0.64, 0.05]))]

    fake_torchvision = types.ModuleType("torchvision")
    fake_torchvision.transforms = types.SimpleNamespace(
        Compose=lambda steps: (lambda arr: _apply_steps(steps, arr))
    )

    fake_xrv = types.ModuleType("torchxrayvision")
    fake_xrv.models = types.SimpleNamespace(DenseNet=lambda weights=None: _FakeDenseNet())
    fake_xrv.datasets = types.SimpleNamespace(
        normalize=lambda arr, maxval: (np.asarray(arr, dtype=np.float32) * 2048.0) - 1024.0,
        XRayCenterCrop=lambda: (lambda arr: arr),
        XRayResizer=lambda size: (lambda arr: arr),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torchvision", fake_torchvision)
    monkeypatch.setitem(sys.modules, "torchxrayvision", fake_xrv)

    # Use a fresh runner inside tool module for clean state
    from app.tools import medical_image_tool

    monkeypatch.setattr(medical_image_tool, "imaging_model_runner", MedicalImagingModelRunner())
    gradient = tmp_path / "gradient.png"
    Image.fromarray(np.arange(65536, dtype=np.uint16).reshape(256, 256)).save(gradient)
    rejected = run_medical_image_analyzer(MedicalImageInput(image_path=str(gradient), image_type="X-ray"))
    assert rejected.model_status.inference_status == "unavailable"
    assert "insufficient structural variation" in rejected.model_status.fallback_reason
    assert not rejected.abnormality_predictions
    out_inf = run_medical_image_analyzer(MedicalImageInput(image_path=str(img_path), image_type="X-ray"))
    assert out_inf.model_status.model_loaded is True
    assert out_inf.model_status.inference_status == "completed"
    assert any("Cardiomegaly" in f for f in out_inf.candidate_findings)
    assert out_inf.requires_radiologist_review is True


@pytest.mark.asyncio
async def test_image_upload_route_accepts_images_and_rejects_other_files(monkeypatch, tmp_path):
    """TOOL_03 gets its image from the guarded upload route."""
    monkeypatch.setattr(settings, "upload_dir", tmp_path)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        png = np.full((32, 32), 120, dtype=np.uint8)
        buf = __import__("io").BytesIO()
        Image.fromarray(png, mode="L").save(buf, format="PNG")
        auth = {"Authorization": "Bearer test-physician-token"}
        ok = await client.post(
            "/api/triage/upload-image",
            files={"file": ("chest.png", buf.getvalue(), "image/png")},
            data={"image_type": "X-ray"},
            headers=auth,
        )
        assert ok.status_code == 200, ok.text
        body = ok.json()
        assert body["image_path"].endswith(".png")
        assert (tmp_path / body["image_path"]).is_file()

        bad = await client.post(
            "/api/triage/upload-image",
            files={"file": ("notes.txt", b"hello", "text/plain")},
            headers=auth,
        )

        no_token = await client.post(
            "/api/triage/upload-image",
            files={"file": ("chest.png", buf.getvalue(), "image/png")},
            data={"image_type": "X-ray"},
        )
        assert no_token.status_code == 401
        assert bad.status_code == 415


@pytest.mark.asyncio
async def test_pacs_dicomweb_qido_wado_stow_against_test_asgi_server(monkeypatch, tmp_path):
    dcm_path = tmp_path / "pacs_item.dcm"
    _create_synthetic_dicom(dcm_path, modality="CR", photometric="MONOCHROME2")
    dcm_bytes = dcm_path.read_bytes()
    stored_items: list[bytes] = []

    pacs_app = FastAPI()

    @pacs_app.get("/studies")
    async def qido_studies(PatientID: str, limit: int = 20, offset: int = 0):
        return JSONResponse([{"00100020": {"vr": "LO", "Value": [PatientID]}, "0020000D": {"vr": "UI", "Value": ["1.2.3.4"]}}])

    @pacs_app.get("/studies/{study_uid}/series/{series_uid}/instances/{instance_uid}")
    async def wado_instance(study_uid: str, series_uid: str, instance_uid: str):
        return Response(content=dcm_bytes, media_type="application/dicom")

    @pacs_app.post("/studies/{study_uid}")
    async def stow_instance(study_uid: str, request: Request):
        stored_items.append(await request.body())
        return JSONResponse({"status": "stored", "study_uid": study_uid})

    pacs_transport = ASGITransport(app=pacs_app)
    orig_async_client = __import__("httpx").AsyncClient
    monkeypatch.setattr(
        "app.services.pacs_service.httpx.AsyncClient",
        lambda **kw: orig_async_client(transport=pacs_transport, base_url="http://pacs.test"),
    )

    client = PACSClient(base_url="http://pacs.test", auth_token="test-token")
    studies = await client.query_studies("P001")
    assert len(studies) == 1

    retrieved = await client.fetch_instance_dicom(
        "1.2.3.4", "1.2.3.5", "1.2.3.6", tmp_path / "fetched.dcm", patient_id="P001"
    )
    assert retrieved.exists() and retrieved.read_bytes() == dcm_bytes

    stow_res = await client.store_instance_dicom(dcm_bytes, study_uid="1.2.3.4", patient_id="P001")
    assert stow_res["status"] == "stored"
    assert len(stored_items) == 1
