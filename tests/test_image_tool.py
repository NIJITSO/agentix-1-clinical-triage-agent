"""Unit and integration tests for TOOL_03: Medical Image Analysis (Preprocessing, DICOM, Pipelines, Upload)."""

import numpy as np
import pydicom
from httpx import ASGITransport, AsyncClient
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid
import pytest

from app.main import app
from app.services.medical_imaging_service import select_imaging_pipeline
from app.tools.medical_image_tool import MedicalImageInput, run_medical_image_analyzer


def _create_synthetic_dicom(path) -> None:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.Modality = "CR"
    ds.StudyInstanceUID = "1.2.826.0.1.3680043.8.498.1"
    ds.SeriesInstanceUID = "1.2.826.0.1.3680043.8.498.2"
    ds.ViewPosition = "PA"
    ds.PhotometricInterpretation = "MONOCHROME1"
    ds.SamplesPerPixel = 1
    ds.Rows = 64
    ds.Columns = 64
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    arr = np.linspace(0, 4095, 64 * 64, dtype=np.uint16).reshape((64, 64))
    ds.PixelData = arr.tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def test_pipeline_routing_by_modality_and_task():
    assert select_imaging_pipeline("X-ray", "Suspected pneumonia") == "densenet121_cxr"
    assert select_imaging_pipeline("CT", "Head trauma") == "monai_vit_volumetric"
    assert select_imaging_pipeline("MRI", "Lesion segmentation") == "nnunet_segmentation"


def test_image_analyzer_preprocesses_png_and_reports_quality(tmp_path):
    img_path = tmp_path / "chest.png"
    arr = np.full((320, 240), 128, dtype=np.uint8)
    Image.fromarray(arr, mode="L").save(img_path)

    out = run_medical_image_analyzer(
        MedicalImageInput(image_path=str(img_path), image_type="X-ray", clinical_context="Cough")
    )

    assert out.analysis_status == "completed"
    assert out.selected_pipeline == "densenet121_cxr"
    assert out.requires_radiologist_review is True
    assert out.preprocessing_summary["original_dimensions"] == [240, 320]
    assert out.preprocessing_summary["resized_dimensions"] == [224, 224]
    assert out.preprocessing_summary["normalized_range"][0] >= 0.0
    assert out.preprocessing_summary["normalized_range"][1] <= 1.0


def test_image_analyzer_extracts_dicom_metadata_and_inverts_monochrome1(tmp_path):
    dcm_path = tmp_path / "sample_cxr.dcm"
    _create_synthetic_dicom(dcm_path)

    out = run_medical_image_analyzer(
        MedicalImageInput(image_path=str(dcm_path), image_type="X-ray")
    )

    assert out.analysis_status == "completed"
    assert out.dicom_metadata["Modality"] == "CR"
    assert out.dicom_metadata["ViewPosition"] == "PA"
    assert out.dicom_metadata["PhotometricInterpretation"] == "MONOCHROME1"
    assert out.preprocessing_summary["photometric_inverted"] is True
    assert out.preprocessing_summary["resized_dimensions"] == [224, 224]


def test_image_analyzer_handles_unsupported_and_missing_files():
    bad_ext = run_medical_image_analyzer(MedicalImageInput(image_path="notes.txt", image_type="X-ray"))
    missing = run_medical_image_analyzer(MedicalImageInput(image_path="missing_xray.dcm", image_type="X-ray"))

    assert bad_ext.analysis_status == "failed"
    assert missing.analysis_status == "skipped"


@pytest.mark.asyncio
async def test_upload_image_endpoint_end_to_end(tmp_path):
    img_path = tmp_path / "upload_test.png"
    Image.fromarray(np.zeros((100, 100), dtype=np.uint8), mode="L").save(img_path)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        with img_path.open("rb") as f:
            resp = await client.post(
                "/api/triage/upload-image?image_type=X-ray",
                files={"file": ("upload_test.png", f, "image/png")},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["analysis"]["analysis_status"] == "completed"
        assert data["analysis"]["preprocessing_summary"]["resized_dimensions"] == [224, 224]
