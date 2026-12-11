"""PACS / DICOMweb (QIDO-RS / WADO-RS) integration client."""

from pathlib import Path
from typing import Any, Optional

import httpx

from app.config import settings


class PACSClient:
    """Async DICOMweb client for querying and retrieving studies from hospital PACS."""

    def __init__(self, base_url: Optional[str] = None) -> None:
        self.base_url = (base_url or settings.pacs_dicomweb_url or "").rstrip("/")

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url)

    async def query_studies(self, patient_id: str) -> list[dict[str, Any]]:
        """Query PACS via QIDO-RS for studies belonging to patient_id."""
        if not self.is_configured:
            return []
        url = f"{self.base_url}/studies"
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, params={"PatientID": patient_id})
            resp.raise_for_status()
            return resp.json()

    async def fetch_instance_dicom(
        self,
        study_uid: str,
        series_uid: str,
        instance_uid: str,
        dest_path: Path,
    ) -> Path:
        """Retrieve a DICOM Part-10 file via WADO-RS."""
        if not self.is_configured:
            raise RuntimeError("PACS DICOMweb URL (AGENTIX_PACS_DICOMWEB_URL) is not configured.")
        url = f"{self.base_url}/studies/{study_uid}/series/{series_uid}/instances/{instance_uid}"
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(url, headers={"Accept": "application/dicom"})
            resp.raise_for_status()
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(resp.content)
        return dest_path


pacs_client = PACSClient()
