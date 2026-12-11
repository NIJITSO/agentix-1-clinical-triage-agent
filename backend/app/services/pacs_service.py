"""PACS / DICOMweb (QIDO-RS, WADO-RS, STOW-RS) integration client."""

import re
from pathlib import Path
from typing import Any, Optional

import httpx

from app.config import settings
from app.safety.audit import audit_sink

DICOM_UID_PATTERN = re.compile(r"^[0-9]+(\.[0-9]+)*$")


def validate_dicom_uid(uid: str) -> bool:
    return bool(uid and len(uid) <= 64 and DICOM_UID_PATTERN.match(uid))


class PACSClient:
    """Async DICOMweb client supporting QIDO-RS, WADO-RS, and STOW-RS with TLS, auth, and audit logs."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        auth_token: Optional[str] = None,
        verify_tls: Optional[bool] = None,
    ) -> None:
        self.base_url = (base_url or settings.pacs_dicomweb_url or "").rstrip("/")
        self.auth_token = auth_token or settings.pacs_auth_token
        self.verify_tls = settings.pacs_verify_tls if verify_tls is None else verify_tls

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url)

    def _headers(self, extra: Optional[dict[str, str]] = None) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        if extra:
            headers.update(extra)
        return headers

    async def query_studies(
        self,
        patient_id: str,
        *,
        limit: int = 20,
        offset: int = 0,
        encounter_id: str = "PACS_QUERY",
    ) -> list[dict[str, Any]]:
        """Query PACS via QIDO-RS with pagination and audit logging."""
        if not self.is_configured:
            return []
        url = f"{self.base_url}/studies"
        async with httpx.AsyncClient(timeout=15.0, verify=self.verify_tls) as client:
            resp = await client.get(
                url,
                params={"PatientID": patient_id, "limit": limit, "offset": offset},
                headers=self._headers({"Accept": "application/dicom+json"}),
            )
            resp.raise_for_status()
            studies = resp.json()

        audit_sink.record(
            encounter_id=encounter_id,
            patient_id=patient_id,
            actor_id="PACSClient",
            actor_role="system_service",
            event_type="PACS_QIDO_RS_QUERY",
            details={"count": len(studies), "limit": limit, "offset": offset},
        )
        return studies

    async def fetch_instance_dicom(
        self,
        study_uid: str,
        series_uid: str,
        instance_uid: str,
        dest_path: Path,
        *,
        patient_id: str = "UNKNOWN",
        encounter_id: str = "PACS_RETRIEVE",
    ) -> Path:
        """Retrieve a DICOM Part-10 instance via WADO-RS after validating DICOM UIDs."""
        if not self.is_configured:
            raise RuntimeError("PACS DICOMweb URL (AGENTIX_PACS_DICOMWEB_URL) is not configured.")
        for uid_name, uid_val in (
            ("study_uid", study_uid),
            ("series_uid", series_uid),
            ("instance_uid", instance_uid),
        ):
            if not validate_dicom_uid(uid_val):
                raise ValueError(f"Invalid DICOM UID for {uid_name}: '{uid_val}'")

        url = f"{self.base_url}/studies/{study_uid}/series/{series_uid}/instances/{instance_uid}"
        async with httpx.AsyncClient(timeout=30.0, verify=self.verify_tls) as client:
            resp = await client.get(
                url,
                headers=self._headers({"Accept": "application/dicom"}),
            )
            resp.raise_for_status()
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(resp.content)

        audit_sink.record(
            encounter_id=encounter_id,
            patient_id=patient_id,
            actor_id="PACSClient",
            actor_role="system_service",
            event_type="PACS_WADO_RS_RETRIEVE",
            details={"study_uid": study_uid, "series_uid": series_uid, "bytes": len(resp.content)},
        )
        return dest_path

    async def store_instance_dicom(
        self,
        dicom_bytes: bytes,
        *,
        study_uid: Optional[str] = None,
        patient_id: str = "UNKNOWN",
        encounter_id: str = "PACS_STORE",
    ) -> dict[str, Any]:
        """Store a DICOM instance via STOW-RS."""
        if not self.is_configured:
            raise RuntimeError("PACS DICOMweb URL (AGENTIX_PACS_DICOMWEB_URL) is not configured.")
        if study_uid and not validate_dicom_uid(study_uid):
            raise ValueError(f"Invalid DICOM UID for study_uid: '{study_uid}'")

        url = f"{self.base_url}/studies/{study_uid}" if study_uid else f"{self.base_url}/studies"
        async with httpx.AsyncClient(timeout=30.0, verify=self.verify_tls) as client:
            resp = await client.post(
                url,
                content=dicom_bytes,
                headers=self._headers({"Content-Type": "application/dicom"}),
            )
            resp.raise_for_status()
            result = resp.json() if resp.content else {"status": "stored"}

        audit_sink.record(
            encounter_id=encounter_id,
            patient_id=patient_id,
            actor_id="PACSClient",
            actor_role="system_service",
            event_type="PACS_STOW_RS_STORE",
            details={"study_uid": study_uid, "bytes": len(dicom_bytes)},
        )
        return result


pacs_client = PACSClient()
