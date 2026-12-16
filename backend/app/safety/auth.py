"""Server-side clinician tokens for the encounter, report and validation routes.

Tokens are configured with AGENTIX_CLINICIAN_TOKENS as comma-separated
`token:actor_id:role` entries. The server resolves the bearer token to an
identity. The reviewer fields in the request body never decide who signed a
clinical decision. These are static prototype tokens: they do not expire and
cannot be revoked without a server restart.
"""

from __future__ import annotations

import hmac
from dataclasses import dataclass
from typing import Optional

from fastapi import Header, HTTPException

from app.config import settings
from app.safety.audit import verify_clinical_role


@dataclass(frozen=True)
class ClinicianIdentity:
    """Identity proved by a verified bearer token."""

    actor_id: str
    role: str


def parse_clinician_tokens(spec: str) -> dict[str, ClinicianIdentity]:
    """Read `token:actor_id:role` entries separated by commas."""
    tokens: dict[str, ClinicianIdentity] = {}
    for entry in (spec or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        parts = [part.strip() for part in entry.split(":")]
        if len(parts) != 3:
            continue
        token, actor_id, role = parts
        if token and actor_id and role:
            tokens[token] = ClinicianIdentity(actor_id=actor_id, role=role)
    return tokens


def resolve_bearer_token(authorization: Optional[str]) -> Optional[ClinicianIdentity]:
    """Return the identity for a bearer token, or None when no header was sent."""
    if not authorization:
        return None
    scheme, _, value = authorization.partition(" ")
    value = value.strip()
    if scheme.lower() != "bearer" or not value:
        raise HTTPException(
            status_code=401,
            detail="Send the clinician token as 'Authorization: Bearer <token>'.",
        )
    for token, identity in parse_clinician_tokens(settings.clinician_tokens).items():
        if hmac.compare_digest(token.encode("utf-8"), value.encode("utf-8")):
            return identity
    raise HTTPException(status_code=403, detail="Unknown clinician token.")


def require_clinician(authorization: Optional[str] = Header(default=None)) -> Optional[ClinicianIdentity]:
    """FastAPI dependency: verify the caller and return the server-side identity.

    When AGENTIX_REQUIRE_AUTH_HEADERS is true (the default), a valid token for an
    authorized clinical role is required. When it is false (local demo only),
    a missing header is allowed, but a sent token is still verified.
    """
    identity = resolve_bearer_token(authorization)
    if identity is None:
        if settings.require_auth_headers:
            raise HTTPException(
                status_code=401,
                detail=(
                    "A clinician access token is required. "
                    "Send 'Authorization: Bearer <token>'."
                ),
            )
        return None
    if not verify_clinical_role(identity.role):
        raise HTTPException(
            status_code=403,
            detail=(
                f"Role '{identity.role}' is not authorized for clinical "
                "triage access."
            ),
        )
    return identity
