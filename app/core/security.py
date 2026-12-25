"""API Key authentication dependency (supports X-API-Key and Bearer token)."""

import hashlib
import secrets
from typing import Optional

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
bearer_scheme = HTTPBearer(auto_error=False)


def _key_fingerprint(key: str) -> str:
    """Short non-reversible hash for safe audit logging."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]


def verify_api_key(
    request: Request,
    x_api_key: Optional[str] = Security(api_key_header),
    bearer: Optional[HTTPAuthorizationCredentials] = Security(bearer_scheme),
) -> str:
    """Validate API key from X-API-Key header or Authorization: Bearer <key>."""
    candidate = x_api_key or (bearer.credentials if bearer else None)

    if not candidate:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Akses ditolak: API Key tidak ditemukan. Sertakan header X-API-Key atau Authorization: Bearer <key>.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    valid_keys = settings.api_key_list
    if not any(secrets.compare_digest(candidate, valid) for valid in valid_keys):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Akses ditolak: API Key tidak valid.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    key_id = _key_fingerprint(candidate)
    request.state.key_id = key_id
    return key_id


RequireAPIKey = Depends(verify_api_key)
