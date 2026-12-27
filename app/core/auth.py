"""API key authentication dependency (X-API-Key header)."""

from __future__ import annotations

import hashlib
import logging
import secrets

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

logger = logging.getLogger("private-ai-server")

API_KEY_HEADER_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_HEADER_NAME, auto_error=False)


def hash_api_key(raw_key: str) -> str:
    """Return the SHA-256 hex digest of an API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def verify_api_key(
    request: Request,
    api_key: str | None = Security(api_key_header),
) -> None:
    """Validate the X-API-Key header using constant-time digest comparison."""
    client_host = request.client.host if request.client else "unknown"

    if api_key is None or not api_key.strip():
        logger.warning(
            "AUTH 401 | reason=missing | method=%s | path=%s | client=%s",
            request.method,
            request.url.path,
            client_host,
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Provide the 'X-API-Key' header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    expected_hash = getattr(request.app.state, "api_key_hash", None)
    if not expected_hash:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server authentication is not properly configured.",
        )

    candidate_hash = hash_api_key(api_key.strip())
    if not secrets.compare_digest(candidate_hash, expected_hash):
        logger.warning(
            "AUTH 401 | reason=invalid | method=%s | path=%s | client=%s",
            request.method,
            request.url.path,
            client_host,
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
