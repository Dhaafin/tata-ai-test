"""Structured metadata audit logging (avoids logging raw sensitive prompt/document text)."""

import logging
import time
from typing import Callable

from fastapi import Request, Response


def setup_logging() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger("private_ai_server")


audit_logger = setup_logging()


async def audit_log_middleware(request: Request, call_next: Callable) -> Response:
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    client_host = request.client.host if request.client else "unknown"
    key_id = getattr(request.state, "key_id", "-")
    audit_logger.info(
        "method=%s path=%s status=%d latency_ms=%.1f client=%s key_id=%s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        client_host,
        key_id,
    )
    return response
