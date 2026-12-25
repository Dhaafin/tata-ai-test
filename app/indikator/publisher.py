"""Resilient HTTP publisher to api_tiruan.py with deterministic Idempotency-Key and backoff retry."""

import asyncio
import hashlib
import json
import random
from typing import Any, Optional

import httpx

from app.core.config import settings
from app.core.logging import audit_logger


def make_idempotency_key(payload: dict[str, Any]) -> str:
    """Deterministic key per indicator payload so retries & re-runs never create duplicates."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    return f"indikator-{payload['kode']}-{digest}"


async def publish_one(
    client: httpx.AsyncClient,
    url: str,
    item: dict[str, Any],
    max_retries: int = 6,
    base_delay: float = 0.25,
) -> dict[str, Any]:
    payload = {
        "kode": item["kode"],
        "status": item["status"],
        "capaian": item["capaian"],
        "sumber": item["sumber"],
    }
    idempotency_key = make_idempotency_key(payload)
    headers = {"Idempotency-Key": idempotency_key}

    attempts = 0
    last_status: Optional[int] = None
    last_error: Optional[str] = None

    for attempt in range(1, max_retries + 1):
        attempts = attempt
        try:
            resp = await client.post(url, json=payload, headers=headers)
            last_status = resp.status_code

            if resp.status_code in (200, 201):
                outcome = "created" if resp.status_code == 201 else "deduplicated"
                audit_logger.info(
                    "indikator_sync kode=%s key=%s status=%d outcome=%s attempts=%d",
                    payload["kode"],
                    idempotency_key,
                    resp.status_code,
                    outcome,
                    attempts,
                )
                return {
                    "kode": payload["kode"],
                    "idempotency_key": idempotency_key,
                    "http_status": resp.status_code,
                    "outcome": outcome,
                    "attempts": attempts,
                    "response": resp.json(),
                }

            if resp.status_code == 503:
                last_error = resp.text
                delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0.0, 0.1)
                audit_logger.warning(
                    "indikator_sync_retry kode=%s attempt=%d status=503 sleep=%.2fs",
                    payload["kode"],
                    attempt,
                    delay,
                )
                await asyncio.sleep(delay)
                continue

            # Non-retryable 4xx error
            return {
                "kode": payload["kode"],
                "idempotency_key": idempotency_key,
                "http_status": resp.status_code,
                "outcome": "failed",
                "attempts": attempts,
                "error": resp.text,
            }

        except httpx.RequestError as exc:
            last_error = str(exc)
            delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0.0, 0.1)
            await asyncio.sleep(delay)

    return {
        "kode": payload["kode"],
        "idempotency_key": idempotency_key,
        "http_status": last_status,
        "outcome": "failed_after_retries",
        "attempts": attempts,
        "error": last_error or "Unknown error",
    }


async def publish_all(
    items: list[dict[str, Any]],
    url: Optional[str] = None,
    max_retries: int = 6,
) -> dict[str, Any]:
    target_url = url or settings.MOCK_API_URL
    results = []

    async with httpx.AsyncClient(timeout=10.0) as client:
        for item in items:
            res = await publish_one(client, target_url, item, max_retries=max_retries)
            results.append(res)

        # Read back stored records from GET /hasil to verify zero duplicates
        stored = None
        try:
            get_resp = await client.get(target_url)
            if get_resp.status_code == 200:
                stored = get_resp.json()
        except httpx.RequestError:
            stored = None

    succeeded = sum(1 for r in results if r["outcome"] in {"created", "deduplicated"})
    return {
        "target_url": target_url,
        "total": len(items),
        "succeeded": succeeded,
        "results": results,
        "stored_count": len(stored) if isinstance(stored, list) else None,
        "stored_records": stored,
    }
