"""Bagian 2b: Deterministic indicator calculation and resilient idempotent sync endpoints."""

from fastapi import APIRouter

from app.api.v1.schemas import SyncIndikatorRequest
from app.core.security import RequireAPIKey
from app.indikator.calculator import calculate_indicators
from app.indikator.publisher import publish_all

router = APIRouter(prefix="/indikator", tags=["3. Pipeline Indikator CSV"])


@router.get("")
async def get_indicators(key_id: str = RequireAPIKey) -> dict:
    """Calculate indikator.csv deterministically in code (NO LLM) using active policy rules."""
    items = calculate_indicators()
    return {
        "client_key_id": key_id,
        "count": len(items),
        "items": items,
    }


@router.post("/sync")
async def sync_indicators(
    body: SyncIndikatorRequest | None = None,
    key_id: str = RequireAPIKey,
) -> dict:
    """Calculate indikator.csv and POST results to api_tiruan.py with Idempotency-Key + retry backoff."""
    req = body or SyncIndikatorRequest()
    items = calculate_indicators()
    sync_report = await publish_all(
        items=items,
        url=req.target_url,
        max_retries=req.max_retries,
    )
    return {
        "client_key_id": key_id,
        **sync_report,
    }
