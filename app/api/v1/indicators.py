"""Part 2b: Deterministic indicator calculation and resilient idempotent sync endpoints."""

from fastapi import APIRouter

from app.api.v1.schemas import SyncIndicatorsRequest
from app.core.security import RequireAPIKey
from app.indicators.calculator import calculate_indicators
from app.indicators.publisher import publish_all

router = APIRouter(
    prefix="/indicators",
    tags=["3. Deterministic Indicator Pipeline"],
    dependencies=[RequireAPIKey],
)


@router.get("")
async def get_indicators() -> dict:
    """Calculate indikator.csv deterministically in code (NO LLM) using active policy rules."""
    items = calculate_indicators()
    return {
        "count": len(items),
        "items": items,
    }


@router.post("/sync")
async def sync_indicators(body: SyncIndicatorsRequest | None = None) -> dict:
    """Calculate indikator.csv and POST results to api_tiruan.py with Idempotency-Key + retry backoff."""
    req = body or SyncIndicatorsRequest()
    items = calculate_indicators()
    return await publish_all(
        items=items,
        url=req.target_url,
        max_retries=req.max_retries,
    )
