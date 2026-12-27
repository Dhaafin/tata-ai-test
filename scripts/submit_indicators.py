"""Calculate indikator.csv deterministically and submit results to api_tiruan.py.

Handles transient 503 failures with exponential backoff and enforces
duplicate-free submission via deterministic Idempotency-Key headers.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.services.indicators import DEFAULT_CSV_PATH, IndicatorResult, calculate_all  # noqa: E402

TARGET_URL = "http://127.0.0.1:8099/hasil"
GET_URL = "http://127.0.0.1:8099/"
MAX_RETRIES = 6
BASE_BACKOFF_SEC = 0.25


def submit_with_retry(
    client: httpx.Client,
    result: IndicatorResult,
    *,
    key_prefix: str = "indikator-2026",
) -> tuple[int, dict, int]:
    """POST one indicator result with deterministic Idempotency-Key and retry on 503."""
    idem_key = f"{key_prefix}-{result.kode}"
    headers = {"Idempotency-Key": idem_key}
    payload = result.to_api_payload()

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = client.post(TARGET_URL, headers=headers, json=payload)
        except httpx.RequestError as exc:
            if attempt == MAX_RETRIES:
                raise RuntimeError(f"Network error submitting {result.kode}: {exc}") from exc
            time.sleep(BASE_BACKOFF_SEC * (2 ** (attempt - 1)))
            continue

        if resp.status_code in (200, 201):
            return resp.status_code, resp.json(), attempt

        if resp.status_code == 503 and attempt < MAX_RETRIES:
            wait = BASE_BACKOFF_SEC * (2 ** (attempt - 1))
            print(f"  [{result.kode}] 503 busy (attempt {attempt}), retrying in {wait:.2f}s...")
            time.sleep(wait)
            continue

        raise RuntimeError(f"Failed submitting {result.kode}: HTTP {resp.status_code} {resp.text}")

    raise RuntimeError(f"Exhausted retries submitting {result.kode}")


def main() -> None:
    results = calculate_all(ROOT / DEFAULT_CSV_PATH)
    print("=== Calculated Indicators (deterministic Python) ===")
    for item in results:
        print(
            f"  {item.kode}: status={item.status!r} | nilai_dasar={item.nilai_dasar} "
            f"| target={item.target} | capaian={item.capaian} | sumber={item.sumber}"
        )

    print("\n=== Submitting to api_tiruan.py ===")
    with httpx.Client(timeout=10.0) as client:
        for item in results:
            status_code, _body, attempts = submit_with_retry(client, item)
            print(f"  [{item.kode}] HTTP {status_code} in {attempts} attempt(s)")

        # Re-send I1 once intentionally to prove idempotency (no duplicates created)
        dup_code, _dup_body, dup_attempts = submit_with_retry(client, results[0])
        print(f"  [{results[0].kode}] idempotency re-send -> HTTP {dup_code} in {dup_attempts} attempt(s)")

        stored = client.get(GET_URL).json()

    print(f"\n=== Stored records in api_tiruan.py: {len(stored)} ===")
    print(json.dumps(stored, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
