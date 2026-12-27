"""Run QA evaluation against live POST /v1/ask and export results to JSON."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.config import API_KEY, HOST, PORT  # noqa: E402

BASE_URL = f"http://{HOST}:{PORT}"
QUESTIONS_PATH = ROOT / "tests" / "qa_questions.json"
RESULTS_PATH = ROOT / "tests" / "qa_results.json"


def _evaluate(item: dict, resp: dict) -> tuple[bool, list[str]]:
    answer = str(resp.get("answer", ""))
    answer_lower = answer.lower()
    abstained = bool(resp.get("abstained", False))
    source_ids = [s.get("doc_id") for s in resp.get("sources", [])]
    reasons: list[str] = []

    if item["expect_abstain"]:
        # Accept either retrieval-stage abstention OR explicit LLM abstention phrase
        llm_abstained = "tidak menemukan dasar" in answer_lower or "tidak tahu" in answer_lower
        if not (abstained or llm_abstained):
            reasons.append("expected abstention but got a substantive answer")

    for req_src in item["expected_sources"]:
        if req_src not in source_ids:
            reasons.append(f"missing expected source '{req_src}'")

    return (len(reasons) == 0), reasons


def main() -> None:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    headers = {"X-API-Key": API_KEY}

    results: list[dict] = []
    passed_count = 0

    with httpx.Client(base_url=BASE_URL, timeout=90.0) as client:
        # Ensure documents are indexed first
        ingest_resp = client.post("/v1/ingest", headers=headers)
        ingest_resp.raise_for_status()

        for item in questions:
            started = time.perf_counter()
            r = client.post("/v1/ask", headers=headers, json={"question": item["question"]})
            elapsed_ms = int((time.perf_counter() - started) * 1000)

            if r.status_code != 200:
                results.append(
                    {
                        "id": item["id"],
                        "category": item["category"],
                        "question": item["question"],
                        "status_code": r.status_code,
                        "passed": False,
                        "failure_reasons": [f"HTTP {r.status_code}: {r.text}"],
                        "answer": None,
                        "abstained": None,
                        "sources": [],
                        "latency_ms": elapsed_ms,
                    }
                )
                print(f"[{item['id']}] FAIL (HTTP {r.status_code})")
                continue

            data = r.json()
            passed, reasons = _evaluate(item, data)
            if passed:
                passed_count += 1

            results.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "question": item["question"],
                    "status_code": r.status_code,
                    "passed": passed,
                    "failure_reasons": reasons,
                    "answer": data.get("answer"),
                    "abstained": data.get("abstained"),
                    "sources": [
                        {
                            "doc_id": s.get("doc_id"),
                            "status": s.get("status"),
                            "rrf_score": s.get("rrf_score"),
                        }
                        for s in data.get("sources", [])
                    ],
                    "latency_ms": data.get("metrics", {}).get("latency_ms", elapsed_ms),
                }
            )
            tag = "PASS" if passed else f"FAIL ({'; '.join(reasons)})"
            print(f"[{item['id']}] {tag} | {elapsed_ms}ms")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total": len(results),
        "passed": passed_count,
        "failed": len(results) - passed_count,
        "results": results,
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved {RESULTS_PATH} -> {passed_count}/{len(results)} passed.")


if __name__ == "__main__":
    main()
