"""Deterministic calculator for indikator.csv using active policy rules (NO LLM math)."""

import csv
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Optional

from app.core.config import settings
from app.rag.loader import DocumentRecord, load_documents

# Match Indonesian fixture text inside data/dokumen/.
PIPED_WATER_TARGET_RE = re.compile(
    r"air\s+minum\s+perpipaan\s*:\s*minimal\s+(\d+(?:\.\d+)?)%",
    re.IGNORECASE,
)
DEF_LINE_RE = re.compile(r"^(I\d+)\s+([^=\.]+?)(?:\s*=|\.)", re.IGNORECASE)


@dataclass
class PolicyRules:
    piped_water_target: float
    guideline_file: str
    definition_file: str
    unratified_codes: set[str]
    indicator_names: dict[str, str]


def extract_active_rules(docs_dir: Optional[Path] = None) -> PolicyRules:
    """Parse active (non-revoked) markdown documents deterministically with regex."""
    records: list[DocumentRecord] = load_documents(docs_dir or settings.docs_path)
    active_docs = [r for r in records if r.status == "active"]

    piped_water_target = 85.0
    guideline_file = "D02_pedoman_2026.md"
    definition_file = "D03_definisi.md"
    unratified_codes: set[str] = set()
    indicator_names: dict[str, str] = {}

    for doc in active_docs:
        target_match = PIPED_WATER_TARGET_RE.search(doc.clean_content)
        if target_match:
            piped_water_target = float(target_match.group(1))
            guideline_file = doc.filename

        if "definisi" in doc.filename.lower() or "definisi" in doc.title.lower():
            definition_file = doc.filename
            for line in doc.clean_content.splitlines():
                m = DEF_LINE_RE.match(line.strip())
                if m:
                    code = m.group(1).upper()
                    indicator_names[code] = m.group(2).strip()
                    if "belum disahkan" in line.lower():
                        unratified_codes.add(code)

    return PolicyRules(
        piped_water_target=piped_water_target,
        guideline_file=guideline_file,
        definition_file=definition_file,
        unratified_codes=unratified_codes,
        indicator_names=indicator_names,
    )


def _parse_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    stripped = value.strip()
    if stripped == "":
        return None
    return float(stripped)


def _make_result(
    code: str,
    name: str,
    status: str,
    unit: str,
    sources: list[str],
    note: str,
    base_value: Optional[float] = None,
    target: Optional[float] = None,
    achievement: Optional[float] = None,
) -> dict[str, Any]:
    return {
        "code": code,
        "name": name,
        "status": status,
        "base_value": base_value,
        "target": target,
        "achievement": achievement,
        "unit": unit,
        "sources": sources,
        "note": note,
    }


def calculate_indicators(
    csv_path: Optional[Path] = None,
    docs_dir: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Compute achievement for every row in indikator.csv strictly via deterministic code."""
    target_csv = csv_path or settings.indicator_csv_path
    rules = extract_active_rules(docs_dir)
    results: list[dict[str, Any]] = []

    with target_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Column names match the untouched Indonesian fixture data/indikator.csv.
            code = (row.get("kode") or "").strip().upper()
            unit = (row.get("satuan") or "").strip()
            numerator = _parse_float(row.get("pembilang"))
            denominator = _parse_float(row.get("penyebut"))
            target_csv_val = _parse_float(row.get("target_persen"))
            name = rules.indicator_names.get(code, code)

            sources = [target_csv.name, rules.definition_file]
            if rules.guideline_file not in sources:
                sources.append(rules.guideline_file)

            # Edge case 1: Missing data -> "no data" (not zero)
            if numerator is None or denominator is None:
                results.append(
                    _make_result(
                        code=code,
                        name=name,
                        status="no data",
                        target=target_csv_val,
                        unit=unit,
                        sources=sources,
                        note="Numerator or denominator is missing; per active guideline this is reported as 'no data', not zero.",
                    )
                )
                continue

            # Edge case 2: Division by zero -> "invalid"
            if denominator == 0.0:
                results.append(
                    _make_result(
                        code=code,
                        name=name,
                        status="invalid",
                        target=target_csv_val,
                        unit=unit,
                        sources=sources,
                        note="Denominator is zero; per active guideline division by zero is invalid.",
                    )
                )
                continue

            # Edge case 3: Achievement formula not ratified (e.g. I3 accidents per 1,000 residents)
            if code in rules.unratified_codes or unit == "per_1000":
                base_value = round((numerator / denominator) * 1000.0, 4)
                results.append(
                    _make_result(
                        code=code,
                        name=name,
                        status="formula unratified",
                        base_value=base_value,
                        target=1.0,
                        unit=unit,
                        sources=[target_csv.name, rules.definition_file],
                        note=(
                            f"Base value is {base_value} per 1,000 residents (max target 1, lower is better), "
                            "but the achievement formula is not yet ratified so achievement is not computed."
                        ),
                    )
                )
                continue

            # Normal percentage indicator: base_value = (numerator / denominator) * 100
            base_value = (numerator / denominator) * 100.0
            target = target_csv_val
            target_note = "Target taken from the target_persen column in indikator.csv."

            if target is None:
                if code == "I1":
                    target = rules.piped_water_target
                    target_note = f"Target missing in CSV; loaded from active guideline {rules.guideline_file} ({target}%)."
                else:
                    results.append(
                        _make_result(
                            code=code,
                            name=name,
                            status="invalid",
                            base_value=round(base_value, 2),
                            unit=unit,
                            sources=sources,
                            note="Indicator target not found in CSV or active guidelines.",
                        )
                    )
                    continue

            # Achievement = base_value / target * 100 (raw value > 100% preserved as-is per D02)
            achievement = round((base_value / target) * 100.0, 2)
            extra = (
                " Raw value above 100% is preserved as-is per active guideline."
                if achievement > 100.0
                else ""
            )
            results.append(
                _make_result(
                    code=code,
                    name=name,
                    status="valid",
                    base_value=round(base_value, 2),
                    target=target,
                    achievement=achievement,
                    unit=unit,
                    sources=sources,
                    note=f"{target_note}{extra}",
                )
            )

    return results
