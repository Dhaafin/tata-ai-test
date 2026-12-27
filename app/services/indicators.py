"""Deterministic indicator achievement calculator grounded in D02 & D03 rules."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

from app.core.config import INDICATORS_CSV_PATH

DEFAULT_CSV_PATH = Path(INDICATORS_CSV_PATH)

# Verified policy target overrides when indikator.csv omits target_persen.
# Source citations are recorded explicitly so every output is auditable.
POLICY_TARGETS: dict[str, dict] = {
    "I1": {"target": 85.0, "sources": ["D02", "D03"]},  # D02 revokes D01 (80% -> 85%)
    "I2": {"target": 30.0, "sources": ["D02", "D03"]},
    "I3": {"target": 1.0, "formula_ratified": False, "sources": ["D03"]},
    "I4": {"target": 85.0, "sources": ["D02", "D03"]},
    "I5": {"target": 30.0, "sources": ["D02", "D03"]},
}


@dataclass(frozen=True)
class IndicatorResult:
    kode: str
    status: str
    capaian: float | None
    nilai_dasar: float | None
    target: float | None
    satuan: str
    sumber: list[str]
    catatan: str

    def to_api_payload(self) -> dict:
        """Exact payload shape required by api_tiruan.py (/hasil)."""
        return {
            "kode": self.kode,
            "status": self.status,
            "capaian": self.capaian,
            "sumber": self.sumber,
        }

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    return float(cleaned)


def calculate_row(row: dict[str, str]) -> IndicatorResult:
    kode = row["kode"].strip()
    satuan = row["satuan"].strip()
    pembilang = _parse_float(row.get("pembilang"))
    penyebut = _parse_float(row.get("penyebut"))
    csv_target = _parse_float(row.get("target_persen"))

    policy = POLICY_TARGETS.get(kode, {})
    target = csv_target if csv_target is not None else policy.get("target")
    sources = list(policy.get("sources", ["D02", "D03"]))
    formula_ratified = policy.get("formula_ratified", True)

    # Rule (D02): missing data is reported as "belum ada data", never zero.
    if pembilang is None or penyebut is None:
        return IndicatorResult(
            kode=kode,
            status="belum ada data",
            capaian=None,
            nilai_dasar=None,
            target=target,
            satuan=satuan,
            sumber=sources,
            catatan="Data pembilang atau penyebut kosong; tidak dianggap nol.",
        )

    # Rule (D02): zero denominator is invalid.
    if penyebut == 0:
        return IndicatorResult(
            kode=kode,
            status="tidak valid",
            capaian=None,
            nilai_dasar=None,
            target=target,
            satuan=satuan,
            sumber=sources,
            catatan="Pembagi bernilai nol sehingga tidak valid.",
        )

    if satuan == "per_1000":
        nilai_dasar = round((pembilang / penyebut) * 1000.0, 2)
        if not formula_ratified:
            return IndicatorResult(
                kode=kode,
                status="rumus belum disahkan",
                capaian=None,
                nilai_dasar=nilai_dasar,
                target=target,
                satuan=satuan,
                sumber=sources,
                catatan="Arah indikator makin kecil makin baik, tetapi rumus capaian resmi belum disahkan.",
            )
    else:
        nilai_dasar = round((pembilang / penyebut) * 100.0, 2)

    if target is None or target == 0:
        return IndicatorResult(
            kode=kode,
            status="target tidak valid",
            capaian=None,
            nilai_dasar=nilai_dasar,
            target=target,
            satuan=satuan,
            sumber=sources,
            catatan="Target tidak tersedia atau bernilai nol.",
        )

    # Rule (D02): capaian = nilai dasar / target x 100%; values above 100% are kept as-is.
    raw_nilai = (pembilang / penyebut) * (1000.0 if satuan == "per_1000" else 100.0)
    capaian = round((raw_nilai / target) * 100.0, 2)
    note = "Capaian mentah di atas 100% disimpan apa adanya." if capaian > 100.0 else "Dihitung sesuai pedoman D02."
    if kode == "I1":
        note = "Target 85% diambil dari D02 (mencabut D01 yang 80%)."

    return IndicatorResult(
        kode=kode,
        status="valid",
        capaian=capaian,
        nilai_dasar=nilai_dasar,
        target=target,
        satuan=satuan,
        sumber=sources,
        catatan=note,
    )


def calculate_all(csv_path: str | Path = DEFAULT_CSV_PATH) -> list[IndicatorResult]:
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return [calculate_row(row) for row in reader]
