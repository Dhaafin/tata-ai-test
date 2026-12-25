"""Deterministic calculator for indikator.csv using active policy rules (NO LLM math)."""

import csv
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Optional

from app.core.config import settings
from app.rag.loader import DocumentRecord, load_documents

AIR_MINUM_TARGET_RE = re.compile(
    r"air\s+minum\s+perpipaan\s*:\s*minimal\s+(\d+(?:\.\d+)?)%",
    re.IGNORECASE,
)
DEF_LINE_RE = re.compile(r"^(I\d+)\s+([^=\.]+?)(?:\s*=|\.)", re.IGNORECASE)


@dataclass
class PolicyRules:
    air_minum_target: float
    pedoman_file: str
    definisi_file: str
    unratified_codes: set[str]
    indicator_names: dict[str, str]


def extract_active_rules(docs_dir: Optional[Path] = None) -> PolicyRules:
    """Parse active (non-revoked) markdown documents deterministically with regex."""
    records: list[DocumentRecord] = load_documents(docs_dir or settings.docs_path)
    active_docs = [r for r in records if r.status == "aktif"]

    air_minum_target = 85.0
    pedoman_file = "D02_pedoman_2026.md"
    definisi_file = "D03_definisi.md"
    unratified_codes: set[str] = set()
    indicator_names: dict[str, str] = {}

    for doc in active_docs:
        target_match = AIR_MINUM_TARGET_RE.search(doc.clean_content)
        if target_match:
            air_minum_target = float(target_match.group(1))
            pedoman_file = doc.filename

        if "definisi" in doc.filename.lower() or "definisi" in doc.title.lower():
            definisi_file = doc.filename
            for line in doc.clean_content.splitlines():
                m = DEF_LINE_RE.match(line.strip())
                if m:
                    code = m.group(1).upper()
                    indicator_names[code] = m.group(2).strip()
                    if "belum disahkan" in line.lower():
                        unratified_codes.add(code)

    return PolicyRules(
        air_minum_target=air_minum_target,
        pedoman_file=pedoman_file,
        definisi_file=definisi_file,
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
    kode: str,
    nama: str,
    status: str,
    satuan: str,
    sumber: list[str],
    catatan: str,
    nilai_dasar: Optional[float] = None,
    target: Optional[float] = None,
    capaian: Optional[float] = None,
) -> dict[str, Any]:
    return {
        "kode": kode,
        "nama": nama,
        "status": status,
        "nilai_dasar": nilai_dasar,
        "target": target,
        "capaian": capaian,
        "satuan": satuan,
        "sumber": sumber,
        "catatan": catatan,
    }


def calculate_indicators(
    csv_path: Optional[Path] = None,
    docs_dir: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Compute capaian for every row in indikator.csv strictly via deterministic code."""
    target_csv = csv_path or settings.indikator_csv_path
    rules = extract_active_rules(docs_dir)
    results: list[dict[str, Any]] = []

    with target_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            kode = (row.get("kode") or "").strip().upper()
            satuan = (row.get("satuan") or "").strip()
            pembilang = _parse_float(row.get("pembilang"))
            penyebut = _parse_float(row.get("penyebut"))
            target_csv_val = _parse_float(row.get("target_persen"))
            nama = rules.indicator_names.get(kode, kode)

            sumber = [target_csv.name, rules.definisi_file]
            if rules.pedoman_file not in sumber:
                sumber.append(rules.pedoman_file)

            # Edge case 1: Data kosong -> "belum ada data" (bukan nol)
            if pembilang is None or penyebut is None:
                results.append(
                    _make_result(
                        kode=kode,
                        nama=nama,
                        status="belum ada data",
                        target=target_csv_val,
                        satuan=satuan,
                        sumber=sumber,
                        catatan="Data pembilang atau penyebut kosong; sesuai pedoman dilaporkan 'belum ada data', bukan nol.",
                    )
                )
                continue

            # Edge case 2: Pembagi nol -> "tidak valid"
            if penyebut == 0.0:
                results.append(
                    _make_result(
                        kode=kode,
                        nama=nama,
                        status="tidak valid",
                        target=target_csv_val,
                        satuan=satuan,
                        sumber=sumber,
                        catatan="Penyebut bernilai nol; sesuai pedoman pembagi nol berarti tidak valid.",
                    )
                )
                continue

            # Edge case 3: Rumus capaian belum disahkan (e.g. I3 kecelakaan per 1.000 penduduk)
            if kode in rules.unratified_codes or satuan == "per_1000":
                nilai_dasar = round((pembilang / penyebut) * 1000.0, 4)
                results.append(
                    _make_result(
                        kode=kode,
                        nama=nama,
                        status="rumus belum disahkan",
                        nilai_dasar=nilai_dasar,
                        target=1.0,
                        satuan=satuan,
                        sumber=[target_csv.name, rules.definisi_file],
                        catatan=(
                            f"Nilai dasar {nilai_dasar} per 1.000 penduduk (target maks 1, makin kecil makin baik), "
                            "namun rumus capaian belum disahkan sehingga capaian tidak dihitung."
                        ),
                    )
                )
                continue

            # Normal percentage indicator: nilai_dasar = (pembilang / penyebut) * 100
            nilai_dasar = (pembilang / penyebut) * 100.0
            target = target_csv_val
            target_note = "Target diambil dari kolom target_persen di indikator.csv."

            if target is None:
                if kode == "I1":
                    target = rules.air_minum_target
                    target_note = f"Target kosong di CSV; diambil dari pedoman aktif {rules.pedoman_file} ({target}%)."
                else:
                    results.append(
                        _make_result(
                            kode=kode,
                            nama=nama,
                            status="tidak valid",
                            nilai_dasar=round(nilai_dasar, 2),
                            satuan=satuan,
                            sumber=sumber,
                            catatan="Target indikator tidak ditemukan di CSV maupun pedoman aktif.",
                        )
                    )
                    continue

            # Capaian = nilai_dasar / target * 100 (raw value > 100% preserved as-is per D02)
            capaian = round((nilai_dasar / target) * 100.0, 2)
            extra = (
                " Nilai mentah di atas 100% tetap disimpan apa adanya sesuai pedoman."
                if capaian > 100.0
                else ""
            )
            results.append(
                _make_result(
                    kode=kode,
                    nama=nama,
                    status="valid",
                    nilai_dasar=round(nilai_dasar, 2),
                    target=target,
                    capaian=capaian,
                    satuan=satuan,
                    sumber=sumber,
                    catatan=f"{target_note}{extra}",
                )
            )

    return results
