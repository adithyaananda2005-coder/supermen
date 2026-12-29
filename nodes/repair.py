"""Repair node: memperbaiki kesalahan penulisan satuan yang jelas, lalu kembali ke intake.

Pemilik: Devina. Tanpa LLM.

Aturan (hanya konversi eksplisit, tidak pernah menebak atau mengisi nilai kosong):
- ejection_fraction ditulis pecahan (0 < x < 1)  -> x * 100        (0.20 -> 20)
- serum_creatinine dalam umol/L (> 10)            -> x / 88.4       (168 -> 1.9 mg/dL)
Setiap perubahan WAJIB tercatat di repair_log. Nilai tanpa aturan dibiarkan apa adanya;
intake akan menolaknya lagi dan pasien berakhir REVIEW (graph membatasi repair 1 kali).
"""
from nodes.intake import CREATININE_UMOL_PER_MG
from state import PatientState


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def convert(field: str, value) -> tuple[float, str] | None:
    """(nilai baru, penjelasan) untuk satu atribut, atau None jika tidak ada aturan."""
    number = _number(value)
    if number is None:
        return None
    if field == "ejection_fraction" and 0 < number < 1:
        return round(number * 100, 2), "pecahan diubah ke persen, dikali 100"
    if field == "serum_creatinine" and number > 10:
        fixed = round(number / CREATININE_UMOL_PER_MG, 2)
        return fixed, f"umol/L diubah ke mg/dL, dibagi {CREATININE_UMOL_PER_MG}"
    return None


def repair_node(state: PatientState) -> PatientState:
    """Terapkan konversi untuk setiap repair_hints dan catat di repair_log."""
    raw = dict(state.get("raw_input") or {})
    log = list(state.get("repair_log") or [])
    for hint in state.get("repair_hints") or []:
        field = hint.get("field")
        if field not in raw:
            continue
        result = convert(field, raw[field])
        if result is None:
            log.append(f"{field}: {raw[field]} tidak diubah (tidak ada aturan konversi yang cocok)")
            continue
        fixed, how = result
        log.append(f"{field}: {raw[field]} -> {fixed:g} ({how})")
        raw[field] = fixed
    return {"raw_input": raw, "repair_log": log}
