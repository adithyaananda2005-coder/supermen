"""Teks dan metadata tetap untuk web: 11 atribut, kategori, glosarium, nama samaran.

Semua teks lokal (tanpa LLM). Cakupan sesuai tema Supermen: memprioritaskan risiko
kematian pasien gagal jantung dari 11 atribut UCI Heart Failure Clinical Records.
Tidak ada gejala, diagnosis, atau daftar obat.
"""
from typing import Any

from chat_graph import FRIENDLY_NAMES
from nodes.intake import NUMERIC_RANGES
from nodes.triage import HIGH_ABOVE, LOW_BELOW
from schema import BINARY_FEATURES, FEATURES, MAX_MISSING

ASSISTANT = "Asisten Jantung Supermen"
FOOTER = "Simulasi akademik · Dataset UCI Heart Failure (299 pasien) · Bukan alat diagnosis"
THRESHOLDS = [LOW_BELOW, HIGH_ABOVE]

# nama -> (label singkat, satuan, contoh)
_FEATURE_TEXT: dict[str, tuple[str, str, str]] = {
    "age": ("Umur", "tahun", "65"),
    "anaemia": ("Anemia", "", ""),
    "creatinine_phosphokinase": ("CPK", "mcg/L", "582"),
    "diabetes": ("Diabetes", "", ""),
    "ejection_fraction": ("Fraksi ejeksi", "%", "20"),
    "high_blood_pressure": ("Hipertensi", "", ""),
    "platelets": ("Trombosit", "per mL", "265000"),
    "serum_creatinine": ("Kreatinin serum", "mg/dL", "1,9"),
    "serum_sodium": ("Natrium serum", "mEq/L", "130"),
    "sex": ("Jenis kelamin", "", ""),
    "smoking": ("Merokok", "", ""),
}

GLOSSARY: dict[str, str] = {
    "age": "Umur pasien dalam tahun. Pasien di dataset berumur 40 sampai 95 tahun.",
    "anaemia": "Anemia: kadar sel darah merah atau hemoglobin lebih rendah dari normal. Diisi ya atau tidak.",
    "creatinine_phosphokinase": "CPK (creatine phosphokinase): kadar enzim CPK di dalam darah, dalam mcg/L.",
    "diabetes": "Ada atau tidaknya diabetes pada pasien. Diisi ya atau tidak.",
    "ejection_fraction": ("Fraksi ejeksi: persentase darah yang dipompa keluar dari bilik kiri jantung "
                          "pada setiap detak, dalam persen."),
    "high_blood_pressure": "Hipertensi: ada atau tidaknya tekanan darah tinggi. Diisi ya atau tidak.",
    "platelets": "Trombosit: jumlah keping darah per mL darah, misalnya 265000 (265 ribu).",
    "serum_creatinine": "Kreatinin serum: kadar kreatinin di dalam darah, dalam mg/dL.",
    "serum_sodium": "Natrium serum: kadar natrium di dalam darah, dalam mEq/L.",
    "sex": "Jenis kelamin sesuai kode dataset: laki-laki = 1, perempuan = 0.",
    "smoking": "Kebiasaan merokok pasien. Diisi ya atau tidak.",
}

CATEGORIES: list[dict[str, str]] = [
    {"name": "LOW", "label": "Risiko rendah", "rule": "probabilitas model di bawah 30%"},
    {"name": "UNCERTAIN", "label": "Belum pasti", "rule": "probabilitas model 30% sampai 60%"},
    {"name": "HIGH", "label": "Risiko tinggi", "rule": "probabilitas model di atas 60%"},
    {"name": "REVIEW", "label": "Perlu ditinjau",
     "rule": "data tidak valid; prediksi tidak dijalankan sampai data diperbaiki"},
]
CATEGORY_LABELS = {c["name"]: c["label"] for c in CATEGORIES}

CATEGORY_NOTES = [
    "Probabilitas hanya dihitung model Random Forest (Agen Prediksi); kategori hanya dari aturan "
    "Agen Triase dengan ambang 30% dan 60%.",
    f"Paling banyak {MAX_MISSING} atribut kosong boleh diimputasi (nilai tengah data latih).",
    "Keyakinan TINGGI, SEDANG, atau RENDAH dari Agen Evaluasi; pasien dekat ambang diuji ulang "
    "dengan simulasi.",
    "Hasil adalah prioritas simulasi akademik dari dataset UCI Heart Failure, bukan diagnosis.",
]


def _number(value: float) -> str:
    text = f"{value:g}"
    return text.replace(".", ",")


def feature_type(name: str) -> str:
    if name == "sex":
        return "sex"
    return "binary" if name in BINARY_FEATURES else "number"


def feature_meta(name: str) -> dict[str, Any]:
    label, unit, example = _FEATURE_TEXT[name]
    hint = ""
    if name in NUMERIC_RANGES:
        low, high = NUMERIC_RANGES[name]
        hint = f"rentang valid {_number(low)}–{_number(high)}"
    elif example:
        hint = f"contoh {example}"
    return {"name": name, "label": label, "type": feature_type(name), "unit": unit, "hint": hint,
            "description": FRIENDLY_NAMES[name]}


FEATURES_META = [feature_meta(name) for name in FEATURES]


def value_text(name: str, value: Any) -> str:
    """Nilai atribut untuk tampilan, tanpa satuan: "20", "1,9", "ya", "laki-laki"."""
    if name == "sex":
        return "laki-laki" if value == 1 else "perempuan"
    if name in BINARY_FEATURES and value in (0, 1):
        return "ya" if value == 1 else "tidak"
    try:
        return _number(float(value))
    except (TypeError, ValueError):
        return str(value)               # nilai mentah yang tidak valid ditampilkan apa adanya
SHORT_LABELS = {name: _FEATURE_TEXT[name][0] for name in FEATURES}

# ---------- nama samaran (fiktif) ----------
NAME_NOTE = "(nama samaran, fiktif)"
_MALE = ("Agus", "Bambang", "Joko", "Hendra", "Wahyu", "Rudi", "Slamet", "Darto", "Yusuf", "Made",
         "Tono", "Herman", "Asep", "Fajar", "Iwan", "Bayu", "Gunawan", "Suryo")
_FEMALE = ("Sari", "Rina", "Lestari", "Wati", "Yanti", "Ratna", "Endang", "Siti", "Ani", "Dewi",
           "Putu", "Nur", "Tuti", "Lina", "Maya", "Fitri", "Indah", "Wulan")


def pseudonym(key: int, sex: Any) -> str:
    """Nama samaran deterministik; gelar dari atribut jenis kelamin (1 laki-laki, 0 perempuan)."""
    names, title = (_MALE, "Pak") if sex == 1 else (_FEMALE, "Bu")
    return f"{title} {names[(int(key) * 7) % len(names)]}"


def pseudonym_label(key: int, sex: Any) -> str:
    return f"{pseudonym(key, sex)} {NAME_NOTE}"


def meta(auto: dict[str, Any]) -> dict[str, Any]:
    return {
        "features": FEATURES_META,
        "categories": CATEGORIES,
        "category_notes": CATEGORY_NOTES,
        "thresholds": THRESHOLDS,
        "max_missing": MAX_MISSING,
        "glossary": [{"name": n, "label": SHORT_LABELS[n], "text": GLOSSARY[n]} for n in FEATURES],
        "assistant": ASSISTANT,
        "footer": FOOTER,
        "name_note": NAME_NOTE,
        "auto": auto,
    }
