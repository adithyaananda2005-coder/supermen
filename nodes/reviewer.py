"""Reviewer node dan safe_report node: memeriksa laporan sebelum dikirim. Tanpa LLM.

Pemilik: Devina.

reviewer_node mencocokkan laporan dengan State (aturan tetap, bisa diuji):
1. ID pasien ada di laporan.
2. Kategori risiko di laporan sama dengan risk_category.
3. Probabilitas sama dengan probability_rf (atau "Tidak dihitung" untuk REVIEW).
4. Penafian "bukan alat diagnosis" ada.
5. Jika ada evaluasi keyakinan: tingkat keyakinan tertulis sama dengan State.
6. Setiap baris repair_log tercantum (perbaikan data harus transparan).
7. Tidak ada saran obat/dosis/diagnosis pasti.
Lolos -> final_status SELESAI. Gagal -> review_notes berisi catatan yang dibaca report
untuk revisi. Penghitung review_round dan batas MAX_REVIEW_ROUNDS dipegang graph.py.

safe_report_node: dipakai bila laporan tetap gagal setelah batas revisi. Laporan
minimal yang disusun langsung dari State, final_status FALLBACK.
"""
import math
import re

from state import PatientState

DISCLAIMER = "bukan alat diagnosis"
# Frasa yang tidak boleh muncul: saran obat, dosis, atau diagnosis pasti.
FORBIDDEN = (
    re.compile(r"\b\d+(?:[.,]\d+)?\s?mg\b(?!/dl)", re.IGNORECASE),
    re.compile(r"\b(?:minum|resepkan|resep|dosis|tablet)\b", re.IGNORECASE),
    re.compile(r"\bdiagnosis(?:nya)? (?:pasti|adalah)\b", re.IGNORECASE),
)


def probability_text(state: PatientState) -> str:
    """Teks probabilitas yang seharusnya tertulis (format report_node)."""
    probability = state.get("probability_rf")
    if (
        state.get("risk_category") == "REVIEW"
        or isinstance(probability, bool)
        or not isinstance(probability, (int, float))
        or not math.isfinite(probability)
    ):
        return "Tidak dihitung"
    return f"{probability:.2%}"


def review(report: str, state: PatientState) -> list[str]:
    """Daftar masalah laporan; kosong berarti lolos."""
    notes = []
    patient_id = str(state.get("patient_id", ""))
    if patient_id and patient_id not in report:
        notes.append(f"ID pasien {patient_id} tidak ada di laporan")

    category = state.get("risk_category")
    written = re.search(r"Kategori Risiko\s*:\s*(\w+)", report)
    if not written or written.group(1) != category:
        found = written.group(1) if written else "tidak ada"
        notes.append(f"kategori di laporan ({found}) tidak sama dengan State ({category})")

    expected = probability_text(state)
    written_probability = re.search(r"Probabilitas RF\s*:\s*(.+)", report)
    if not written_probability or written_probability.group(1).strip() != expected:
        found = written_probability.group(1).strip() if written_probability else "tidak ada"
        notes.append(f"probabilitas di laporan ({found}) tidak sama dengan State ({expected})")

    if DISCLAIMER not in report.lower():
        notes.append("penafian 'bukan alat diagnosis' tidak ada")

    confidence = state.get("confidence")
    if confidence:
        written_confidence = re.search(r"Keyakinan\s*:\s*(\w+)", report)
        if not written_confidence or written_confidence.group(1) != confidence:
            notes.append(f"tingkat keyakinan {confidence} tidak tertulis di laporan")

    for entry in state.get("repair_log") or []:
        if entry not in report:
            notes.append(f"perbaikan data tidak dicatat di laporan: {entry}")

    for pattern in FORBIDDEN:
        match = pattern.search(report)
        if match:
            notes.append(f"laporan memuat saran obat/dosis/diagnosis: '{match.group(0)}'")
    return notes


def reviewer_node(state: PatientState) -> PatientState:
    notes = review(str(state.get("report") or ""), state)
    update: PatientState = {"review_passed": not notes, "review_notes": notes}
    if not notes:
        update["final_status"] = "SELESAI"
    return update


SAFE_TEMPLATE = """==================================================
      SUPERMEN AI - LAPORAN AMAN (FALLBACK)
==================================================

ID Pasien          : {patient_id}
Kategori Risiko    : {category}
Probabilitas RF    : {probability}

Laporan lengkap tidak lolos pemeriksaan setelah batas revisi.
Hasil ini wajib ditinjau tenaga kesehatan sebelum dipakai.

Catatan pemeriksaan terakhir:
{notes}

Sistem ini merupakan prototype untuk simulasi akademik dan
bukan alat diagnosis atau pengganti keputusan tenaga kesehatan.
=================================================="""


def safe_report_node(state: PatientState) -> PatientState:
    """Laporan minimal langsung dari State; tidak memakai teks laporan yang gagal."""
    notes = state.get("review_notes") or []
    report = SAFE_TEMPLATE.format(
        patient_id=state.get("patient_id", "Tidak tersedia"),
        category=state.get("risk_category", "REVIEW"),
        probability=probability_text(state),
        notes="\n".join(f"- {note}" for note in notes) if notes else "- tidak ada",
    )
    return {"report": report, "final_status": "FALLBACK"}
