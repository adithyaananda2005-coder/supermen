
"""Node penyusunan laporan akhir menggunakan LangChain."""

import math

from langchain_core.prompts import PromptTemplate
from state import PatientState


REPORT_TEMPLATE = PromptTemplate.from_template(
    """
==================================================
          SUPERMEN AI - LAPORAN PASIEN
==================================================

ID Pasien          : {patient_id}
Status Validasi    : {validation_status}

CATATAN VALIDASI
{validation_notes}

PREPROCESSING
Fitur diimputasi   : {imputed_fields}

HASIL KLASIFIKASI
Probabilitas RF    : {probability}
Kategori Risiko    : {risk_category}

REKOMENDASI
{recommendation}{loop_sections}

CATATAN PENTING
Sistem ini merupakan prototype untuk simulasi akademik.
Probabilitas model dan kategori risiko bukan penilaian
risiko klinis yang telah tervalidasi.
Sistem bukan alat diagnosis atau pengganti keputusan
tenaga kesehatan.

==================================================
""".strip()
)


def _percent(value) -> str:
    return "-" if not isinstance(value, (int, float)) or isinstance(value, bool) else f"{value:.2%}"


def confidence_section(state: PatientState) -> list[str]:
    """Bagian EVALUASI KEYAKINAN (graph loop): angka dari evaluator dan simulation."""
    evaluation = state.get("evaluation")
    confidence = state.get("confidence")
    if not isinstance(evaluation, dict) or not confidence:
        return []
    lines = ["EVALUASI KEYAKINAN", f"Keyakinan          : {confidence}"]
    margin = evaluation.get("margin")
    if isinstance(margin, (int, float)):
        lines.append(f"Margin ke ambang   : {margin:.3f}")
    vote = evaluation.get("vote_fraction")
    if isinstance(vote, (int, float)):
        lines.append(f"Suara pohon RF     : {vote:.2%} memilih DEATH_EVENT=1")
    results = state.get("simulation_results") or []
    lines.append(f"Uji ketahanan      : {len(results)} putaran simulasi")
    for result in results:
        line = (
            f"- Putaran {result.get('round')}: {result.get('n_scenarios')} skenario, "
            f"{_percent(result.get('flip_rate'))} berganti kategori, probabilitas "
            f"{_percent(result.get('p_min'))} sampai {_percent(result.get('p_max'))}"
        )
        second = result.get("second_opinion")
        if isinstance(second, dict):
            line += (
                f"; LogReg {_percent(second.get('probability_lr'))} "
                f"({second.get('category_lr')}, hanya informasi)"
            )
        lines.append(line)
    history = state.get("decision_history") or []
    if history:
        lines.append(f"Keputusan triage   : {history[-1].get('basis')}")
    for reason in evaluation.get("reasons") or []:
        lines.append(f"- {reason}")
    return lines


def repair_section(state: PatientState) -> list[str]:
    log = state.get("repair_log") or []
    if not log:
        return []
    return ["PERBAIKAN DATA", *(f"- {entry}" for entry in log)]


def revision_section(state: PatientState) -> list[str]:
    """Saat report dijalankan ulang setelah ditolak reviewer: catat apa yang diperbaiki."""
    if state.get("review_passed") is not False:
        return []
    notes = state.get("review_notes") or []
    lines = [f"REVISI LAPORAN KE-{int(state.get('review_round') or 0)}"]
    lines += [f"- diperbaiki: {note}" for note in notes] or ["- disusun ulang dari State"]
    return lines


def loop_sections(state: PatientState) -> str:
    """Teks tambahan graph loop; kosong pada graph linear (laporan lama tidak berubah)."""
    blocks = [b for b in (repair_section(state), confidence_section(state),
                          revision_section(state)) if b]
    return "".join("\n\n" + "\n".join(block) for block in blocks)


def report_node(state: PatientState) -> PatientState:
    """Menyusun laporan berdasarkan hasil seluruh node."""

    category = state.get("risk_category")

    if category not in ("LOW", "HIGH", "UNCERTAIN", "REVIEW"):
        raise ValueError(
            f"Kategori risiko tidak valid: {category}"
        )

    patient_id = state.get("patient_id", "Tidak tersedia")

    validation_status = (
        "VALID" if state.get("is_valid") else "TIDAK VALID"
    )

    notes = state.get("validation_notes", [])
    validation_notes = (
        "\n".join(f"- {note}" for note in notes)
        if notes
        else "Tidak ada catatan."
    )

    # Data REVIEW tidak melewati preprocessing dan model.
    if category == "REVIEW":
        imputed_fields = "Tidak dilakukan"
        probability_text = "Tidak dihitung"

    else:
        fields = state.get("imputed_fields", [])

        imputed_fields = (
            ", ".join(fields)
            if fields
            else "Tidak ada"
        )

        probability = state.get("probability_rf")

        # Jangan menampilkan probabilitas palsu.
        if (
            isinstance(probability, bool)
            or not isinstance(probability, (int, float))
            or not math.isfinite(probability)
            or not 0 <= probability <= 1
        ):
            raise ValueError(
                "Probabilitas Random Forest tidak valid."
            )

        probability_text = f"{probability:.2%}"

    recommendation = state.get("recommendation")

    if not recommendation:
        raise ValueError("Rekomendasi belum tersedia.")

    report = REPORT_TEMPLATE.format(
        patient_id=patient_id,
        validation_status=validation_status,
        validation_notes=validation_notes,
        imputed_fields=imputed_fields,
        probability=probability_text,
        risk_category=category,
        recommendation=recommendation,
        loop_sections=loop_sections(state),
    )

    return {"report": report}
