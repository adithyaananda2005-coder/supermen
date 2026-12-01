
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
{recommendation}

CATATAN PENTING
Sistem ini merupakan prototype untuk simulasi akademik.
Probabilitas model dan kategori risiko bukan penilaian
risiko klinis yang telah tervalidasi.
Sistem bukan alat diagnosis atau pengganti keputusan
tenaga kesehatan.

==================================================
""".strip()
)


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
    )

    return {"report": report}
