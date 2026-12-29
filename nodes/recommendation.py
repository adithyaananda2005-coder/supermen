
"""Node rekomendasi tindak lanjut berdasarkan kategori simulasi."""

from state import PatientState


# Rekomendasi untuk simulasi akademik, bukan keputusan klinis.
RECOMMENDATIONS = {
    "HIGH": (
        "Prioritaskan peninjauan hasil oleh tenaga kesehatan "
        "untuk menentukan tindak lanjut yang sesuai."
    ),
    "LOW": (
        "Tindak lanjut sesuai penilaian tenaga kesehatan. "
        "Kategori rendah tidak menjamin pasien bebas risiko."
    ),
    "UNCERTAIN": (
        "Hasil prediksi memerlukan peninjauan lebih lanjut "
        "oleh tenaga kesehatan."
    ),
    "REVIEW": (
        "Lengkapi atau periksa ulang data pasien. "
        "Prediksi belum dilakukan karena data tidak valid."
    ),
}


# Tambahan untuk graph loop (fase 7): ditulis hanya jika evaluator menilai keyakinan RENDAH.
LOW_CONFIDENCE_NOTE = (
    "Keyakinan prediksi RENDAH: kategori tidak stabil pada uji ketahanan, "
    "sehingga peninjauan tenaga kesehatan lebih diutamakan."
)


def recommendation_node(state: PatientState) -> PatientState:
    """Menghasilkan rekomendasi berdasarkan kategori risiko."""

    category = state.get("risk_category")

    if category not in RECOMMENDATIONS:
        raise ValueError(
            f"Kategori risiko tidak valid: {category}"
        )

    recommendation = RECOMMENDATIONS[category]

    # Graph linear tidak punya field confidence, jadi teksnya tetap sama persis.
    if category != "REVIEW" and state.get("confidence") == "RENDAH":
        recommendation += " " + LOW_CONFIDENCE_NOTE

    return {
        "recommendation": recommendation
    }
