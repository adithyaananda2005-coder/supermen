"""Aturan kategori untuk prototype; ambang ini bukan standar klinis."""
from math import isfinite

from state import PatientState, RiskCategory


def triage_node(state: PatientState) -> PatientState:
    """Baca probabilitas RF dan kembalikan kategori tanpa mengubah field lain."""
    probability = state.get("probability_rf")
    # bool ditolak walaupun di Python bool termasuk turunan int.
    if isinstance(probability, bool) or not isinstance(probability, (int, float)):
        raise ValueError("probability_rf harus berupa angka, bukan kosong atau teks.")
    if not isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("probability_rf harus finite dan berada dalam rentang 0..1.")

    category: RiskCategory
    if probability < 0.30:
        category = "LOW"
    elif probability > 0.60:
        category = "HIGH"
    else:
        category = "UNCERTAIN"
    return {"risk_category": category}
