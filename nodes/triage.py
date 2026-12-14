"""Aturan kategori untuk prototype; ambang ini bukan standar klinis."""
from math import isfinite

from state import PatientState, RiskCategory

LOW_BELOW = 0.30   # p < 0.30 -> LOW
HIGH_ABOVE = 0.60  # p > 0.60 -> HIGH; 0.30..0.60 (inklusif) -> UNCERTAIN


def triage_node(state: PatientState) -> PatientState:
    """Baca probability_rf dan kembalikan risk_category saja."""
    # REVIEW ditetapkan intake untuk data tidak valid; triage tidak menimpanya.
    if state.get("risk_category") == "REVIEW":
        return {}

    probability = state.get("probability_rf")
    # bool ditolak walaupun di Python bool termasuk turunan int.
    if isinstance(probability, bool) or not isinstance(probability, (int, float)):
        raise ValueError("probability_rf harus berupa angka, bukan kosong atau teks.")
    if not isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("probability_rf harus finite dan berada dalam rentang 0..1.")

    category: RiskCategory
    if probability < LOW_BELOW:
        category = "LOW"
    elif probability > HIGH_ABOVE:
        category = "HIGH"
    else:
        category = "UNCERTAIN"
    return {"risk_category": category}
