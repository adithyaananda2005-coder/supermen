"""Aturan kategori untuk prototype; ambang ini bukan standar klinis."""
from math import isfinite

from schema import LOW_UPGRADE_SHARE
from state import Decision, PatientState, RiskCategory

LOW_BELOW = 0.30   # p < 0.30 -> LOW
HIGH_ABOVE = 0.60  # p > 0.60 -> HIGH; 0.30..0.60 (inklusif) -> UNCERTAIN


def _checked_probability(state: PatientState) -> float:
    probability = state.get("probability_rf")
    # bool ditolak walaupun di Python bool termasuk turunan int.
    if isinstance(probability, bool) or not isinstance(probability, (int, float)):
        raise ValueError("probability_rf harus berupa angka, bukan kosong atau teks.")
    if not isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("probability_rf harus finite dan berada dalam rentang 0..1.")
    return probability


def category_of(probability: float) -> RiskCategory:
    if probability < LOW_BELOW:
        return "LOW"
    if probability > HIGH_ABOVE:
        return "HIGH"
    return "UNCERTAIN"


def triage_node(state: PatientState) -> PatientState:
    """Baca probability_rf dan kembalikan risk_category saja."""
    # REVIEW ditetapkan intake untuk data tidak valid; triage tidak menimpanya.
    if state.get("risk_category") == "REVIEW":
        return {}
    return {"risk_category": category_of(_checked_probability(state))}


def _share_not_low(counts: object) -> float | None:
    """Porsi skenario simulasi yang kategorinya bukan LOW; None jika data tidak lengkap."""
    if not isinstance(counts, dict):
        return None
    try:
        values = {name: int(counts.get(name, 0)) for name in ("LOW", "UNCERTAIN", "HIGH")}
    except (TypeError, ValueError):
        return None
    total = sum(values.values())
    if total <= 0 or min(values.values()) < 0:
        return None
    return (values["UNCERTAIN"] + values["HIGH"]) / total


def decide_after_simulation(
    probability: float, results: list, history: list
) -> tuple[RiskCategory, str]:
    """Keputusan triage setelah umpan balik simulasi.

    Aturan yang disepakati tim (hanya ke arah hati-hati):
    - Kategori dasar selalu dari probability_rf; angka itu tidak pernah diubah.
    - LOW naik ke UNCERTAIN jika >= LOW_UPGRADE_SHARE skenario simulasi terakhir
      bukan LOW. Sekali naik, tidak turun lagi pada putaran berikutnya.
    - UNCERTAIN tetap UNCERTAIN. HIGH tidak pernah diturunkan.
    """
    base = category_of(probability)
    if not results:
        return base, f"kategori dari probabilitas RF {probability:.2%}"
    if base != "LOW":
        return base, f"{base} dipertahankan; loop tidak menurunkan atau mengubah kategori ini"

    if any(entry.get("category") == "UNCERTAIN" for entry in history if isinstance(entry, dict)):
        return "UNCERTAIN", "tetap UNCERTAIN; kenaikan dari putaran sebelumnya tidak dibatalkan"

    last = results[-1] if isinstance(results[-1], dict) else {}
    share = _share_not_low(last.get("category_counts"))
    if share is None:
        return base, "LOW dipertahankan; hasil simulasi tidak lengkap"
    if share >= LOW_UPGRADE_SHARE:
        return "UNCERTAIN", (
            f"naik dari LOW: {share:.0%} skenario simulasi putaran {last.get('round', '?')} "
            "bukan LOW (prediksi tidak stabil)"
        )
    return base, f"LOW dipertahankan; hanya {share:.0%} skenario simulasi bukan LOW"


def triage_loop_node(state: PatientState) -> PatientState:
    """Triage untuk graph loop: memutuskan ulang setelah simulasi dan mencatat riwayatnya."""
    # REVIEW dari intake hanya berlaku selama data tidak valid. Setelah repair membuat
    # data valid, nilai REVIEW lama di State tidak boleh menghalangi keputusan baru.
    if state.get("risk_category") == "REVIEW" and state.get("is_valid") is not True:
        return {}

    probability = _checked_probability(state)
    category, basis = decide_after_simulation(
        probability,
        list(state.get("simulation_results") or []),
        list(state.get("decision_history") or []),
    )
    decision: Decision = {
        "round": int(state.get("simulation_round") or 0),
        "category": category,
        "probability": float(probability),
        "basis": basis,
    }
    # decision_history memakai reducer add: item ini ditambahkan, bukan menimpa.
    return {"risk_category": category, "decision_history": [decision]}
