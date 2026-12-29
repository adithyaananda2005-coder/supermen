"""Evaluator node: menilai seberapa yakin kita pada prediksi Random Forest.

Pemilik: Niken. Tanpa LLM; semua angka dihitung dari model dan State.

Yang dihitung:
- margin        : jarak probability_rf ke ambang triage terdekat (0.30 atau 0.60).
- vote_fraction : porsi pohon (dari 200) yang memilih DEATH_EVENT = 1.
- se            : galat baku rata-rata probabilitas pohon (sebaran antarpohon).
- imputed_key   : atribut kunci (schema.KEY_FEATURES) yang diisi imputasi.

Aturan (kontrak schema.py):
- Putaran 0 (belum ada simulasi): minta simulasi jika margin < NEAR_BAND, suara pohon
  terbelah (SPLIT_VOTE_RANGE), atau ada atribut kunci yang diimputasi.
- Setelah simulasi: flip_rate < FLIP_STABLE -> stabil, berhenti (SEDANG);
  flip_rate >= FLIP_UNSTABLE -> jelas tidak stabil, berhenti (RENDAH);
  di antaranya -> minta putaran berikutnya, kecuali MAX_SIM_ROUNDS sudah tercapai
  (berhenti, belum konvergen, RENDAH).
Evaluator hanya memberi rekomendasi; batas putaran tetap ditegakkan router di graph.py.
"""
import math

import numpy as np
import pandas as pd

from nodes.cleaning import load_bundle
from schema import (
    FEATURES, FLIP_STABLE, FLIP_UNSTABLE, KEY_FEATURES, MAX_SIM_ROUNDS, NEAR_BAND,
    SPLIT_VOTE_RANGE,
)
from state import PatientState

THRESHOLDS = (0.30, 0.60)


def _checked_probability(state: PatientState) -> float:
    probability = state.get("probability_rf")
    if isinstance(probability, bool) or not isinstance(probability, (int, float)):
        raise ValueError("Evaluator membutuhkan probability_rf berupa angka.")
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("probability_rf harus berada dalam rentang 0..1.")
    return float(probability)


def margin_of(probability: float) -> float:
    """Jarak ke ambang triage terdekat."""
    return min(abs(probability - t) for t in THRESHOLDS)


def forest_votes(cleaned_input: dict) -> tuple[float | None, float | None]:
    """Porsi pohon yang memilih kelas 1 dan galat baku rata-rata hutan.

    cleaned_input sudah melewati preprocessor (cleaning_node), jadi langsung ke pohon.
    """
    if not isinstance(cleaned_input, dict) or any(f not in cleaned_input for f in FEATURES):
        return None, None
    model = load_bundle()["model"]
    row = pd.DataFrame([{f: cleaned_input[f] for f in FEATURES}], columns=list(FEATURES))
    index = list(model.classes_).index(1)
    # Setiap pohon dilatih pada array tanpa nama kolom; kirim array agar tidak ada peringatan.
    values = row.to_numpy(dtype=float)
    per_tree = np.array([tree.predict_proba(values)[0][index] for tree in model.estimators_])
    vote_fraction = float((per_tree > 0.5).mean())
    se = float(per_tree.std(ddof=1) / math.sqrt(len(per_tree)))
    return round(vote_fraction, 4), round(se, 4)


def _first_round(margin: float, vote: float | None, imputed_key: list[str]):
    reasons = []
    if margin < NEAR_BAND:
        reasons.append(f"margin {margin:.3f} < {NEAR_BAND} (dekat ambang triage)")
    low, high = SPLIT_VOTE_RANGE
    if vote is not None and low <= vote <= high:
        reasons.append(f"suara pohon terbelah: {vote:.0%} pohon memilih DEATH_EVENT=1")
    if imputed_key:
        reasons.append("atribut kunci diimputasi: " + ", ".join(imputed_key))
    if reasons:
        return True, False, "SEDANG", reasons
    vote_text = "-" if vote is None else f"{vote:.0%}"
    return False, True, "TINGGI", [
        f"margin {margin:.3f} jauh dari ambang dan suara pohon tegas ({vote_text} memilih kelas 1)"
    ]


def _after_simulation(flip: float, rounds: int):
    if flip < FLIP_STABLE:
        return False, True, "SEDANG", [f"flip_rate {flip:.2f} < {FLIP_STABLE}: kategori stabil"]
    if flip >= FLIP_UNSTABLE:
        return False, True, "RENDAH", [
            f"flip_rate {flip:.2f} >= {FLIP_UNSTABLE}: prediksi jelas tidak stabil"
        ]
    if rounds >= MAX_SIM_ROUNDS:
        return False, False, "RENDAH", [
            f"flip_rate {flip:.2f} masih ambigu setelah {MAX_SIM_ROUNDS} putaran (batas)"
        ]
    return True, False, "SEDANG", [
        f"flip_rate {flip:.2f} di antara {FLIP_STABLE} dan {FLIP_UNSTABLE}: perlu putaran berikutnya"
    ]


def evaluator_node(state: PatientState) -> PatientState:
    """Tulis evaluation dan confidence. Tidak mengubah probability_rf atau kategori."""
    probability = _checked_probability(state)
    margin = round(margin_of(probability), 4)
    vote, se = forest_votes(state.get("cleaned_input") or {})
    imputed_key = [f for f in state.get("imputed_fields") or [] if f in KEY_FEATURES]
    results = [r for r in state.get("simulation_results") or [] if isinstance(r, dict)]
    rounds = int(state.get("simulation_round") or 0)

    if not results:
        needs, converged, confidence, reasons = _first_round(margin, vote, imputed_key)
    else:
        flip = float(results[-1].get("flip_rate") or 0.0)
        needs, converged, confidence, reasons = _after_simulation(flip, rounds)

    return {
        "evaluation": {
            "margin": margin,
            "vote_fraction": vote,
            "se": se,
            "imputed_key": imputed_key,
            "needs_simulation": needs,
            "converged": converged,
            "reasons": reasons,
        },
        "confidence": confidence,
    }
