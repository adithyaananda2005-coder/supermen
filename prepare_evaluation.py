"""Siapkan berkas pendukung loop keyakinan TANPA melatih ulang Random Forest.

Pemilik: Niken. Jalankan sekali setelah train_model.py:
    .\\.venv\\Scripts\\python.exe prepare_evaluation.py

Menulis:
- models/train_stats.json      : Q1/median/Q3/min/max atribut numerik data latih
                                 (dipakai simulation untuk skenario imputasi dan batas gangguan).
- models/lr_bundle.joblib      : Logistic Regression untuk second opinion putaran 2
                                 (hanya informasi, tidak ikut memutuskan).
- models/population_eval.json  : ringkasan loop keyakinan pada 60 pasien data uji
                                 (berapa masuk simulasi, sebaran keyakinan, metrik LogReg).

Skrip terpisah dari train_model.py supaya rf_bundle.joblib dan docs/evaluasi_terbaru.md
tidak tersentuh: P001 tetap 85.72%.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from nodes.simulation import (
    DATA_PATH, LR_PATH, RANDOM_STATE, STATS_PATH, TEST_SIZE, compute_train_stats, fit_lr_pipeline,
)
from schema import FEATURES

BASE_DIR = Path(__file__).resolve().parent
POPULATION_PATH = BASE_DIR / "models" / "population_eval.json"


def test_split() -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(DATA_PATH)
    _, X_test, _, y_test = train_test_split(
        data[list(FEATURES)], data["DEATH_EVENT"],
        test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=data["DEATH_EVENT"],
    )
    return X_test, y_test


def lr_metrics(pipeline) -> dict:
    X_test, y_test = test_split()
    probability = pipeline.predict_proba(X_test)[:, list(pipeline.classes_).index(1)]
    predicted = (probability >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_test, predicted)), 4),
        "precision": round(float(precision_score(y_test, predicted, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predicted, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probability)), 4),
    }


def population_summary() -> dict:
    """Jalankan cleaning -> classification -> triage -> evaluator <-> simulation per pasien uji."""
    from nodes.classification import classification_node
    from nodes.cleaning import cleaning_node
    from nodes.evaluator import evaluator_node
    from nodes.simulation import simulation_node
    from nodes.triage import triage_loop_node
    from schema import MAX_SIM_ROUNDS

    X_test, _ = test_split()
    entered, confidence, rounds = 0, {"TINGGI": 0, "SEDANG": 0, "RENDAH": 0}, {0: 0, 1: 0, 2: 0}
    upgraded = 0
    for _, row in X_test.iterrows():
        state = {"is_valid": True, "raw_input": {k: float(v) for k, v in row.items()},
                 "simulation_results": [], "decision_history": [], "simulation_round": 0}
        for node in (cleaning_node, classification_node, triage_loop_node, evaluator_node):
            update = node(state)
            for key in ("simulation_results", "decision_history"):
                if key in update:
                    update[key] = state[key] + update[key]
            state.update(update)
        first = state["risk_category"]
        if state["evaluation"]["needs_simulation"]:
            entered += 1
        while state["evaluation"]["needs_simulation"] and state["simulation_round"] < MAX_SIM_ROUNDS:
            for node in (simulation_node, triage_loop_node, evaluator_node):
                update = node(state)
                if node is simulation_node:
                    update["simulation_round"] = state["simulation_round"] + 1
                for key in ("simulation_results", "decision_history"):
                    if key in update:
                        update[key] = state[key] + update[key]
                state.update(update)
        confidence[state["confidence"]] += 1
        rounds[state["simulation_round"]] += 1
        upgraded += first == "LOW" and state["risk_category"] == "UNCERTAIN"
    return {
        "patients": len(X_test),
        "entered_simulation": entered,
        "simulation_rounds": {str(k): v for k, v in rounds.items()},
        "confidence": confidence,
        "low_to_uncertain": upgraded,
    }


def main() -> None:
    stats = compute_train_stats()
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text(json.dumps({"source": "data latih (split 80/20, seed 42)", "numeric": stats},
                                     indent=2), encoding="utf-8")
    print("Statistik kuartil data latih disimpan:", STATS_PATH)

    pipeline = fit_lr_pipeline()
    metrics = lr_metrics(pipeline)
    joblib.dump({"pipeline": pipeline, "features": list(FEATURES), "metrics_test": metrics}, LR_PATH)
    print("Logistic Regression (second opinion) disimpan:", LR_PATH, metrics)

    summary = {"logreg_test": metrics, "loop_keyakinan": population_summary()}
    POPULATION_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Ringkasan loop pada data uji disimpan:", POPULATION_PATH)
    print(json.dumps(summary["loop_keyakinan"], indent=2))


if __name__ == "__main__":
    main()
