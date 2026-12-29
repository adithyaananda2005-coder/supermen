"""Simulation node: uji ketahanan prediksi Random Forest terhadap gangguan kecil.

Pemilik: Niken. Tanpa LLM; deterministik (seed schema.SIM_SEED).

Pertanyaannya: "kalau nilai lab bergeser sedikit, atau nilai yang kosong ternyata
berbeda dari median, apakah kategori triage pasien ini tetap sama?"

Putaran 1 (method "gangguan_50+imputasi"):
- 50 skenario gangguan: setiap atribut numerik digeser acak dengan simpangan baku
  NOISE_SD (2%) dari nilainya, dipotong ke rentang data latih. Atribut biner tetap.
- Jika ada atribut yang diimputasi: tambah skenario imputasi, yaitu setiap atribut
  kosong diisi Q1, median, atau Q3 data latih (3^k kombinasi, k <= 2).
Putaran 2 (method "gangguan_200"):
- 200 skenario gangguan; atribut yang kosong diambil acak di antara Q1 dan Q3.
- Second opinion Logistic Regression (models/lr_bundle.joblib): HANYA informasi,
  tidak pernah dipakai triage atau evaluator untuk memutuskan.

Keluaran: satu SimulationResult (state.py). flip_rate = porsi skenario yang
kategorinya berbeda dari kategori probability_rf. probability_rf tidak diubah.
"""
import itertools
import json
import math
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from nodes.cleaning import load_bundle
from nodes.triage import category_of
from schema import BINARY_FEATURES, FEATURES, NUMERIC_FEATURES, SIM_SEED
from state import PatientState, SimulationResult

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "heart_failure_clinical_records_dataset.csv"
STATS_PATH = BASE_DIR / "models" / "train_stats.json"
LR_PATH = BASE_DIR / "models" / "lr_bundle.joblib"

NOISE_SD = 0.02          # simpangan baku gangguan relatif (2% dari nilai)
ROUND_SCENARIOS = {1: 50, 2: 200}
RANDOM_STATE = 42        # sama dengan train_model.py
TEST_SIZE = 0.2


# ---------- data latih: kuartil dan rentang ----------

def train_split() -> tuple[pd.DataFrame, pd.Series]:
    """Data latih yang sama persis dengan train_model.py (split stratified, seed 42)."""
    from sklearn.model_selection import train_test_split

    data = pd.read_csv(DATA_PATH)
    X_train, _, y_train, _ = train_test_split(
        data[list(FEATURES)], data["DEATH_EVENT"],
        test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=data["DEATH_EVENT"],
    )
    return X_train, y_train


def compute_train_stats() -> dict:
    """Q1, median, Q3, min, max setiap atribut numerik pada data latih."""
    X_train, _ = train_split()
    return {
        name: {
            "q1": float(X_train[name].quantile(0.25)),
            "median": float(X_train[name].median()),
            "q3": float(X_train[name].quantile(0.75)),
            "min": float(X_train[name].min()),
            "max": float(X_train[name].max()),
        }
        for name in NUMERIC_FEATURES
    }


@lru_cache(maxsize=1)
def train_stats() -> dict:
    """Dibaca dari models/train_stats.json (prepare_evaluation.py); dihitung ulang jika tidak ada."""
    if STATS_PATH.exists():
        return json.loads(STATS_PATH.read_text(encoding="utf-8"))["numeric"]
    return compute_train_stats()


# ---------- second opinion: Logistic Regression ----------

def fit_lr_pipeline():
    """Logistic Regression pada data latih yang sama. Tidak menyentuh Random Forest."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X_train, y_train = train_split()
    imputer = ColumnTransformer(
        [("numeric", SimpleImputer(strategy="median"), list(NUMERIC_FEATURES)),
         ("binary", SimpleImputer(strategy="most_frequent"), list(BINARY_FEATURES))],
        remainder="drop",
    )
    pipeline = Pipeline([
        ("imputer", imputer),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    pipeline.fit(X_train, y_train)
    return pipeline


@lru_cache(maxsize=1)
def load_lr_pipeline():
    if LR_PATH.exists():
        bundle = joblib.load(LR_PATH)
        if list(bundle["features"]) != list(FEATURES):
            raise ValueError("Urutan fitur lr_bundle tidak sesuai schema.py.")
        return bundle["pipeline"]
    # Belum dibuat prepare_evaluation.py: latih di memori (cepat, deterministik).
    return fit_lr_pipeline()


# ---------- skenario ----------

def _base_row(raw_input: dict) -> dict[str, float]:
    row = {}
    for name in FEATURES:
        value = raw_input.get(name)
        if value is None or (isinstance(value, str) and not value.strip()):
            row[name] = math.nan
        else:
            row[name] = float(value)
    return row


def perturbation_scenarios(row: dict, imputed: list[str], n: int, rng, fill_imputed: bool) -> pd.DataFrame:
    """n salinan pasien dengan atribut numerik digeser NOISE_SD relatif."""
    stats = train_stats()
    frame = pd.DataFrame([row] * n, columns=list(FEATURES))
    for name in NUMERIC_FEATURES:
        if name in imputed:
            if fill_imputed:
                frame[name] = rng.uniform(stats[name]["q1"], stats[name]["q3"], n)
            continue  # tetap kosong -> diisi median oleh preprocessor
        noisy = frame[name] * (1 + rng.normal(0.0, NOISE_SD, n))
        frame[name] = noisy.clip(stats[name]["min"], stats[name]["max"])
    return frame


def imputation_scenarios(row: dict, imputed: list[str]) -> pd.DataFrame:
    """Setiap atribut kosong diisi Q1, median, atau Q3 data latih (semua kombinasi)."""
    stats = train_stats()
    numeric = [name for name in imputed if name in NUMERIC_FEATURES]
    binary = [name for name in imputed if name in BINARY_FEATURES]
    choices = [[stats[n]["q1"], stats[n]["median"], stats[n]["q3"]] for n in numeric]
    choices += [[0.0, 1.0] for _ in binary]
    rows = []
    for combo in itertools.product(*choices):
        rows.append({**row, **dict(zip(numeric + binary, combo))})
    return pd.DataFrame(rows, columns=list(FEATURES))


def rf_probabilities(frame: pd.DataFrame) -> np.ndarray:
    bundle = load_bundle()
    model = bundle["model"]
    cleaned = bundle["preprocessor"].transform(frame)[list(bundle["features"])]
    return model.predict_proba(cleaned)[:, list(model.classes_).index(1)]


def second_opinion(row: dict, base_category: str) -> dict:
    pipeline = load_lr_pipeline()
    frame = pd.DataFrame([row], columns=list(FEATURES))
    probability = float(pipeline.predict_proba(frame)[0][list(pipeline.classes_).index(1)])
    category = category_of(probability)
    return {"probability_lr": round(probability, 4), "category_lr": category,
            "agrees": category == base_category}


def simulate(state: PatientState, round_no: int) -> SimulationResult:
    probability = state.get("probability_rf")
    if isinstance(probability, bool) or not isinstance(probability, (int, float)):
        raise ValueError("Simulation membutuhkan probability_rf berupa angka.")
    if round_no not in ROUND_SCENARIOS:
        raise ValueError(f"Putaran simulasi {round_no} tidak dikenal (hanya 1 atau 2).")
    raw = state.get("raw_input")
    if not isinstance(raw, dict):
        raise ValueError("Simulation membutuhkan raw_input.")

    base_category = category_of(float(probability))
    row = _base_row(raw)
    imputed = [name for name in FEATURES if math.isnan(row[name])]
    # Seed per putaran: hasil sama setiap dijalankan, tetapi putaran 2 bukan salinan putaran 1.
    rng = np.random.default_rng([SIM_SEED, round_no])

    n = ROUND_SCENARIOS[round_no]
    frames = [perturbation_scenarios(row, imputed, n, rng, fill_imputed=round_no == 2)]
    method = f"gangguan_{n}"
    if round_no == 1 and imputed:
        frames.append(imputation_scenarios(row, imputed))
        method += "+imputasi"
    scenarios = pd.concat(frames, ignore_index=True)

    probabilities = rf_probabilities(scenarios)
    categories = [category_of(float(p)) for p in probabilities]
    counts = {name: categories.count(name) for name in ("LOW", "UNCERTAIN", "HIGH")}
    flip_rate = sum(c != base_category for c in categories) / len(categories)
    return {
        "round": round_no,
        "method": method,
        "n_scenarios": len(categories),
        "p_min": round(float(probabilities.min()), 4),
        "p_max": round(float(probabilities.max()), 4),
        "flip_rate": round(flip_rate, 4),
        "category_counts": counts,
        "seed": SIM_SEED,
        "second_opinion": second_opinion(row, base_category) if round_no == 2 else None,
    }


def simulation_node(state: PatientState) -> PatientState:
    """Tambahkan satu hasil simulasi. Penghitung simulation_round dinaikkan oleh graph."""
    round_no = int(state.get("simulation_round") or 0) + 1
    return {"simulation_results": [simulate(state, round_no)]}
