
"""Cleaning node untuk preprocessing input pasien."""

from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from schema import FEATURES, BINARY_FEATURES, MAX_MISSING
from state import PatientState


# ==================================================
# 1. KONFIGURASI PATH MODEL
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "rf_bundle.joblib"


# ==================================================
# 2. MEMUAT MODEL BUNDLE DENGAN CACHE
# ==================================================

@lru_cache(maxsize=1)
def load_bundle():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model belum tersedia. "
            "Jalankan train_model.py terlebih dahulu."
        )

    bundle = joblib.load(MODEL_PATH)

    if list(bundle["features"]) != list(FEATURES):
        raise ValueError(
            "Urutan fitur model tidak sesuai schema.py."
        )

    return bundle


# ==================================================
# 3. CLEANING NODE
# ==================================================

def cleaning_node(state: PatientState) -> dict:

    if not state.get("is_valid", False):
        raise ValueError(
            "Cleaning hanya menerima input yang valid."
        )

    raw_input = state["raw_input"]

    bundle = load_bundle()

    preprocessor = bundle["preprocessor"]
    features = bundle["features"]

    numeric_input = {}
    imputed_fields = []

    # Mengubah input menjadi numerik.
    for feature in features:

        value = raw_input.get(feature)

        # Menangani fitur yang kosong.
        if value is None or (
            isinstance(value, str)
            and not value.strip()
        ):

            numeric_input[feature] = np.nan
            imputed_fields.append(feature)

        else:

            try:
                numeric_value = float(value)

            except (TypeError, ValueError):
                raise ValueError(
                    f"Fitur {feature} bukan nilai numerik."
                )

            if not np.isfinite(numeric_value):
                raise ValueError(
                    f"Fitur {feature} tidak finite."
                )

            if (
                feature in BINARY_FEATURES
                and numeric_value not in (0, 1)
            ):
                raise ValueError(
                    f"Fitur {feature} harus bernilai 0 atau 1."
                )

            numeric_input[feature] = numeric_value

    # Maksimal dua fitur kosong.
    if len(imputed_fields) > MAX_MISSING:
        raise ValueError(
            "Jumlah fitur kosong melebihi batas."
        )

    # Membentuk DataFrame sesuai urutan fitur.
    input_df = pd.DataFrame(
        [numeric_input],
        columns=features,
    )

    # Menggunakan preprocessing yang sudah dilatih.
    # Tidak melakukan fit ulang.
    cleaned_df = preprocessor.transform(input_df)

    # Memastikan urutan fitur tetap sesuai kontrak.
    cleaned_df = cleaned_df[features]

    # Mengubah hasil menjadi dictionary numerik.
    cleaned_input = {
        feature: float(cleaned_df.iloc[0][feature])
        for feature in features
    }

    # Mengembalikan perubahan field State saja.
    return {
        "cleaned_input": cleaned_input,
        "imputed_fields": imputed_fields,
    }
