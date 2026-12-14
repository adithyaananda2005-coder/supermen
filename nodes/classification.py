"""Classification node menggunakan model Random Forest."""

import math
import pandas as pd

from schema import FEATURES
from state import PatientState
from nodes.cleaning import load_bundle


# ==================================================
# 1. CLASSIFICATION NODE
# ==================================================

def classification_node(state: PatientState) -> dict:

    # Memastikan input telah melewati validasi.
    if not state.get("is_valid", False):
        raise ValueError(
            "Classification hanya menerima input valid."
        )

    # Memastikan proses cleaning telah dilakukan.
    if "cleaned_input" not in state:
        raise ValueError(
            "Input belum melalui proses cleaning."
        )

    cleaned_input = state["cleaned_input"]

    # Memuat model Random Forest yang sudah dilatih.
    bundle = load_bundle()

    model = bundle["model"]
    features = bundle["features"]

    # Memastikan seluruh fitur tersedia.
    missing_features = [
        feature
        for feature in FEATURES
        if feature not in cleaned_input
    ]

    if missing_features:
        raise ValueError(
            f"Fitur tidak lengkap: {missing_features}"
        )

    # Menyusun input sesuai urutan fitur model.
    input_df = pd.DataFrame(
        [
            {
                feature: cleaned_input[feature]
                for feature in features
            }
        ],
        columns=features,
    )

    # Tidak melakukan preprocessing ulang.
    # Input sudah diproses oleh cleaning_node.

    # Menentukan posisi kelas DEATH_EVENT = 1.
    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            "Model tidak memiliki kelas DEATH_EVENT = 1."
        )

    class_index = classes.index(1)

    # Menghasilkan probabilitas prediksi.
    probabilities = model.predict_proba(input_df)

    probability_rf = float(
        probabilities[0][class_index]
    )

    # Memastikan probabilitas valid.
    if (
        not math.isfinite(probability_rf)
        or not 0 <= probability_rf <= 1
    ):
        raise ValueError(
            "Probabilitas model berada di luar rentang 0-1."
        )

    # Mengembalikan perubahan field State saja.
    return {
        "probability_rf": probability_rf,
    }