"""Urutan fitur yang dipakai bersama oleh validasi, training, dan inferensi."""

FEATURES = (
    "age", "anaemia", "creatinine_phosphokinase", "diabetes",
    "ejection_fraction", "high_blood_pressure", "platelets",
    "serum_creatinine", "serum_sodium", "sex", "smoking",
)
BINARY_FEATURES = ("anaemia", "diabetes", "high_blood_pressure", "sex", "smoking")
NUMERIC_FEATURES = tuple(name for name in FEATURES if name not in BINARY_FEATURES)
MAX_MISSING = 2

