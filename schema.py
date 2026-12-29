"""Urutan fitur yang dipakai bersama oleh validasi, training, dan inferensi."""

FEATURES = (
    "age", "anaemia", "creatinine_phosphokinase", "diabetes",
    "ejection_fraction", "high_blood_pressure", "platelets",
    "serum_creatinine", "serum_sodium", "sex", "smoking",
)
BINARY_FEATURES = ("anaemia", "diabetes", "high_blood_pressure", "sex", "smoking")
NUMERIC_FEATURES = tuple(name for name in FEATURES if name not in BINARY_FEATURES)
MAX_MISSING = 2

# ---------- kontrak loop (fase 7) ----------
# Nilai prototype yang disepakati tim berdasarkan eksperimen data uji, bukan standar klinis.
NEAR_BAND = 0.05                  # |p - 0.30| atau |p - 0.60| < 0.05 -> perlu simulasi
SPLIT_VOTE_RANGE = (0.3, 0.7)     # fraksi suara pohon di rentang ini -> hutan terbelah
FLIP_STABLE = 0.10                # flip_rate < 0.10 -> stabil, berhenti
FLIP_UNSTABLE = 0.30              # flip_rate >= 0.30 -> jelas tidak stabil, berhenti
LOW_UPGRADE_SHARE = 0.20          # LOW naik ke UNCERTAIN jika >= 20% skenario bukan LOW
MAX_REPAIR_ROUNDS = 1
MAX_SIM_ROUNDS = 2
MAX_REVIEW_ROUNDS = 2             # maksimal permintaan revisi sebelum safe_report
KEY_FEATURES = ("serum_creatinine", "ejection_fraction", "serum_sodium", "age")
SIM_SEED = 42
RECURSION_LIMIT = 30              # langkah terburuk 21; default LangGraph 10007 terlalu longgar
