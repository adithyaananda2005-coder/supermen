"""Training dan evaluasi model Random Forest Tim Supermen."""

from pathlib import Path
import platform

import pandas as pd
import numpy as np
import sklearn
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from schema import FEATURES, BINARY_FEATURES, NUMERIC_FEATURES


# ==================================================
# 1. KONFIGURASI PATH
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "heart_failure_clinical_records_dataset.csv"
)

MODEL_PATH = BASE_DIR / "models" / "rf_bundle.joblib"

REPORT_PATH = BASE_DIR / "docs" / "evaluasi_awal.md"

RANDOM_STATE = 42
TEST_SIZE = 0.2
THRESHOLD = 0.5


def train_model():

    # ==================================================
    # 2. MEMBACA DAN MEMERIKSA DATASET
    # ==================================================

    print("=" * 55)
    print("TRAINING RANDOM FOREST - TIM SUPERMEN")
    print("=" * 55)

    df = pd.read_csv(DATA_PATH)

    print("\n[1] Pemeriksaan Dataset")
    print("Jumlah baris :", df.shape[0])
    print("Jumlah kolom :", df.shape[1])

    print("\nDistribusi kelas:")
    print(df["DEATH_EVENT"].value_counts())

    print("\nMissing values:")
    print(df.isnull().sum())

    # Menggunakan 11 fitur sesuai schema.py.
    # Kolom time tidak digunakan.
    X = df[list(FEATURES)].copy()
    y = df["DEATH_EVENT"].copy()

    # ==================================================
    # 3. MEMBAGI DATA TRAINING DAN TESTING
    # ==================================================

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("\n[2] Pembagian Dataset")
    print("Data training :", len(X_train))
    print("Data testing  :", len(X_test))

    # ==================================================
    # 4. PREPROCESSING
    # ==================================================

    # Median untuk fitur numerik.
    # Modus untuk fitur biner.
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                SimpleImputer(strategy="median"),
                list(NUMERIC_FEATURES),
            ),
            (
                "binary",
                SimpleImputer(strategy="most_frequent"),
                list(BINARY_FEATURES),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    preprocessor.set_output(transform="pandas")

    # Fit hanya menggunakan data training.
    X_train_clean = preprocessor.fit_transform(X_train)

    # Data testing hanya ditransformasi.
    X_test_clean = preprocessor.transform(X_test)

    # Mengembalikan urutan fitur sesuai kontrak.
    X_train_clean = X_train_clean[list(FEATURES)]
    X_test_clean = X_test_clean[list(FEATURES)]

    print("\n[3] Preprocessing berhasil")

    # ==================================================
    # 5. TRAINING RANDOM FOREST
    # ==================================================

    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X_train_clean, y_train)

    print("\n[4] Training Random Forest berhasil")

    # ==================================================
    # 6. EVALUASI MODEL
    # ==================================================

    class_index = list(model.classes_).index(1)

    y_probability = model.predict_proba(
        X_test_clean
    )[:, class_index]

    y_pred = (y_probability >= THRESHOLD).astype(int)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(y_test, y_probability)

    cm = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print("\n[5] Hasil Evaluasi Model")
    print("-" * 40)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    # ==================================================
    # 7. MENYIMPAN MODEL BUNDLE
    # ==================================================

    versions = {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }

    bundle = {
        "preprocessor": preprocessor,
        "model": model,
        "features": list(FEATURES),
        "versions": versions,
    }

    MODEL_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    joblib.dump(bundle, MODEL_PATH)

    print("\n[6] Model berhasil disimpan")
    print(MODEL_PATH)

    # ==================================================
    # 8. DOKUMENTASI EVALUASI
    # ==================================================

    report = f"""# Evaluasi Awal Random Forest

## 1. Informasi Dataset

- Dataset: Heart Failure Clinical Records Dataset
- Jumlah data: {len(df)}
- Jumlah kolom awal: {df.shape[1]}
- Jumlah fitur: {len(FEATURES)}
- DEATH_EVENT = 0: {(y == 0).sum()}
- DEATH_EVENT = 1: {(y == 1).sum()}
- Missing values: {df.isnull().sum().sum()}
- Target: DEATH_EVENT
- Kolom time tidak digunakan untuk mencegah data leakage.

## 2. Konfigurasi Model

- Algoritma: Random Forest Classifier
- Jumlah pohon: 100
- Random state: {RANDOM_STATE}
- Class weight: balanced
- Data training: {len(X_train)}
- Data testing: {len(X_test)}
- Pembagian data: stratified 80:20
- Threshold evaluasi: {THRESHOLD}
- Imputasi numerik: median
- Imputasi biner: modus
- Preprocessing di-fit hanya pada data training.

## 3. Hasil Evaluasi

| Metrik | Nilai |
|---|---:|
| Recall kelas 1 | {recall:.4f} |
| ROC-AUC | {roc_auc:.4f} |
| Precision kelas 1 | {precision:.4f} |
| F1-Score kelas 1 | {f1:.4f} |
| Accuracy | {accuracy:.4f} |

## 4. Confusion Matrix

| Aktual / Prediksi | Kelas 0 | Kelas 1 |
|---|---:|---:|
| Kelas 0 | {tn} | {fp} |
| Kelas 1 | {fn} | {tp} |

## 5. Versi Library

- Python: {versions["python"]}
- Pandas: {versions["pandas"]}
- NumPy: {versions["numpy"]}
- Scikit-learn: {versions["scikit-learn"]}
- Joblib: {versions["joblib"]}

## 6. Catatan

Evaluasi menggunakan test set dengan threshold 0.5.
Threshold evaluasi berbeda dari aturan kategori triage.

Model menghasilkan skor probabilitas DEATH_EVENT = 1
selama pengamatan dataset, bukan estimasi risiko klinis
dengan horizon waktu tertentu.

Model merupakan prototype simulasi akademik dan
tidak digunakan sebagai alat diagnosis medis.
"""

    REPORT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    REPORT_PATH.write_text(
        report,
        encoding="utf-8",
    )

    print("\n[7] Dokumentasi evaluasi berhasil disimpan")
    print(REPORT_PATH)

    print("\n" + "=" * 55)
    print("TRAINING DAN EVALUASI SELESAI")
    print("=" * 55)

    return bundle


if __name__ == "__main__":
    train_model()