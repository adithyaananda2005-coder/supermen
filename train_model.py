
"""Training dan evaluasi model Random Forest Tim Supermen.
Revisi model: Niken.
"""

from pathlib import Path
import platform

import pandas as pd
import numpy as np
import sklearn
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
)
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

REPORT_PATH = BASE_DIR / "docs" / "evaluasi_terbaru.md"

RANDOM_STATE = 42
TEST_SIZE = 0.2
THRESHOLD = 0.5


def train_model():

    # ==================================================
    # 2. MEMBACA DAN MEMERIKSA DATASET
    # ==================================================

    print("=" * 55)
    print("TRAINING RANDOM FOREST - TIM SUPERMEN")
    print("REVISI MODEL - NIKEN")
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

    # Menjaga urutan fitur sesuai kontrak integrasi.
    feature_order = ColumnTransformer(
        transformers=[
            ("ordered", "passthrough", list(FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    feature_order.set_output(transform="pandas")

    print("\n[3] Konfigurasi preprocessing berhasil")

    # ==================================================
    # 5. OPTIMASI RANDOM FOREST
    # ==================================================

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("feature_order", feature_order),
            (
                "model",
                RandomForestClassifier(
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )

    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 5, 10],
        "model__min_samples_leaf": [1, 3],
        "model__class_weight": [
            "balanced",
            "balanced_subsample",
            {0: 1, 1: 3},
            {0: 1, 1: 4},
        ],
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring={
            "recall": "recall",
            "precision": "precision",
            "f1": "f1",
            "roc_auc": "roc_auc",
        },
        refit="f1",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        error_score="raise",
    )

    print("\n[4] Hyperparameter tuning dimulai")

    # Tuning hanya menggunakan data training.
    grid_search.fit(X_train, y_train)

    best_pipeline = grid_search.best_estimator_

    best_params = grid_search.best_params_
    best_index = grid_search.best_index_

    cv_recall = grid_search.cv_results_[
        "mean_test_recall"
    ][best_index]

    cv_precision = grid_search.cv_results_[
        "mean_test_precision"
    ][best_index]

    cv_f1 = grid_search.cv_results_[
        "mean_test_f1"
    ][best_index]

    cv_roc_auc = grid_search.cv_results_[
        "mean_test_roc_auc"
    ][best_index]

    print("\nParameter terbaik:")
    for parameter, value in best_params.items():
        print(f"{parameter}: {value}")

    print("\nHasil Cross Validation:")
    print(f"CV Recall    : {cv_recall:.4f}")
    print(f"CV Precision : {cv_precision:.4f}")
    print(f"CV F1-Score  : {cv_f1:.4f}")
    print(f"CV ROC-AUC   : {cv_roc_auc:.4f}")

    # Mempertahankan struktur bundle sebelumnya.
    preprocessor = best_pipeline.named_steps["preprocessor"]
    model = best_pipeline.named_steps["model"]

    X_test_clean = preprocessor.transform(X_test)
    X_test_clean = X_test_clean[list(FEATURES)]

    print("\nTraining Random Forest berhasil")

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

    baseline_recall = 10 / 19
    recall_change = recall - baseline_recall

    print("\n[5] Hasil Evaluasi Model Terbaru")
    print("-" * 40)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nPerbandingan Recall:")
    print(f"Recall awal    : {baseline_recall:.2%}")
    print(f"Recall terbaru : {recall:.2%}")
    print(
        f"Perubahan      : "
        f"{recall_change * 100:+.2f} poin persentase"
    )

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

    report = f"""# Evaluasi Terbaru Random Forest

Penanggung jawab: Niken
Tim: Supermen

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
- Optimasi: GridSearchCV
- Cross validation: Stratified 5-Fold
- Jumlah pohon: {model.n_estimators}
- Maximum depth: {model.max_depth}
- Minimum samples leaf: {model.min_samples_leaf}
- Class weight: {model.class_weight}
- Random state: {RANDOM_STATE}
- Data training: {len(X_train)}
- Data testing: {len(X_test)}
- Pembagian data: stratified 80:20
- Threshold evaluasi: {THRESHOLD}
- Imputasi numerik: median
- Imputasi biner: modus
- Pemilihan parameter berdasarkan F1-score cross validation.
- Preprocessing dilakukan di dalam pipeline cross validation.
- Data testing tidak digunakan dalam pemilihan parameter.

## 3. Hasil Cross Validation

| Metrik | Nilai |
|---|---:|
| Recall | {cv_recall:.4f} |
| Precision | {cv_precision:.4f} |
| F1-Score | {cv_f1:.4f} |
| ROC-AUC | {cv_roc_auc:.4f} |

## 4. Perbandingan Hasil Evaluasi

| Metrik | Model Awal | Model Terbaru |
|---|---:|---:|
| Accuracy | 0.6833 | {accuracy:.4f} |
| Precision | 0.5000 | {precision:.4f} |
| Recall | 0.5263 | {recall:.4f} |
| F1-Score | 0.5128 | {f1:.4f} |
| ROC-AUC | 0.7831 | {roc_auc:.4f} |

Perubahan recall: {recall_change * 100:+.2f} poin persentase.

## 5. Confusion Matrix

| Aktual / Prediksi | Kelas 0 | Kelas 1 |
|---|---:|---:|
| Kelas 0 | {tn} | {fp} |
| Kelas 1 | {fn} | {tp} |

## 6. Versi Library

- Python: {versions["python"]}
- Pandas: {versions["pandas"]}
- NumPy: {versions["numpy"]}
- Scikit-learn: {versions["scikit-learn"]}
- Joblib: {versions["joblib"]}

## 7. Catatan dan Keterbatasan

Evaluasi menggunakan test set dengan threshold 0.5.
Threshold evaluasi berbeda dari aturan kategori triage.

Optimasi dilakukan dengan variasi hyperparameter dan
bobot kelas untuk meningkatkan kemampuan klasifikasi,
dengan mempertimbangkan keseimbangan precision dan recall.

Test set yang sama digunakan untuk membandingkan model
awal dan model terbaru. Hasilnya bukan validasi eksternal
yang sepenuhnya independen.

Model menghasilkan skor probabilitas DEATH_EVENT = 1
selama pengamatan dataset, bukan estimasi risiko klinis
dengan horizon waktu tertentu.

Skor probabilitas belum dikalibrasi secara khusus.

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
