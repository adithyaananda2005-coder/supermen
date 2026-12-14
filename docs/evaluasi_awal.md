# Evaluasi Awal Random Forest

## 1. Informasi Dataset

- Dataset: Heart Failure Clinical Records Dataset
- Jumlah data: 299
- Jumlah kolom awal: 13
- Jumlah fitur: 11
- DEATH_EVENT = 0: 203
- DEATH_EVENT = 1: 96
- Missing values: 0
- Target: DEATH_EVENT
- Kolom time tidak digunakan untuk mencegah data leakage.

## 2. Konfigurasi Model

- Algoritma: Random Forest Classifier
- Jumlah pohon: 100
- Random state: 42
- Class weight: balanced
- Data training: 239
- Data testing: 60
- Pembagian data: stratified 80:20
- Threshold evaluasi: 0.5
- Imputasi numerik: median
- Imputasi biner: modus
- Preprocessing di-fit hanya pada data training.

## 3. Hasil Evaluasi

| Metrik | Nilai |
|---|---:|
| Recall kelas 1 | 0.5263 |
| ROC-AUC | 0.7831 |
| Precision kelas 1 | 0.5000 |
| F1-Score kelas 1 | 0.5128 |
| Accuracy | 0.6833 |

## 4. Confusion Matrix

| Aktual / Prediksi | Kelas 0 | Kelas 1 |
|---|---:|---:|
| Kelas 0 | 31 | 10 |
| Kelas 1 | 9 | 10 |

## 5. Versi Library

- Python: 3.12.10
- Pandas: 3.1.2
- NumPy: 2.5.5
- Scikit-learn: 1.9.1
- Joblib: 1.6.0

## 6. Catatan

Evaluasi menggunakan test set dengan threshold 0.5.
Threshold evaluasi berbeda dari aturan kategori triage.

Model menghasilkan skor probabilitas DEATH_EVENT = 1
selama pengamatan dataset, bukan estimasi risiko klinis
dengan horizon waktu tertentu.

Model merupakan prototype simulasi akademik dan
tidak digunakan sebagai alat diagnosis medis.
