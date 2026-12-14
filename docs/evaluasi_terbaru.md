# Evaluasi Terbaru Random Forest

Penanggung jawab: Niken
Tim: Supermen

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
- Optimasi: GridSearchCV
- Cross validation: Stratified 5-Fold
- Jumlah pohon: 200
- Maximum depth: 5
- Minimum samples leaf: 1
- Class weight: balanced
- Random state: 42
- Data training: 239
- Data testing: 60
- Pembagian data: stratified 80:20
- Threshold evaluasi: 0.5
- Imputasi numerik: median
- Imputasi biner: modus
- Pemilihan parameter berdasarkan F1-score cross validation.
- Preprocessing dilakukan di dalam pipeline cross validation.
- Data testing tidak digunakan dalam pemilihan parameter.

## 3. Hasil Cross Validation

| Metrik | Nilai |
|---|---:|
| Recall | 0.6617 |
| Precision | 0.6248 |
| F1-Score | 0.6333 |
| ROC-AUC | 0.7792 |

## 4. Perbandingan Hasil Evaluasi

| Metrik | Model Awal | Model Terbaru |
|---|---:|---:|
| Accuracy | 0.6833 | 0.7167 |
| Precision | 0.5000 | 0.5455 |
| Recall | 0.5263 | 0.6316 |
| F1-Score | 0.5128 | 0.5854 |
| ROC-AUC | 0.7831 | 0.8049 |

Perubahan recall: +10.53 poin persentase.

## 5. Confusion Matrix

| Aktual / Prediksi | Kelas 0 | Kelas 1 |
|---|---:|---:|
| Kelas 0 | 31 | 10 |
| Kelas 1 | 7 | 12 |

## 6. Versi Library

- Python: 3.12.10
- Pandas: 3.1.2
- NumPy: 2.5.5
- Scikit-learn: 1.9.1
- Joblib: 1.6.0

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
