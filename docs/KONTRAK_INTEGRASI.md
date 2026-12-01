# Kontrak integrasi minggu ini

Setiap node menerima PatientState dan mengembalikan dictionary perubahan,
bukan mereset seluruh State. Nama fungsi:

| Modul | Fungsi | Pemilik |
|---|---|---|
| nodes/intake.py | intake_node | Devina |
| nodes/cleaning.py | cleaning_node | Niken |
| nodes/classification.py | classification_node | Niken |
| nodes/triage.py | triage_node | Adithya |
| nodes/recommendation.py | recommendation_node | Devina |
| nodes/report.py | report_node | Devina |

Input awal: patient_id dan raw_input (11 nama fitur dalam schema.py).
Setiap pasien memulai State baru. Jangan menggunakan hasil pasien sebelumnya.
Input kosong berarti field tidak ada, null, atau string kosong; NaN/infinity
yang diberikan eksplisit adalah input tidak valid. Angka desimal menggunakan titik.

intake menghasilkan is_valid dan validation_notes. Jika tidak valid, wajib
mengisi risk_category="REVIEW", probability_rf=None, imputed_fields=[].
Jika valid, cleaning mengonversi string numerik dan memakai imputer tersimpan.
cleaned_input berupa dictionary 11 float dengan nama fitur asli, bukan array.
imputed_fields mencatat field yang kosong pada input.

classification menghasilkan probability_rf, probabilitas kelas 1, bukan label.
Pilih kolom predict_proba berdasarkan classes_, jangan menebak urutan kelas.
triage: p < 0.30 LOW; 0.30 sampai 0.60 inklusif UNCERTAIN; p > 0.60 HIGH.
Ambang untuk demonstrasi, belum tervalidasi klinis.
recommendation menghasilkan teks, report menghasilkan teks melalui LangChain.
Semua node harus dapat di-import tanpa training atau membaca file model terlebih dulu.

## Bundle Niken

models/rf_bundle.joblib berisi dictionary dengan key:
- features: list 11 fitur sesuai schema.FEATURES.
- preprocessor: ColumnTransformer yang sudah fit; imputasi numerik median,
  biner most_frequent. Gunakan verbose_feature_names_out=False dan
  set_output(transform="pandas") agar nama kolom bisa dikembalikan.
- model: RandomForestClassifier yang fit pada hasil preprocessing yang
  diurutkan kembali sesuai features.
- versions: versi Python, scikit-learn, pandas, joblib.

cleaning: input satu baris DataFrame, transform dengan preprocessor, susun ulang
kolom sesuai features, kembalikan dictionary. classification: buat DataFrame
dengan urutan yang sama dan panggil model langsung; jangan transform lagi.
Seluruh path model dihitung dari lokasi modul/proyek, bukan path laptop pribadi.
Model yang belum tersedia harus menimbulkan pesan jelas untuk menjalankan training,
bukan beralih diam-diam ke probabilitas buatan.

## Kriteria selesai bersama

Data invalid tidak memanggil cleaning maupun model. Report tetap dihasilkan.
Uji batas 0.30 dan 0.60. Tolak probabilitas non-finite atau di luar 0..1.
Pisahkan data stub pengujian dari hasil Random Forest asli.

