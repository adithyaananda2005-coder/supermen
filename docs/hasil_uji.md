# Hasil Pengujian – Validasi, Rekomendasi, dan Pelaporan

## 1. Informasi Pengujian

- Proyek: Supermen AI
- Penanggung jawab: Devina
- Branch: `feat/devina-reporting`
- Python: 3.12.10
- Metode pengujian: Manual testing dan unit testing
- Framework pengujian: Python unittest

## 2. Komponen yang Diimplementasikan

| File | Fungsi |
|---|---|
| `nodes/intake.py` | Validasi kelengkapan, tipe, dan kewajaran data pasien. |
| `nodes/recommendation.py` | Penyusunan rekomendasi berdasarkan kategori risiko simulasi. |
| `nodes/report.py` | Penyusunan laporan menggunakan LangChain PromptTemplate. |
| `examples/patient_review.json` | Contoh input pasien tidak valid. |
| `examples/patient_imputed.json` | Contoh input pasien dengan dua fitur kosong. |
| `tests/test_reporting.py` | Pengujian otomatis terhadap ketiga node. |

## 3. Hasil Pengujian Manual

| Skenario | Hasil aktual | Status |
|---|---|---|
| Input lengkap dan valid | Data diterima | PASS |
| Dua fitur kosong | Data diteruskan untuk imputasi | PASS |
| Usia negatif | Kategori REVIEW | PASS |
| Rekomendasi LOW | Rekomendasi sesuai kategori | PASS |
| Rekomendasi HIGH | Rekomendasi sesuai kategori | PASS |
| Rekomendasi UNCERTAIN | Rekomendasi sesuai kategori | PASS |
| Rekomendasi REVIEW | Pemeriksaan ulang data | PASS |
| Laporan HIGH dengan State simulasi | Laporan berhasil ditampilkan | PASS |
| Laporan REVIEW | Probabilitas tidak dihitung | PASS |

## 4. Hasil Unit Testing

Perintah pengujian:

`python -m unittest tests.test_reporting -v`

| Komponen | Total | Berhasil | Gagal |
|---|---:|---:|---:|
| Intake Node | 12 | 12 | 0 |
| Recommendation Node | 2 | 2 | 0 |
| Report Node | 4 | 4 | 0 |
| **Total** | **18** | **18** | **0** |

Output terminal:

```
Ran 18 tests in 0.009s

OK
```

Seluruh unit test berhasil tanpa error maupun failure.

## 5. Cakupan Pengujian

- Validasi input lengkap dan tidak lengkap.
- Penanganan maksimal dua fitur kosong.
- Penolakan nilai nonnumerik, NaN, dan Infinity.
- Validasi fitur biner dan batas numerik simulasi.
- Pemeriksaan bahwa input asli tidak berubah.
- Rekomendasi untuk seluruh kategori risiko.
- Penolakan kategori dan probabilitas yang tidak valid.
- Penyusunan laporan menggunakan LangChain.
- Komunikasi Intake, Recommendation, dan Report pada skenario REVIEW.

## 6. Batasan Pengujian

Pengujian dilakukan secara mandiri sebelum integrasi dengan LangGraph dan model Random Forest. Probabilitas yang digunakan dalam unit test merupakan nilai simulasi, bukan hasil prediksi model terlatih.

Batas validasi CPK tidak negatif dan platelets lebih dari nol merupakan usulan validasi teknis yang masih memerlukan kesepakatan tim. Batas numerik lainnya mengikuti rancangan simulasi akademik, bukan standar klinis tervalidasi.

## 7. Kesimpulan

Ketiga node telah berhasil diimplementasikan dan melewati seluruh pengujian mandiri. Komponen siap diajukan untuk code review dan integrasi dengan Cleaning Node, Classification Node, serta Triage Node.

Sistem merupakan prototype akademik dan bukan alat diagnosis atau pengganti keputusan tenaga kesehatan.