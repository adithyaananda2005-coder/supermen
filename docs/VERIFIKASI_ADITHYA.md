# Hasil verifikasi bagian Adithya

Tanggal: 8 Desember 2026. Lingkungan: Windows, Python 3.14.2,
LangGraph 1.2.24, langchain-core 1.8.5, scikit-learn 1.9.1, pytest 9.2.0.
Perintah dijalankan memakai environment C:/Ai/.venv.

## A. Di branch feat/adithya-orchestration (tanpa node anggota)

| Pemeriksaan | Hasil |
|---|---|
| `python -m pytest -v` | 45 tes lulus |
| `main.py --demo --diagram docs/alur_prototype.mmd` | P001 lewat 6 node (STUB, UNCERTAIN); P002-INVALID lewat intake → recommendation → report, REVIEW |
| `main.py` (mode asli) | Exit 1 yang diharapkan: "nodes.intake belum tersedia" |
| `graph.py:graph` (Studio) | Dapat di-import, 6 node dan 2 cabang setelah intake |

## B. Simulasi integrasi (belum di main)

Salinan lokal sementara berisi branch ini ditambah file dari
origin/feat/niken-model (dd6dc74) dan origin/feat/devina-reporting (8e7d25d).
Tidak ada merge atau commit. Tujuannya memastikan kontrak cocok sebelum PR
di-merge. Setelah merge, langkah ini harus diulang di main.

| Pemeriksaan | Hasil |
|---|---|
| `python train_model.py` | Recall 0.5263, ROC-AUC 0.7831, Precision 0.5000, F1 0.5128, Accuracy 0.6833 |
| `python -m pytest` (semua tes tim) | 72 tes lulus dan 26 subtes lulus |
| `graph.invoke(P001)` lewat objek Studio | HIGH, p = 0.82 |

| Pasien | Jalur | Probabilitas RF | Kategori |
|---|---|---|---|
| P001 | 6 node | 0.82 | HIGH |
| P002-INVALID (3 atribut kosong) | intake → recommendation → report | tidak dihitung | REVIEW |
| SIM-001 (examples/patient_valid.json) | 6 node | 0.06 | LOW |
| SIM-003 (2 atribut kosong, diimputasi) | 6 node | 0.58 | UNCERTAIN |
| SIM-002 (age = -10) | intake → recommendation → report | tidak dihitung | REVIEW |

Keempat kategori muncul dari keluaran model asli, bukan dari label yang
dikarang. Ambang 0.30 dan 0.60 tetap ambang demonstrasi, belum divalidasi klinis.

## Catatan untuk anggota lain

- Niken: recall masih 52.63% walaupun class_weight="balanced" sudah dipakai.
  Opsi berikutnya: menyetel jumlah pohon/max_depth, atau melaporkan recall pada
  ambang triage. `load_bundle()` belum memakai cache, jadi model dimuat ulang
  dua kali per pasien (di cleaning dan di classification).
- Devina: laporan P001 dan laporan REVIEW sudah terbentuk sesuai checklist.

Server dan browser LangSmith Studio belum diuji di sini; tangkapan layar
diambil Adithya setelah merge.
