
# Supermen

Prototype akademik prioritisasi risiko pasien gagal jantung.
Tim: Adithya, Niken, dan Devina. Framework: LangGraph dan LangChain.
Sistem ini bukan alat diagnosis atau keputusan klinis.

## Status (Fase 8: 6 agen)

Graph produk (`agents/graph.py`) berisi **6 agen** dengan 3 loop. Setiap agen adalah
pembungkus yang memanggil fungsi node lama tanpa mengubahnya (urutan sama dengan
graph 11 node lama, sehingga semua angka identik):

| Agen | Fungsi lama yang dipanggil | Loop | Pemilik fungsi |
|---|---|---|---|
| Penerima | chat_intake, general_answer, out_of_scope, ask_missing, intake, repair | perbaikan data (Penerima -> Penerima, maks 1) | Devina + Adithya (chat) |
| Data | cleaning | | Niken |
| Prediksi | classification (Random Forest) | | Niken |
| Triase | triage | | Adithya |
| Evaluasi | evaluator, simulation | uji ulang simulasi (Evaluasi -> Triase, maks 2) | Niken |
| Laporan | recommendation, report, reviewer, safe_report, chat_response | revisi laporan (Laporan -> Laporan, maks 2) | Devina (+ Adithya: chat_response) |

`graph.build_graph()` (11 node) dipertahankan tanpa diubah sebagai alat uji dan
pembanding (`tests/test_agents.py`). Detail fase 7 (node lama):

| Loop | Node | Batas | Pemilik |
|---|---|---|---|
| Perbaikan data | intake -> repair -> intake | MAX_REPAIR 1 | Devina |
| Keyakinan prediksi | triage -> evaluator -> simulation -> triage | MAX_SIM 2 | Niken (evaluator, simulation), Adithya (triage loop) |
| Pemeriksaan laporan | report -> reviewer -> report, lalu safe_report | MAX_REVIEW 2 | Devina |

- Evaluator: margin ke ambang (< 0.05), suara pohon RF terbelah (30-70%), atau atribut
  kunci diimputasi memicu simulasi. Putaran 1: 50 gangguan + skenario imputasi
  Q1/median/Q3; putaran 2: 200 gangguan + LogReg sebagai info (tidak ikut memutuskan).
  Seed 42. Keyakinan TINGGI/SEDANG/RENDAH.
- Triage dalam loop hanya boleh menaikkan LOW -> UNCERTAIN; HIGH tidak pernah turun.
- Repair hanya mengonversi satuan yang jelas (EF 0.20 -> 20; kreatinin umol/L -> mg/dL)
  dan mencatatnya di `repair_log`.
- Reviewer memeriksa laporan tanpa LLM; gagal terus -> `safe_report` (FALLBACK).
- `recursion_limit` 30; kasus terburuk 21 langkah.
- Random Forest tidak dilatih ulang: P001 tetap HIGH 85.72%.

Pada 60 pasien data uji: 27 pasien masuk loop, keyakinan TINGGI 33 / SEDANG 19 /
RENDAH 8, tidak ada LOW yang naik ke UNCERTAIN (`models/population_eval.json`).
`tests/stubs.py` tetap dipakai untuk uji routing.

## Cara menjalankan

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe train_model.py          # sekali, membuat models/rf_bundle.joblib
.\.venv\Scripts\python.exe prepare_evaluation.py   # sekali, kuartil data latih + LogReg (+-25 detik)
.\.venv\Scripts\python.exe -m pytest -q
```

Runner:

```powershell
.\.venv\Scripts\python.exe main.py                       # 6 agen + 3 loop, 6 pasien (lihat di bawah)
.\.venv\Scripts\python.exe main.py --messages --save docs/hasil_main_loop_6agen.txt
.\.venv\Scripts\python.exe main.py --no-loop --save docs/hasil_main_6agen.txt   # 6 agen tanpa loop
.\.venv\Scripts\python.exe main.py --input examples/patient_valid.json
.\.venv\Scripts\python.exe main.py --demo                # STUB, hanya uji routing
```

Tanpa argumen, main.py menjalankan P001, P002-INVALID, UJI-282 (dekat ambang,
simulasi 2 putaran, keyakinan RENDAH), P001-IMPUTASI (EF dan kreatinin kosong,
0.3577 UNCERTAIN), P003-REPAIR (EF 0.20) dan P004-KREATININ (168 umol/L).
`--no-loop` sama dengan `docs/hasil_main.txt` (graph linear lama) kecuali baris
"Jalur" yang kini berisi nama agen (`docs/hasil_main_6agen.txt`). Jika
`prepare_evaluation.py` belum dijalankan, simulasi menghitung kuartil dan
LogReg di memori (hasil sama, lebih lambat).

Web (offline, tanpa CDN) dan Studio:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
.\.venv\Scripts\langgraph.exe dev   # Studio: graph supermen (6 agen, 3 loop, termasuk chat)
```

### Web tanpa Streamlit (Tahap C: FastAPI + HTML/CSS/JS)

```powershell
.\.venv\Scripts\python.exe run_web.py            # http://127.0.0.1:8000 (opsi --port, --host)
```

Halaman memakai graph 6 agen yang sama. Browser hanya memuat file dari server ini
(CSP `default-src 'self'`, tanpa CDN). Three.js r188 disalin ke `web/static/vendor/three`
beserta LICENSE (MIT) dan VERSION. Groq hanya dipanggil server untuk mengubah kalimat
menjadi 11 atribut. Tanpa `GROQ_API_KEY`, atau dengan `?mode=tanpa_llm`, web berjalan
tanpa LLM (formulir dan pasien contoh).

Tampilan web punya identitas Supermen sendiri: kepala merah tua dengan garis EKG, dan empat
halaman lewat hash, yaitu `#konsultasi`, `#klinik`, `#populasi`, `#alur`. Penafian cukup satu
baris footer: *Simulasi akademik · Dataset UCI Heart Failure (299 pasien) · Bukan alat diagnosis*.

- **Konsultasi:**
  - **Jalur Detak 6 Agen** di atas. Titik agen berdenyut saat bekerja dan menampilkan durasinya.
    Panah oranye muncul untuk loop penerima↺, triase⇄evaluasi, dan laporan↺.
  - **Chat Asisten Jantung Supermen:** kalimat atau tombol *Isi formulir* (11 atribut). Nilai
    formulir tidak lewat Groq.
  - **Monitor Pasien** (panel gelap bergaya monitor bedside): 6 angka vital, 5 indikator ya/tidak,
    meteran setengah lingkaran 0–100% dengan zona 30%/60%, kategori, keyakinan, dan putaran loop.
    Setiap nilai diberi nama agen yang mengisinya.
- **Klinik 3D** (layar penuh):
  - Kamera perspektif miring. Seret untuk memutar dan gulir untuk memperbesar; kamera tidak bisa
    turun ke bawah lantai.
  - Ruangan berdinding tinggi dengan pintu, lantai berwarna per agen, dan bayangan. Petugas dan
    pasien berupa figur low-poly.
  - HUD menampilkan pasien, agen, dan kategori. Log agen ada di laci.
  - Tombol *3D / Diagram*, *Ulangi perjalanan*, *Lihat semua ruangan*, dan tempo 1x/2x/4x.
    *Ulangi perjalanan* tidak memanggil server.
  - *Pasien Baru* membuang adegan 3D lalu membangunnya ulang. Tanpa WebGL (`?klinik=2d`),
    Klinik tampil sebagai denah 2D.
- **Demo Otomatis** (tombolnya menjadi *Stop Demo* saat berjalan; demo digerakkan browser):
  - Urutannya 5 pasien contoh, pertanyaan penutup, lalu pasien dataset tanpa batas dengan
    nama samaran (fiktif). Kalimat diketik ke chat dan diproses 6 agen.
  - Jeda Groq minimal, tunggu saat kena batas 429, jeda baca, batas Pintu Keluar 10, dan
    batas chat 15 pasien diambil dari `auto_demo` lewat `/api/meta`.
  - *Stop Demo* langsung berlaku: stream dibatalkan, lalu tidak ada request lagi.
  - Mode tanpa LLM: pasien dataset dikirim langsung ke graph, kalimat pasien contoh dikirim
    sebagai nilai formulir, dan Groq tidak dipanggil.
- **Populasi:** 60 pasien data uji dibandingkan dengan DEATH_EVENT asli, dari fungsi evaluasi
  yang sama dengan Streamlit (`world_trace.run_population`, `population_metrics`,
  `live_summary`) dan dicocokkan dengan `models/population_eval.json`. Isinya akurasi, presisi,
  recall, confusion matrix, jumlah per kategori, 27 pasien masuk loop, dan keyakinan TINGGI 33 /
  SEDANG 19 / RENDAH 8. Browser tidak menghitung ulang. Baris pasien bisa diklik untuk diputar
  di Klinik 3D.
- **Alur 6 Agen:** diagram graph dengan edge yang dilalui dan jumlah putaran loop.

Perbandingan demo 5 menit tanpa LLM pada mesin yang sama (Tahap C5):

| Ukuran | Web | Streamlit |
|---|---|---|
| CPU server | ±9 s | ±44 s |
| Heap browser | 6,2–6,9 MB, datar | 12,4 → 25,1 MB, naik |
| DOM maksimum | 2479 | 3403 |

| Endpoint | Isi |
|---|---|
| `POST /api/session` | sesi baru (thread LangGraph baru) |
| `POST /api/chat`, `POST /api/answer` | stream SSE per agen: kalimat, formulir, pasien contoh, pasien demo |
| `GET /api/flow`, `GET /api/meta`, `GET /api/examples` | 6 agen dan loop, 11 atribut dan teks footer, 5 pasien contoh |
| `GET /api/report/{id}` | laporan lengkap pasien terakhir |
| `POST /api/auto/start`, `GET /api/auto/next`, `POST /api/auto/stop` | demo otomatis |
| `GET /api/population` | validasi populasi (dihitung sekali per server) |

Tes web: `tests/test_web_api.py`, `tests/test_web_static.py`, `tests/test_web_population.py`.

Baca [penjelasan kode Adithya](docs/PANDUAN_ADITHYA.md),
[jawaban revisi 3 dan tabel State](docs/REVISI_3_INTEGRASI.md),
[diagram graph](docs/ALUR_PROTOTYPE.md), dan
[hasil verifikasi](docs/VERIFIKASI_ADITHYA.md).
Dependensi utama branch ini dipin ke versi yang diuji pada Python 3.14.2.

## Chatbot (Agen Penerima dan Agen Laporan)

Percakapan sudah menjadi bagian graph 6 agen. Agen Penerima memakai LLM Groq
(lewat LangChain) untuk membaca data pasien dari bahasa sehari-hari dan menanyakan
data yang kurang; Agen Laporan menyusun balasan. Probabilitas dan kategori selalu
berasal dari Random Forest (Agen Prediksi) dan Agen Triase, bukan dikarang LLM.
Fungsi dan aturan routing chat ada di [chat_graph.py](chat_graph.py).

1. Pasang dependensi: `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`
   (menambah `langchain-groq`, `python-dotenv`, dan `streamlit`).
2. Salin `.env.example` menjadi `.env`, lalu isi `GROQ_API_KEY=gsk_...` dari
   https://console.groq.com/keys. `GROQ_MODEL` boleh dikosongkan (default
   `openai/gpt-oss-120b`). Jangan commit `.env`.
3. Model harus sudah dilatih (`python train_model.py`).

Mengobrol lewat terminal:

```powershell
.\.venv\Scripts\python.exe chat_cli.py
.\.venv\Scripts\python.exe chat_cli.py "Pasien laki-laki 65 tahun, ..." "CPK 582, trombosit 265 ribu."
```

Halaman web (Streamlit): `.\.venv\Scripts\streamlit.exe run app.py`, lalu buka
http://localhost:8501. Halaman "Konsultasi" berisi chat, kartu hasil, dan panel
data pasien. Halaman "Alur Sistem" menampilkan diagram agen yang dibaca dari
graph asli (`flow_diagram.py`), tabel tugas tiap agen, tabel "agen baru -> fungsi
lama", dan mode langkah demi langkah untuk presentasi.

Tab Chat di LangSmith Studio: jalankan `.\.venv\Scripts\langgraph.exe dev`,
buka URL Studio yang dicetak, pilih graph `supermen`, lalu buka tab Chat.
Satu thread Studio sama dengan satu percakapan; buat thread baru untuk pasien
dari awal. Tes chatbot (`tests/test_chat.py`) memakai LLM palsu dan tidak
memanggil Groq.

## Mulai di laptop sendiri

Clone repository, buka folder supermen di VS Code, lalu jalankan di PowerShell:

```powershell
git clone https://github.com/adithyaananda2005-coder/supermen.git
cd supermen
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Gunakan Python 3.12 atau lebih baru. Ketiga anggota sebaiknya memakai versi minor
yang sama. Interpreter lokal yang tersedia saat penyiapan adalah 3.14.2;
versi lain perlu diuji di laptop masing-masing. Aktivasi environment tidak wajib:
perintah di atas langsung memakai interpreter environment proyek.

Jangan mengedit script activate/deactivate di dalam .venv. Pilih interpreter
.venv/Scripts/python.exe pada VS Code. Jangan mengunggah .venv atau .env.

## Pembagian dan kontrak

Baca [panduan kerja tim](docs/PEMBAGIAN_TUGAS.md) dan
[kontrak integrasi](docs/KONTRAK_INTEGRASI.md) sebelum coding.
Data dan atribusinya ada di [data](data/README.md).
[state.py](state.py) dan [schema.py](schema.py) menjadi kesepakatan bersama.

Setiap anggota membuat branch sendiri dari main:

```powershell
git switch -c feat/niken-model
# Devina menggunakan feat/devina-reporting.
# Adithya menggunakan feat/adithya-orchestration.
```

Commit hanya file yang dikerjakan, push branch, lalu buka pull request ke main.
Jangan ubah kontrak State atau dependensi tanpa memberi tahu anggota lain.
Pemilik repository perlu memberi akses collaborator kepada anggota yang akan push.
Jika belum punya akses, gunakan fork dan pull request.

## Target responsi

- Studi kasus dan tujuan.
- Sumber, ukuran, fitur, dan keterbatasan dataset.
- Gambar orkestrasi dari graph.
- Prototype terintegrasi dan hasil uji yang benar-benar dijalankan.
- Rencana evaluasi lanjutan, second opinion, explainer, dan laporan.

Second opinion dan explainer masuk tahap berikutnya. Enam node alur awal:
intake, cleaning, classification, triage, recommendation, report
(START dan END bukan agen).

## Menjalankan bagian Niken

Niken bertanggung jawab atas pengolahan dataset, preprocessing,
training Random Forest, evaluasi model, cleaning node,
dan classification node.

Branch pengerjaan: `feat/niken-model`.

### 1. File pengerjaan

| File | Fungsi |
|---|---|
| train_model.py | Training, optimasi, dan evaluasi Random Forest |
| nodes/cleaning.py | Preprocessing input pasien dan pemuatan model bundle |
| nodes/classification.py | Menghasilkan probabilitas Random Forest |
| tests/test_model.py | Pengujian preprocessing dan classification |
| models/rf_bundle.joblib | Model dan preprocessor hasil training |
| docs/evaluasi_awal.md | Dokumentasi evaluasi model awal |
| docs/evaluasi_terbaru.md | Dokumentasi evaluasi setelah optimasi |

### 2. Training model

Jalankan perintah berikut dari folder utama repository:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_model.py
```

Training menghasilkan file:

- `models/rf_bundle.joblib`
- `docs/evaluasi_terbaru.md`

Model bundle berisi preprocessor, model Random Forest,
urutan fitur, dan informasi versi library.

File model diabaikan oleh Git melalui aturan `models/*.joblib`
pada .gitignore. Setiap anggota tim perlu menjalankan training
untuk menghasilkan model pada environment masing-masing.

### 3. Informasi dataset

Dataset yang digunakan adalah Heart Failure Clinical Records
Dataset dari UCI Machine Learning Repository.

| Komponen | Keterangan |
|---|---|
| Jumlah data | 299 pasien |
| Jumlah kolom awal | 13 |
| Jumlah fitur input | 11 |
| Target klasifikasi | DEATH_EVENT |
| Jumlah kelas 0 | 203 |
| Jumlah kelas 1 | 96 |
| Missing values pada dataset | 0 |
| Data training | 239 |
| Data testing | 60 |
| Pembagian dataset | Stratified 80:20 |
| Random state | 42 |

Sumber dataset:

https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records

### 4. Atribut input model

| No. | Atribut | Keterangan | Satuan/Nilai |
|---|---|---|---|
| 1 | age | Usia pasien | Tahun |
| 2 | anaemia | Status anemia | 0 atau 1 |
| 3 | creatinine_phosphokinase | Kadar enzim CPK dalam darah | mcg/L |
| 4 | diabetes | Status diabetes | 0 atau 1 |
| 5 | ejection_fraction | Persentase darah yang dipompa keluar dari ventrikel pada setiap kontraksi | % |
| 6 | high_blood_pressure | Status tekanan darah tinggi | 0 atau 1 |
| 7 | platelets | Jumlah trombosit dalam darah | kiloplatelets/mL |
| 8 | serum_creatinine | Kadar kreatinin dalam darah | mg/dL |
| 9 | serum_sodium | Kadar natrium dalam darah | mEq/L |
| 10 | sex | Jenis kelamin pasien | 0 = perempuan, 1 = laki-laki |
| 11 | smoking | Status merokok | 0 atau 1 |

Atribut DEATH_EVENT digunakan sebagai target klasifikasi:

- 0: Tidak terjadi kematian selama periode pengamatan.
- 1: Terjadi kematian selama periode pengamatan.

Kolom time tidak digunakan sebagai fitur karena menunjukkan
durasi follow-up yang belum tentu tersedia ketika prediksi
awal dilakukan. Penggunaan atribut tersebut berpotensi
menimbulkan data leakage.

### 5. Preprocessing dan cleaning node

Preprocessing dilakukan menggunakan ColumnTransformer
dan SimpleImputer dengan ketentuan berikut:

- Fitur numerik diimputasi menggunakan median.
- Fitur biner diimputasi menggunakan modus.
- Maksimal dua atribut kosong dapat ditangani.
- Input dengan lebih dari dua atribut kosong tidak diproses
  oleh cleaning node.
- Cleaning node hanya menerima input dengan status valid.
- Nilai fitur biner harus berupa 0 atau 1.
- Nilai numerik harus finite.
- Preprocessing dilatih hanya menggunakan data training,
  termasuk pada setiap fold cross validation.
- Urutan fitur mengikuti kontrak FEATURES pada schema.py.

Cleaning node menghasilkan dua field:

- cleaned_input: Dictionary berisi 11 atribut numerik.
- imputed_fields: Daftar atribut yang mengalami imputasi.

### 6. Optimasi pemuatan model

Fungsi load_bundle() pada nodes/cleaning.py menggunakan
decorator lru_cache(maxsize=1).

Cache digunakan untuk menghindari pembacaan file model
secara berulang ketika cleaning dan classification node
menggunakan model bundle yang sama.

Hasil pengujian cache:

```text
Same bundle: True
CacheInfo(hits=1, misses=1, maxsize=1, currsize=1)
```

Jika model dilatih ulang, proses aplikasi perlu dijalankan
ulang atau cache perlu dibersihkan agar model terbaru
dapat digunakan.

### 7. Optimasi Random Forest

Model awal menggunakan RandomForestClassifier dengan
100 pohon dan class_weight balanced.

Optimasi model dilakukan menggunakan GridSearchCV dengan
Stratified 5-Fold Cross Validation terhadap 48 kombinasi
hyperparameter, sehingga menghasilkan 240 proses fitting.

Hyperparameter yang diuji:

| Parameter | Kombinasi |
|---|---|
| n_estimators | 100, 200 |
| max_depth | None, 5, 10 |
| min_samples_leaf | 1, 3 |
| class_weight | balanced, balanced_subsample, {0:1, 1:3}, {0:1, 1:4} |

Pemilihan konfigurasi terbaik dilakukan berdasarkan
F1-score cross validation pada data training.

Konfigurasi terbaik yang diperoleh:

| Parameter | Nilai |
|---|---|
| n_estimators | 200 |
| max_depth | 5 |
| min_samples_leaf | 1 |
| class_weight | balanced |
| random_state | 42 |
| Threshold evaluasi | 0.5 |

### 8. Hasil cross validation

| Metrik | Nilai |
|---|---:|
| Recall | 66.17% |
| Precision | 62.48% |
| F1-Score | 63.33% |
| ROC-AUC | 77.92% |

Hasil tersebut merupakan rata-rata skor cross validation
dari konfigurasi model terpilih pada data training.

### 9. Perbandingan hasil evaluasi model

Evaluasi dilakukan menggunakan 60 data testing dengan
threshold klasifikasi sebesar 0.5.

| Metrik | Model Awal | Model Terbaru |
|---|---:|---:|
| Accuracy | 68.33% | 71.67% |
| Precision | 50.00% | 54.55% |
| Recall | 52.63% | 63.16% |
| F1-Score | 51.28% | 58.54% |
| ROC-AUC | 78.31% | 80.49% |

Hasil evaluasi menunjukkan peningkatan recall dari
52.63% menjadi 63.16%, atau sebesar 10.53 poin persentase.

Model terbaru berhasil mendeteksi 12 dari 19 kasus positif,
sedangkan model awal mendeteksi 10 dari 19 kasus positif.

### 10. Confusion matrix

Confusion matrix model awal:

| Aktual / Prediksi | Kelas 0 | Kelas 1 |
|---|---:|---:|
| Kelas 0 | 31 | 10 |
| Kelas 1 | 9 | 10 |

Confusion matrix model terbaru:

| Aktual / Prediksi | Kelas 0 | Kelas 1 |
|---|---:|---:|
| Kelas 0 | 31 | 10 |
| Kelas 1 | 7 | 12 |

Jumlah false negative berkurang dari 9 menjadi 7,
sedangkan jumlah true positive meningkat dari 10 menjadi 12.

Dokumentasi evaluasi lengkap:

- [Evaluasi awal Random Forest](docs/evaluasi_awal.md)
- [Evaluasi terbaru Random Forest](docs/evaluasi_terbaru.md)

### 11. Classification node

Classification node menerima cleaned_input yang telah
diproses oleh cleaning node.

Model Random Forest menggunakan predict_proba() untuk
menghasilkan skor probabilitas kelas DEATH_EVENT = 1.

Output classification node:

- probability_rf: Nilai probabilitas antara 0 dan 1.

Penentuan kategori risiko dilakukan oleh triage node
berdasarkan kontrak berikut:

| Kondisi | Kategori |
|---|---|
| p < 0.30 | LOW |
| 0.30 <= p <= 0.60 | UNCERTAIN |
| p > 0.60 | HIGH |
| Input tidak valid | REVIEW |

Threshold kategori tersebut berbeda dari threshold
evaluasi klasifikasi model sebesar 0.5.

### 12. Pengujian model

Jalankan perintah berikut:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest tests/test_model.py -v
```

Pengujian mencakup:

| No. | Pengujian | Hasil |
|---|---|---|
| 1 | Classification setelah imputasi | PASSED |
| 2 | Probabilitas classification | PASSED |
| 3 | Classification tanpa cleaning | PASSED |
| 4 | Cleaning input lengkap | PASSED |
| 5 | Cleaning atribut kosong | PASSED |
| 6 | Penanganan input tidak valid | PASSED |
| 7 | Struktur model bundle | PASSED |
| 8 | Ketersediaan model | PASSED |
| 9 | Penanganan atribut kosong melebihi batas | PASSED |

Hasil pengujian terakhir:

```text
9 passed in 2.34s
```

Environment pengujian Niken menggunakan Python 3.12.10.

### 13. Pengujian pasien simulasi

Pengujian dilakukan menggunakan data pasien simulasi
pada examples/patient_valid.json.

Perintah pengujian cleaning dan classification node:

```powershell
python -c "import json; from nodes.cleaning import cleaning_node; from nodes.classification import classification_node; state = json.load(open('examples/patient_valid.json', encoding='utf-8')); state['is_valid'] = True; state.update(cleaning_node(state)); state.update(classification_node(state)); print(json.dumps(state, indent=2))"
```

Hasil pengujian:

| Komponen | Hasil |
|---|---|
| Patient ID | SIM-001 |
| Jumlah atribut input | 11 |
| Cleaning node | Berhasil |
| Classification node | Berhasil |
| Imputed fields | [] |
| Probability RF | 0.19363166021640538 |
| Interpretasi kategori triage | LOW |

Pengujian menggunakan model Random Forest asli, bukan stub.

Status is_valid ditetapkan secara manual untuk menguji
cleaning dan classification node secara terpisah.
Kategori LOW merupakan interpretasi berdasarkan aturan
triage, bukan hasil eksekusi triage node pada pengujian ini.

### 14. Keterbatasan model

- Dataset memiliki jumlah sampel yang relatif terbatas.
- Model masih menghasilkan false negative.
- Skor probabilitas belum dikalibrasi secara khusus.
- Evaluasi awal dan terbaru menggunakan test set yang sama.
- Model belum melalui validasi eksternal.
- Threshold kategori risiko belum divalidasi secara klinis.
- Model tidak menghasilkan estimasi risiko kematian dengan
  horizon waktu klinis tertentu.
- Sistem merupakan prototype simulasi akademik dan tidak
  digunakan sebagai alat diagnosis atau pengambilan
  keputusan klinis.

### 15. Rencana pengembangan lanjutan

Pengembangan berikutnya dapat mencakup:

- Logistic Regression sebagai second opinion.
- Feature importance sebagai dasar pengembangan explainer.
- Evaluasi lanjutan terhadap performa model.
- Integrasi dengan keseluruhan alur multi-agen.

Pengembangan lanjutan dilakukan setelah integrasi enam
node utama selesai dan telah diverifikasi oleh tim.


### 16. Verifikasi pasien P001 sesuai pembagian tugas

Pengujian tambahan dilakukan menggunakan data pasien P001
yang tersedia pada main.py sesuai dokumen pembagian tugas
Tim Supermen.

Perintah pengujian:

```powershell
python -c "import json; from main import P001; from nodes.cleaning import cleaning_node; from nodes.classification import classification_node; state = {**P001, 'is_valid': True}; state.update(cleaning_node(state)); state.update(classification_node(state)); print(json.dumps(state, indent=2))"
```

Hasil pengujian:

| Komponen | Hasil |
|---|---|
| Patient ID | P001 |
| Jumlah atribut | 11 |
| Cleaning node | Berhasil |
| Classification node | Berhasil |
| Imputed fields | [] |
| Probability RF | 0.8571610340507765 |
| Skor probabilitas | 85.72% |
| Interpretasi kategori triage | HIGH |

Pengujian menggunakan model Random Forest asli hasil
optimasi, bukan stub. Status is_valid ditetapkan secara
manual untuk menguji cleaning dan classification node
secara terpisah.

### 17. Hasil pengujian akhir

Pengujian seluruh test suite dilakukan setelah optimasi
Random Forest dan penambahan cache model bundle.

```powershell
python -m pytest -v
```

Hasil pengujian:

- Pengujian model: 9 passed.
- Pengujian routing: 22 passed.
- Pengujian triage: 23 passed.
- Total: 54 passed.
- Waktu pengujian: 3.50 detik.

Seluruh pengujian yang tersedia berhasil. Beberapa
pengujian routing masih menggunakan stub sehingga
verifikasi integrasi seluruh node asli tetap dilakukan
setelah semua pull request anggota tim digabungkan.
