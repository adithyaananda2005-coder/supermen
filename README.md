# Supermen

Prototype akademik prioritisasi risiko pasien gagal jantung.
Tim: Adithya, Niken, dan Devina. Framework: LangGraph dan LangChain.
Sistem ini bukan alat diagnosis atau keputusan klinis.

## Status awal

Fondasi bersama ada di main. Branch feat/adithya-orchestration menambahkan
graph, triage, runner, demo STUB, pengujian, dan konfigurasi Studio.
Model Niken dan laporan Devina belum diimplementasikan di branch ini.
Target minggu ini adalah integrasi prototype, bukan menyelesaikan seluruh PRD.

## Menjalankan bagian Adithya

Setelah setup environment, jalankan dari branch ini:

```powershell
.\.venv\Scripts\python.exe main.py --demo --diagram docs/alur_prototype.mmd
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Demo berisi probabilitas buatan untuk memeriksa routing. Mode asli dijalankan
dengan `main.py --input examples/patient_valid.json` setelah node anggota dan
model tersedia; tidak ada fallback otomatis ke STUB.

Baca [penjelasan kode Adithya](docs/PANDUAN_ADITHYA.md),
[diagram graph](docs/ALUR_PROTOTYPE.md), dan
[hasil verifikasi](docs/VERIFIKASI_ADITHYA.md).
Dependensi utama branch ini dipin ke versi yang diuji pada Python 3.14.2.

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
