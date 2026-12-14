# Panduan bagian Adithya

Bagian Adithya: aturan triage, graph enam node, runner, konfigurasi Studio,
STUB pengujian, dan tes. Jawaban revisi 3 ada di
[REVISI_3_INTEGRASI.md](REVISI_3_INTEGRASI.md).

## Langkah menjalankan

```powershell
git switch feat/adithya-orchestration
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe main.py --demo --diagram docs/alur_prototype.mmd
```

Di laptop Adithya, environment berada satu tingkat di atas repo, jadi pakai
`..\.venv\Scripts\python.exe`.

## 1 State sebagai catatan bersama

[state.py](../state.py) adalah satu dictionary yang dibawa dari node ke node.
Setiap node membaca field yang ia butuhkan, lalu mengembalikan hanya field yang
ia ubah. LangGraph menggabungkannya ke State. Contoh: classification
mengembalikan `{"probability_rf": 0.82}`, lalu triage membaca angka itu dan
mengembalikan `{"risk_category": "HIGH"}`. Node tidak saling memanggil langsung.

`total=False` artinya input awal cukup berisi patient_id dan raw_input.
`probability_rf = None` artinya belum dihitung; nol tidak dipakai sebagai pengganti.

## 2 nodes/triage.py: probabilitas menjadi kategori

1. Jika risk_category sudah REVIEW (ditetapkan intake), triage mengembalikan
   `{}`, yaitu tidak mengubah apa pun.
2. Probabilitas harus angka sungguhan. None, teks, dan bool ditolak. Bool ikut
   ditolak karena di Python `True` dihitung sebagai angka 1.
3. NaN, infinity, dan angka di luar 0..1 ditolak dengan ValueError.
4. Aturan: p < 0.30 LOW; p > 0.60 HIGH; sisanya UNCERTAIN, termasuk tepat 0.30
   dan tepat 0.60.

Ambang ditulis sebagai konstanta `LOW_BELOW` dan `HIGH_ABOVE` agar mudah dilihat.
Ambang ini untuk demonstrasi, bukan pedoman klinis.

## 3 graph.py: menyambung enam node

Urutan kerja `build_graph`:

1. **Pilih fungsi node.** Parameter `nodes` boleh berisi pengganti (misalnya
   STUB untuk tes). Node yang tidak diberikan diambil dari `nodes/<nama>.py`
   dengan nama fungsi `<nama>_node`, sesuai kontrak integrasi.
2. **`StateGraph(PatientState)`** membuat kerangka graph yang memakai State bersama.
3. **`add_node(nama, fungsi)`** mendaftarkan keenam node.
4. **`add_edge(START, "intake")`** menetapkan intake sebagai node pertama.
5. **`add_conditional_edges("intake", route_after_intake, {...})`**: lihat bagian 4.
6. **`add_edge`** untuk jalur tetap: cleaning → classification → triage →
   recommendation → report → END.
7. **`compile()`** mengubah rancangan menjadi graph yang bisa dijalankan
   dengan `invoke` atau `stream`.

Variabel `graph` di akhir file adalah objek yang dibaca LangSmith Studio.
Membuat graph tidak sama dengan menjalankan pasien. Pasien baru diproses ketika
`invoke` atau `stream` dipanggil.

Ada dua mode pemuatan node:
- `build_graph()` (dipakai main.py) bersifat **ketat**. Kalau ada file node yang
  belum ada, langsung muncul RuntimeError yang jelas.
- `build_graph(allow_missing=True)` (dipakai untuk `graph` Studio) tetap bisa
  menggambar diagram sebelum PR masuk. Node yang hilang diganti penanda yang
  **gagal keras** saat dijalankan. Tidak ada probabilitas palsu.

Kalau file node ada tetapi isinya rusak (misalnya joblib belum terpasang), error
aslinya diteruskan supaya penyebabnya tidak tersembunyi.

## 4 add_conditional_edges dengan bahasa sederhana

`add_edge` adalah jalan satu arah: setelah A pasti ke B.
`add_conditional_edges` adalah **persimpangan**: setelah A, sebuah fungsi
memeriksa State dan memilih jalan.

```python
builder.add_conditional_edges(
    "intake",                 # persimpangan berada setelah node intake
    route_after_intake,       # fungsi yang memilih jalan
    {"cleaning": "cleaning", "recommendation": "recommendation"},
)
```

`route_after_intake` membaca `is_valid`:
- `True` → mengembalikan "cleaning": data lanjut ke cleaning, model, dan triage.
- `False` → mengembalikan "recommendation": data tidak valid **melompati**
  cleaning, classification, dan triage. Kategorinya sudah REVIEW dari intake.
- Selain bool (None, "false", 0) → ValueError, karena kontrak intake dilanggar.

Dictionary ketiga memetakan nilai kembalian ke nama node tujuan. Dengan peta
itu, diagram Studio bisa menggambar kedua cabang sebagai garis putus-putus.
Pengecekan memakai `is True`/`is False` agar string "false" tidak dianggap benar.

## 5 main.py: menjalankan pasien

- Tanpa argumen: P001 dan P002-INVALID (3 atribut kosong) memakai node asli.
- `--input file.json`: satu pasien dari file. Hanya patient_id dan raw_input
  yang diambil, jadi kategori atau probabilitas tidak bisa disisipkan dari JSON.
- `--demo`: memakai STUB dari tests/stubs.py, ditandai "MODE STUB".
- `--diagram file.mmd`: menyimpan diagram Mermaid dari graph yang dijalankan.
- `--save file.txt`: menyimpan keluaran terminal (UTF-8) sebagai bukti responsi.

`run_case` memakai `graph.stream(..., stream_mode="updates")` sehingga setiap
langkah menghasilkan nama node beserta perubahannya. Dari situ urutan jalur
(`intake -> cleaning -> ...`) bisa dicetak. Setiap pasien mulai dengan State
baru, jadi hasil pasien sebelumnya tidak terbawa.

## 6 langgraph.json

```json
{"dependencies": ["."], "graphs": {"supermen": "./graph.py:graph"}}
```

Bagian sebelum titik dua adalah nama file, sesudahnya nama variabel. Studio
dijalankan dengan `langgraph dev` (lihat REVISI_3_INTEGRASI.md).

## 7 tests/stubs.py dan tes

STUB adalah pengganti sementara untuk node Niken dan Devina. Probabilitasnya
ditentukan manual (0.20, 0.45, 0.80) dan **bukan** model AI. STUB disimpan di
folder tests agar tidak tertukar dengan node asli.

[test_triage.py](../tests/test_triage.py):
- batas 0.2999, 0.30, 0.3001, 0.5999, 0.60, 0.6001, 0, dan 1;
- None, NaN, ±infinity, -0.01, 1.01, teks, dan bool ditolak;
- REVIEW tidak diubah; triage hanya mengembalikan risk_category.

[test_routing.py](../tests/test_routing.py):
- router setelah intake, termasuk penolakan is_valid yang bukan bool;
- data tidak valid **tidak** memanggil cleaning maupun classification
  (dibuktikan dengan Mock yang langsung gagal bila dipanggil);
- alur valid LOW, UNCERTAIN, dan HIGH melewati keenam node sampai report;
- State tidak bocor antar pasien;
- node asli yang hilang ditolak (mode ketat) atau gagal keras (mode Studio);
- langgraph.json menunjuk ke graph.py:graph; main.py --demo berjalan.

## 8 Setelah PR Niken dan Devina masuk

1. `git switch main` lalu `git pull --ff-only origin main`.
2. `python train_model.py` untuk membuat models/rf_bundle.joblib.
3. `python -m pytest`. Semua tes tim harus lulus.
4. `python main.py --save docs/hasil_main.txt` untuk bukti P001 dan REVIEW.
5. `langgraph dev`, jalankan P001 di Studio, lalu ambil tangkapan layar.

Tidak perlu mengubah graph.py: node asli otomatis dipakai begitu file-nya ada.
Simulasi langkah ini sudah dicoba di salinan lokal; hasilnya ada di
[VERIFIKASI_ADITHYA.md](VERIFIKASI_ADITHYA.md).

## Bahan penjelasan saat responsi

"Setiap node hanya membaca dan menulis State bersama. Graph menentukan urutan.
Setelah intake ada conditional edge: data valid lanjut ke model, data tidak
valid langsung ke rekomendasi dan laporan dengan kategori REVIEW. Triage
mengubah probabilitas Random Forest menjadi LOW, UNCERTAIN, atau HIGH dengan
ambang demonstrasi 0.30 dan 0.60."

Referensi: [Graph API LangGraph](https://docs.langchain.com/oss/python/langgraph/graph-api)
