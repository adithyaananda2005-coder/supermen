# Panduan bagian Adithya minggu ini

## Hasil dan batas pekerjaan

Bagian Adithya menyediakan State, graph enam node, aturan triage, runner,
konfigurasi graph untuk Studio, serta pengujian. Node Niken dan Devina belum
dikerjakan di branch ini. Demo menggunakan stub yang sengaja diberi label jelas.
Ini bukti orkestrasi berjalan, belum bukti kualitas prediksi pasien.

Fondasi di main boleh langsung di-clone Niken dan Devina. Branch
feat/adithya-orchestration berisi pekerjaan Adithya. Jangan meminta anggota lain
menyalin kode stub sebagai implementasi model mereka.

## Langkah menjalankan

Di laptop anggota, dari folder repository:

```powershell
git switch feat/adithya-orchestration
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --demo --diagram docs/alur_prototype.mmd
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Pada laptop Adithya saat pengerjaan ini, environment berada satu tingkat di atas
repo. Perintah yang telah diuji dari C:/Ai/supermen adalah:

```powershell
..\.venv\Scripts\python.exe main.py --demo
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tidak perlu mengedit Activate.ps1, activate.bat, atau deactivate.bat.
File tersebut dibuat otomatis oleh Python. Memanggil interpreter secara langsung
menghindari kebutuhan mengubah execution policy PowerShell.

## 1 State sebagai catatan bersama

Baca [state.py](../state.py).

- TypedDict mendeskripsikan bentuk dictionary untuk pembaca kode dan pemeriksa tipe.
  Ia bukan pemeriksa nilai klinis otomatis.
- Literal membatasi penulisan kategori menjadi LOW, HIGH, UNCERTAIN, REVIEW.
- total=False mengizinkan input awal hanya memiliki patient_id dan raw_input.
  Hasil seperti probability_rf baru ada setelah node prediksi.
- raw_input menyimpan data sebelum dibersihkan; cleaned_input menyimpan hasil
  preprocessing. Keduanya dipisah agar perubahan dapat ditelusuri.
- probability_rf menggunakan float atau None. None berarti belum dihitung.
  Jangan memakai nol untuk menggantikan tidak adanya prediksi.
- validation_notes dan imputed_fields membuat masalah input tetap terlihat.
- report menjadi keluaran teks akhir.

Contoh perpindahan informasi: classification mengembalikan
{"probability_rf": 0.8}; LangGraph memperbarui State; triage membaca nilai tersebut
dan mengembalikan {"risk_category": "HIGH"}. Node tidak perlu menerima seluruh
hasil sebelumnya sebagai argumen terpisah.

Baca juga [schema.py](../schema.py). FEATURES adalah urutan kolom bersama,
BINARY_FEATURES mencatat lima fitur 0/1, dan NUMERIC_FEATURES mengambil sisanya.
MAX_MISSING=2 adalah batas rancangan yang harus dipakai intake. Memusatkan nama
fitur mengurangi kesalahan ejaan dan urutan ketika tiga orang mengerjakan kode.

## 2 Triage mengubah probabilitas menjadi kategori

Baca [nodes/triage.py](../nodes/triage.py).

Import isfinite dipakai untuk menolak NaN dan infinity. Nilai ini tidak layak
dibandingkan sebagai probabilitas. state.get mengambil probabilitas; field yang
belum ada menghasilkan None sehingga kesalahan dijelaskan secara eksplisit.

Pemeriksaan bool diperlukan karena Python menganggap True/False sebagai turunan
int. Probabilitas harus angka sungguhan, bukan flag validasi. Pemeriksaan rentang
menolak nilai di bawah 0 atau di atas 1.

Urutan if/elif/else:
- kurang dari 0.30 menjadi LOW;
- lebih dari 0.60 menjadi HIGH;
- sisanya menjadi UNCERTAIN, termasuk tepat 0.30 dan 0.60.

Return hanya risk_category. Nilai probabilitas yang sudah ada tetap di State.
Ambang adalah pilihan simulasi yang perlu dievaluasi, bukan pedoman medis.

REVIEW tidak dibuat oleh triage. Intake memberi REVIEW untuk data tidak valid,
lalu graph melewati triage dan model. Ini membedakan kualitas data dengan risiko.

## 3 Graph menghubungkan tugas

Baca [graph.py](../graph.py).

Node adalah alias tipe fungsi: menerima PatientState dan mengembalikan pembaruan
PatientState. TEAM_NODES menyebut lima node milik anggota lain. Node triage
diimpor langsung dari pekerjaan Adithya.

route_after_intake memeriksa is_valid dengan is True dan is False. String "false"
tidak boleh dianggap benar hanya karena string tidak kosong. Jika output intake
bukan bool, fungsi menolak kontrak yang salah.

build_graph menerima mapping nama node ke fungsi. Pola ini membuat graph dapat
diuji dengan stub tanpa mengubah edge yang akan dipakai node asli. Pemeriksaan
missing memastikan semua fungsi yang diperlukan tersedia.

StateGraph(PatientState) menentukan bentuk State.
add_node mendaftarkan fungsi; nama node muncul pada diagram.
add_edge(START, "intake") menentukan titik masuk.
add_conditional_edges memakai hasil route_after_intake untuk memilih cleaning
atau recommendation. Mapping eksplisit membantu diagram menampilkan tujuan
percabangan yang sebenarnya.

Edge berikutnya bersifat tetap: cleaning ke classification, classification ke
triage, lalu recommendation, report, END. compile mengubah rancangan menjadi
graph yang bisa invoke atau stream. START/END adalah penanda, bukan agen.

build_live_graph mengimpor modul nodes.intake, nodes.cleaning, dan seterusnya.
Fungsi dicari dengan nama sesuai kontrak, misalnya intake_node. Import dilakukan
ketika mode asli dipilih agar pekerjaan Adithya tetap dapat diuji mandiri.
Jika modul belum ada, RuntimeError memberi petunjuk integrasi. Jika modul ada
tetapi dependensi internalnya rusak, error aslinya diteruskan agar penyebab
sebenarnya tidak tersembunyi. Tidak ada fallback otomatis ke demo.

## 4 Demo untuk menguji alur secara mandiri

Baca [demo.py](../demo.py).

DEMO_CASES berisi empat skenario yang sudah ditentukan:
stub_low=0.20, stub_high=0.80, stub_uncertain=0.45, dan stub_review tanpa prediksi.
Angka ini bukan keluaran Random Forest. Kegunaannya memastikan semua jalur dapat
dicapai bahkan sebelum model tersedia.

build_demo_graph membuat lima fungsi sementara:
- intake_stub memilih validitas berdasarkan ID skenario, bukan nilai klinis.
- cleaning_stub mengembalikan dictionary kosong, tidak mengimputasi.
- classification_stub mengambil angka dari DEMO_CASES.
- recommendation_stub hanya menyebut kategori tujuan.
- report_stub memberi teks bertanda STUB, tidak menggantikan laporan LangChain.

Kelima fungsi diteruskan ke build_graph yang sama dengan graph asli.
demo_graph adalah objek yang diimpor Studio. Membuat objek graph tidak sama
dengan menjalankan pasien; eksekusi baru terjadi ketika invoke/stream dipanggil.

## 5 Runner dan jejak eksekusi

Baca [main.py](../main.py).

argparse membaca opsi terminal. Kelompok mutually exclusive mengharuskan pengguna
memilih --demo atau --input, sehingga mode simulasi tidak aktif tanpa sengaja.
--diagram bersifat opsional untuk menyimpan representasi Mermaid.

run_case menerima graph dan State awal. Ia membuat salinan hasil, lalu memanggil
graph.stream dengan stream_mode="updates". Setiap hasil berisi nama node dan
dictionary pembaruannya. Nama dicatat pada visited dan perubahan digabungkan ke
final. Return berupa State akhir serta urutan node.

Mode demo membuat State baru untuk setiap ID skenario. Mode input membaca JSON
dengan UTF-8 dan memastikan patient_id berupa string serta raw_input berupa
object. Hanya dua field tersebut disalin; pengguna tidak dapat menyisipkan
risk_category atau probability_rf palsu melalui input awal.

Path digunakan agar path bekerja di Windows maupun sistem lain.
draw_mermaid menghasilkan diagram dari graph aktual, bukan gambar yang
digambar terpisah. parent.mkdir membuat folder tujuan jika diperlukan.

Kode menangkap error input, file, dan implementasi belum tersedia lalu memberi
exit code 1. Hasil normal memberi exit code 0. Pemeriksaan __name__ menjaga
main tidak dijalankan ketika modul hanya diimpor oleh test.

## 6 Konfigurasi Studio dan paket

[langgraph.json](../langgraph.json) mendaftarkan supermen_demo_stub ke
./demo.py:demo_graph. Bagian sebelum titik dua adalah file, sesudahnya objek.
dependencies ["."] menyatakan proyek lokal harus tersedia di lingkungan server.

[pyproject.toml](../pyproject.toml) memberi metadata paket, daftar modul, folder
nodes, dan dependensi yang dibaca dari requirements.txt. Ini mendukung pemasangan
proyek oleh CLI. requirements-studio.txt menambahkan CLI secara terpisah agar
anggota yang hanya melatih model tidak harus memasang server Studio.

Menjalankan Studio adalah langkah tambahan:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-studio.txt
.\.venv\Scripts\langgraph.exe dev
```

Ikuti URL Studio yang dicetak server. Jika layanan meminta API key, gunakan akun
sendiri dan simpan rahasianya lokal, jangan commit. Graph yang ditampilkan masih
bernama supermen_demo_stub. Input Studio:
{"patient_id":"stub_high","raw_input":{}}.

Pada pemeriksaan awal, entry point konfigurasi sudah diimpor dan dijalankan
langsung; server/browser Studio belum diuji. Diagram Markdown tersedia sebagai
visualisasi lokal/GitHub tanpa menunggu layanan Studio.

## 7 Pengujian dan alasan setiap kasus

Baca [tests/test_routing.py](../tests/test_routing.py).

unittest menyediakan runner bawaan Python. subTest memeriksa beberapa nilai
dalam satu jenis pengujian dan menunjukkan nilai mana yang gagal.
Mock menandai fungsi yang tidak boleh dipanggil; patch mengganti import hanya
selama pengujian agar kasus modul belum tersedia tetap bisa diuji setelah merge.

Sembilan test mencakup:
1. Nilai batas 0, 0.30, 0.60, 1 dan nilai di sekitarnya.
2. Probabilitas kosong, string, bool, NaN, infinity dan di luar rentang.
3. is_valid harus bool, bukan angka atau string.
4. Tiga jalur data valid melewati urutan enam node yang benar.
5. REVIEW tidak memanggil cleaning atau model; diverifikasi Mock.
6. Pasien REVIEW setelah HIGH tidak mewarisi probabilitas pasien sebelumnya.
7. Mapping node yang tidak lengkap ditolak.
8. Mode asli tidak diam-diam berubah menjadi stub ketika modul hilang.
9. Diagram dapat dibangun dan memuat nama node.

Ini pengujian orkestrasi. Pengujian akurasi, recall, dan ROC-AUC adalah pekerjaan
Niken; pengujian validasi klinis dan template laporan adalah pekerjaan Devina.

## 8 Menyambungkan pekerjaan teman

1. Gabungkan PR node Niken dan Devina setelah kontrak cocok.
2. Pasang dependensi yang sama dan jalankan train_model.py milik Niken.
3. Jalankan main.py --input examples/patient_valid.json.
4. Jalankan ulang tests setelah integrasi.
5. Tambahkan contoh valid/invalid Devina dan catat hasil nyata.
6. Tambahkan entry graph asli untuk Studio setelah modul lengkap.
7. Baru sebut sistem sebagai prototype prediksi end-to-end.

Jangan mengubah stub menjadi model asli dengan hanya menghapus labelnya.
Untuk rencana delapan node, second_opinion dan explainer ditambahkan setelah
prototype awal berhasil. UNCERTAIN sementara menuju permintaan peninjauan.

## Bahan penjelasan saat responsi

"Saya mengerjakan komunikasi melalui State, alur LangGraph, routing input,
aturan kategori, dan runner. Pengujian routing memakai nilai terkontrol agar
setiap cabang dapat diuji. Model Random Forest dan laporan akhir diintegrasikan
dari pekerjaan anggota lain."

Jelaskan bahwa empat peran fungsional pada PRD tidak sama dengan jumlah orang.
Di prototype awal, beberapa node masih stub sehingga jangan mengklaim model
sudah dilatih atau LangChain report sudah selesai.

Referensi teknis:
- [Graph API LangGraph](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [Server lokal](https://docs.langchain.com/langsmith/local-dev-testing)
