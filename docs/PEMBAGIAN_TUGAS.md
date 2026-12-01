# Pengerjaan minggu ini

## Adithya

Milik: graph.py, main.py, langgraph.json, nodes/triage.py, tests/test_routing.py.
Koordinasikan state.py dan schema.py sebagai kontrak bersama.
Buat graph enam node, conditional routing setelah intake, triage, runner CLI,
gambar graph, dan pengujian routing. Gunakan stub berlabel untuk bekerja mandiri;
stub tidak boleh disebut model AI asli.

## Niken

Milik: train_model.py, nodes/cleaning.py, nodes/classification.py,
tests/test_model.py, docs/evaluasi_awal.md.
Gunakan CSV di data. Target DEATH_EVENT; buang time. Split stratified 80:20,
random_state=42. Fit imputasi median numerik dan modus biner hanya pada train.
Latih Random Forest dengan class_weight="balanced". Evaluasi recall kelas 1,
ROC-AUC, precision, F1 dan confusion matrix. Cross-validation hanya pada train.
Simpan bundle models/rf_bundle.joblib sesuai kontrak. File model diabaikan Git;
setiap laptop menjalankan train_model.py untuk membuatnya.
Jangan membuat Logistic Regression dulu. Serahkan cara training dan tabel hasil.

## Devina

Milik: nodes/intake.py, nodes/recommendation.py, nodes/report.py,
tests/test_reporting.py, examples kasus tambahan, docs/hasil_uji.md.
Intake memeriksa semua 11 fitur: maksimal 2 nilai kosong boleh diimputasi;
lebih dari 2 atau input tidak masuk akal menghasilkan REVIEW.
Nilai biner harus 0/1; angka harus finite. Sepakati batas simulasi dan satuan.
Jangan mengganti angka salah menjadi nilai kosong secara diam-diam.
Recommendation membaca risk_category. Report menggunakan PromptTemplate
LangChain tanpa LLM. REVIEW tidak menampilkan probabilitas 0, melainkan
"tidak dihitung". Cantumkan simulasi akademik.
Untuk unit test boleh pakai State buatan; hasil uji integrasi harus nyata.

## Urutan integrasi

1. Clone fondasi dan buat branch masing-masing.
2. Implementasikan fungsi sesuai kontrak, uji secara mandiri.
3. Push branch dan buka PR dengan cara menjalankan serta hasil pengujian.
4. Adithya menggabungkan PR yang siap, melatih model, menjalankan contoh.
5. Semua anggota git switch main lalu git pull --ff-only origin main.

Contoh alur Git (ganti branch dan file dengan milik sendiri):

```powershell
git status
git add nodes/cleaning.py nodes/classification.py train_model.py
git commit -m "Tambahkan preprocessing dan model baseline"
git push -u origin feat/niken-model
```

Bukti responsi: diagram, hasil uji input valid dan REVIEW, metrik model asli.
Kasus tinggi/rendah dipilih berdasarkan output model, bukan label yang dikarang.
Kategori meragukan minggu ini meminta peninjauan; belum memanggil model kedua.

