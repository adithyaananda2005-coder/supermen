# Hasil verifikasi bagian Adithya

Tanggal: 1 Desember 2026. Lingkungan: Windows, Python 3.14.2.
LangGraph 1.2.24; langchain-core 1.8.5.
Perintah dijalankan dari folder repository memakai environment C:/Ai/.venv.

| Pemeriksaan | Hasil |
|---|---|
| Dataset | 299 baris, 96 kelas 1, 11 fitur input, tidak ada sel kosong |
| Import State dan schema | Berhasil |
| unittest discover -s tests -v | 9 test lulus |
| main.py --demo | Empat skenario STUB selesai |
| Ekspor Mermaid dari graph | Berhasil |
| main.py --input examples/patient_valid.json | Exit 1 yang diharapkan: nodes.intake belum tersedia |
| Entry point langgraph.json | Dapat diimpor, invoke REVIEW berhasil |
| pip check | Tidak ada dependensi rusak |

## Hasil routing STUB

| Skenario | Probabilitas buatan | Kategori | Jalur |
|---|---|---|---|
| stub_low | 0.20 | LOW | intake → cleaning → classification → triage → recommendation → report |
| stub_high | 0.80 | HIGH | intake → cleaning → classification → triage → recommendation → report |
| stub_uncertain | 0.45 | UNCERTAIN | intake → cleaning → classification → triage → recommendation → report |
| stub_review | Tidak dihitung | REVIEW | intake → recommendation → report |

Hasil ini membuktikan alur, bukan performa model. Server dan browser LangSmith
Studio belum diuji. Belum ada model terlatih, metrik klinis, atau report LangChain
asli karena implementasi tersebut milik Niken dan Devina.
