# Revisi 3: bagaimana node terintegrasi

Penanggung jawab: Adithya. Bahan slide responsi.

## Ringkasan satu kalimat

Enam node LangGraph saling berkomunikasi lewat **satu State bersama**
(`PatientState` di [state.py](../state.py)). Node-node itu disambung di
[graph.py](../graph.py) dengan pola praktikum `add_node`, `add_edge`, dan
`add_conditional_edges`.

## Diagram

```mermaid
graph TD;
	__start__([START]) --> intake;
	intake -. "is_valid = True" .-> cleaning;
	intake -. "is_valid = False" .-> recommendation;
	cleaning --> classification;
	classification --> triage;
	triage --> recommendation;
	recommendation --> report;
	report --> __end__([END]);
```

Garis putus-putus adalah conditional edge: jalurnya dipilih saat program
berjalan. Garis penuh adalah edge tetap. Diagram asli hasil `draw_mermaid()` ada
di [ALUR_PROTOTYPE.md](ALUR_PROTOTYPE.md). Tangkapan layar LangSmith Studio
diambil dari graph `supermen` (lihat cara menjalankan di bawah).

## Tabel State

Setiap node menerima State, lalu mengembalikan **hanya field yang ia ubah**.
LangGraph menggabungkan perubahan itu ke State berikutnya.

| Field | Tipe | Diisi oleh | Dibaca oleh | Arti |
|---|---|---|---|---|
| patient_id | str | input awal | report | Identitas pasien |
| raw_input | dict | input awal | intake, cleaning | 11 atribut mentah, apa adanya |
| is_valid | bool | intake | router setelah intake, report | Lolos validasi atau tidak |
| validation_notes | list[str] | intake | report | Alasan valid/tidak valid |
| cleaned_input | dict[str, float] | cleaning | classification | 11 angka setelah konversi dan imputasi |
| imputed_fields | list[str] | cleaning (intake: `[]` bila tidak valid) | report | Atribut kosong yang diisi median/modus |
| probability_rf | float atau None | classification (intake: None bila tidak valid) | triage, report | Probabilitas DEATH_EVENT = 1 dari Random Forest |
| risk_category | LOW, UNCERTAIN, HIGH, REVIEW | triage (intake: REVIEW) | recommendation, report | Kategori prioritas |
| recommendation | str | recommendation | report | Teks tindak lanjut |
| report | str | report | pengguna | Laporan akhir (PromptTemplate LangChain) |

## Urutan perubahan State untuk P001

| Setelah node | Field yang berubah | Nilai (hasil nyata dengan RF Niken) |
|---|---|---|
| (awal) | patient_id, raw_input | P001, 11 atribut |
| intake | is_valid, validation_notes | True, "Data pasien lolos validasi." |
| cleaning | cleaned_input, imputed_fields | 11 float, [] |
| classification | probability_rf | 0.82 |
| triage | risk_category | HIGH |
| recommendation | recommendation | "Prioritaskan peninjauan hasil..." |
| report | report | Laporan lengkap dengan catatan simulasi akademik |

Pasien tidak valid (3 atribut kosong) hanya melewati intake → recommendation →
report. cleaning dan classification tidak dipanggil, probabilitas "tidak
dihitung", dan kategorinya REVIEW.

## Siapa memiliki node apa

| Node | File | Pemilik |
|---|---|---|
| intake | nodes/intake.py | Devina |
| cleaning | nodes/cleaning.py | Niken |
| classification | nodes/classification.py | Niken |
| triage | nodes/triage.py | Adithya |
| recommendation | nodes/recommendation.py | Devina |
| report | nodes/report.py | Devina |
| graph (penyambung) | graph.py | Adithya |

## Menampilkan di LangSmith Studio

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-studio.txt
.\.venv\Scripts\langgraph.exe dev
```

Buka URL Studio yang dicetak, pilih graph `supermen`, lalu masukkan input:

```json
{"patient_id": "P001", "raw_input": {"age": 65, "anaemia": 1,
 "creatinine_phosphokinase": 582, "diabetes": 0, "ejection_fraction": 20,
 "high_blood_pressure": 1, "platelets": 265000, "serum_creatinine": 1.9,
 "serum_sodium": 130, "sex": 1, "smoking": 0}}
```

Model harus sudah dilatih (`python train_model.py`). Sebelum PR Niken dan
Devina di-merge, Studio tetap bisa menggambar diagram, tetapi menjalankan pasien
akan gagal dengan pesan "Node ... belum terintegrasi". Ini disengaja agar tidak
ada probabilitas palsu.

## Tahap berikutnya

Node `second_opinion` untuk kategori UNCERTAIN, disambung dengan conditional
edge kedua dari triage. Ini baru dikerjakan setelah checklist responsi selesai.
