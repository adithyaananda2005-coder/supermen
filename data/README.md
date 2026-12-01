# Dataset Supermen

Sumber: [UCI Heart Failure Clinical Records](https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records).
DOI: https://doi.org/10.24432/C5Z89R. Lisensi: CC BY 4.0.

CSV asli berisi 299 baris, 12 fitur dan satu target DEATH_EVENT.
Kelas 1 berjumlah 96, kelas 0 berjumlah 203. UCI menyatakan tidak ada nilai kosong.
Model proyek memakai 11 fitur: time dikeluarkan karena lama follow-up belum tersedia
saat input awal. DEATH_EVENT hanya dipakai sebagai target training.

Penelitian mencatat sumber di Faisalabad Institute of Cardiology dan Allied Hospital,
Faisalabad, Pakistan, tahun 2015. Dataset kecil dan terbatas pada populasi tersebut.
Tidak ada dasar untuk menganggap model sudah berlaku pada pasien Indonesia.
Target adalah kematian selama masa pengamatan, bukan risiko dalam 30 hari.

Referensi: [Chicco dan Jurman, 2020](https://doi.org/10.1186/s12911-020-1023-5).

