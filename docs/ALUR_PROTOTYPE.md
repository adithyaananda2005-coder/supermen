# Alur graph Supermen

Diagram ini dihasilkan langsung dari graph yang dijalankan
(`main.py --diagram docs/alur_prototype.mmd`), bukan digambar terpisah.
Strukturnya sama untuk mode STUB maupun node asli. START dan END bukan agen.
Garis putus-putus adalah conditional edge setelah intake.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	intake(intake)
	cleaning(cleaning)
	classification(classification)
	triage(triage)
	recommendation(recommendation)
	report(report)
	__end__([<p>__end__</p>]):::last
	__start__ --> intake;
	classification --> triage;
	cleaning --> classification;
	intake -.-> cleaning;
	intake -.-> recommendation;
	recommendation --> report;
	triage --> recommendation;
	report --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```

Penjelasan dan tabel State: [REVISI_3_INTEGRASI.md](REVISI_3_INTEGRASI.md).
