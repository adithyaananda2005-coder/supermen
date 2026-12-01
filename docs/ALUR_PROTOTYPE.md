# Alur prototype Adithya

Diagram berasal dari graph yang dijalankan. Demo masih menggunakan STUB; model Niken dan laporan Devina belum terintegrasi. START dan END bukan agen.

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
	recommendation(recommendation)
	report(report)
	triage(triage)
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
