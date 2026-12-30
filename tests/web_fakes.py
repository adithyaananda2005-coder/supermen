"""LLM palsu untuk tes web dan uji browser: kalimat demo -> atribut tetap, tanpa jaringan.

Kalimat yang dikenali berasal dari auto_demo (kasus contoh, penutup, dan pasien dataset),
sehingga nilai yang "diekstrak" sama dengan nilai yang memang ditulis di kalimatnya.
Penghitung panggilan dipakai untuk membuktikan bahwa formulir dan mode tanpa LLM tidak
memanggil LLM.
"""
from collections.abc import Iterable, Mapping
from typing import Any

from langchain_core.messages import AIMessage

import auto_demo
from chat_graph import PatientExtraction
from schema import FEATURES

USER_MARK = "PESAN PENGGUNA:\n"
FAKE_REPLY = "Penjelasan singkat dari LLM palsu."


def extraction(kind: str = "data_pasien", topic: str | None = None, **values: Any) -> PatientExtraction:
    if kind == "pertanyaan_umum" and topic is None:
        topic = "tentang_sistem"
    return PatientExtraction(jenis_pesan=kind, topik_pertanyaan=topic, **{n: values.get(n) for n in FEATURES})


def demo_table(rows: Iterable[Mapping[str, Any]] = (), dataset_cases: int = 0) -> dict[str, PatientExtraction]:
    """Kalimat demo -> ekstraksi. `dataset_cases`: jumlah pasien dataset yang ikut dikenali."""
    table: dict[str, PatientExtraction] = {}
    for case in auto_demo.FIXED:
        for i, step in enumerate(case.steps):
            if case.key == "penutup":
                table[step.text] = extraction("pertanyaan_umum", "tentang_sistem" if i == 0 else "di_luar_cakupan")
            else:
                table[step.text] = extraction(**dict(step.raw or {}))
    rows = list(rows)
    for number in range(dataset_cases):
        for step in auto_demo.dataset_case(number, rows, False).steps:
            table.setdefault(step.text, extraction(**dict(step.raw or {})))
    return table


class TableLLM:
    """Pengganti ChatGroq: ekstraksi dari tabel kalimat, balasan tetap."""

    def __init__(self, table: Mapping[str, PatientExtraction] | None = None):
        self.table = dict(demo_table() if table is None else table)
        self.keys = sorted(self.table, key=len, reverse=True)
        self.extract_calls = 0
        self.reply_calls = 0

    def with_structured_output(self, schema, **kwargs):
        assert schema is PatientExtraction
        return _Extractor(self)

    def invoke(self, messages):
        self.reply_calls += 1
        return AIMessage(FAKE_REPLY)

    @property
    def calls(self) -> int:
        return self.extract_calls + self.reply_calls


class _Extractor:
    def __init__(self, llm: TableLLM):
        self.llm = llm

    def invoke(self, messages):
        self.llm.extract_calls += 1
        text = str(messages[-1].content)
        text = text.split(USER_MARK, 1)[-1]
        for key in self.llm.keys:
            if key in text:
                return self.llm.table[key]
        return extraction("pertanyaan_umum", "di_luar_cakupan")
