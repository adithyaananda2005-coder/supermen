"""Uji pesan antaragen (agent_messages) pada graph loop, memakai STUB untuk node
Niken dan Devina yang belum di-merge. Teks dibuat template tanpa LLM.
"""
import re
import string
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from agent_messages import (
    CHOOSERS, KINDS, TEMPLATES, USER, build_message, format_transcript, format_value,
)
from graph import build_graph
from main import P001, main, run_case
from tests.stubs import LOOP_STUB_NODES, STUB_NODES, build_stub_graph, stub_raw_input

ROOT = Path(__file__).resolve().parent.parent
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def stub_case(patient_id: str, **raw) -> dict:
    return {"patient_id": patient_id, "raw_input": {**stub_raw_input(), **raw}}


def loop_stub_graph(**overrides):
    return build_graph({**STUB_NODES, **LOOP_STUB_NODES, **overrides}, loops=True)


def report_salah(state):
    return {"report": f"{state.get('patient_id')} | kategori SALAH"}


def p001_asli():
    return run_case(build_graph(LOOP_STUB_NODES, loops=True), dict(P001))


def semua_skenario():
    """(nama, final, path) untuk setiap jenis jalur yang diuji."""
    cases = [
        ("p001", *p001_asli()),
        ("dekat_ambang", *run_case(build_stub_graph(loops=True), stub_case("stub_near"))),
        ("low_naik", *run_case(build_stub_graph(loops=True), stub_case("stub_near_low"))),
        ("repair", *run_case(build_stub_graph(loops=True), stub_case("P003", ejection_fraction=0.2))),
        ("revisi", *run_case(loop_stub_graph(report=report_salah), stub_case("stub_high"))),
    ]
    return cases


def pairs(final):
    return [(m["sender"], m["receiver"], m["kind"]) for m in final["agent_messages"]]


# ---------- skenario 1: P001 tanpa loop ----------

def test_skenario1_p001_delapan_pesan_tanpa_permintaan_atau_umpan_balik():
    final, path = p001_asli()
    messages = final["agent_messages"]
    assert len(messages) == len(path) == 8
    assert [m["sender"] for m in messages] == path
    assert {m["kind"] for m in messages} <= {"info", "decision"}
    probability = next(m for m in messages if m["sender"] == "classification")
    assert "85.72%" in probability["text"]
    assert probability["data"]["probability"] == final["probability_rf"]
    assert messages[-1]["receiver"] == USER


# ---------- skenario 2: pasien dekat ambang ----------

def test_skenario2_dekat_ambang_minta_uji_dan_hasil_dua_putaran():
    final, path = run_case(build_stub_graph(loops=True), stub_case("stub_near"))
    requests = [m for m in final["agent_messages"]
                if (m["sender"], m["receiver"], m["kind"]) == ("evaluator", "simulation", "request")]
    feedback = [m for m in final["agent_messages"]
                if (m["sender"], m["receiver"], m["kind"]) == ("simulation", "triage", "feedback")]
    assert len(requests) == len(feedback) == 2
    assert [m["round"] for m in feedback] == [1, 2]
    assert "margin" in requests[0]["text"] and "putaran 1" in requests[0]["text"]
    assert "LogReg" not in feedback[0]["text"]
    assert "LogReg" in feedback[1]["text"] and "hanya informasi" in feedback[1]["text"]


def test_skenario2_low_naik_dijelaskan_triage():
    final, _ = run_case(build_stub_graph(loops=True), stub_case("stub_near_low"))
    triage = [m for m in final["agent_messages"] if m["sender"] == "triage"]
    assert "naik ke UNCERTAIN" in triage[-1]["text"]
    assert triage[-1]["data"]["share_not_low"] == pytest.approx(0.4)


# ---------- skenario 3: repair ----------

def test_skenario3_repair_meminta_dan_melaporkan_perbaikan():
    initial = stub_case("P003", ejection_fraction=0.2)
    final, path = run_case(build_stub_graph(loops=True), initial)
    assert pairs(final)[:3] == [
        ("intake", "repair", "request"),
        ("repair", "intake", "feedback"),
        ("intake", "cleaning", "info"),
    ]
    fixed = final["agent_messages"][1]
    assert "ejection_fraction: 0.2 -> 20.0" in fixed["text"]
    assert initial["raw_input"]["ejection_fraction"] == 0.2
    assert final["raw_input"]["ejection_fraction"] == 20.0
    assert fixed["round"] == final["repair_attempts"] == 1


# ---------- skenario 4: reviewer meminta revisi ----------

def test_skenario4_reviewer_minta_revisi_lalu_laporan_aman():
    final, path = run_case(loop_stub_graph(report=report_salah), stub_case("stub_high"))
    tail = pairs(final)[-7:]
    assert tail == [
        ("report", "reviewer", "info"),
        ("reviewer", "report", "feedback"),
        ("report", "reviewer", "feedback"),
        ("reviewer", "report", "feedback"),
        ("report", "reviewer", "feedback"),
        ("reviewer", "safe_report", "decision"),
        ("safe_report", USER, "info"),
    ]
    revisions = [m for m in final["agent_messages"] if m["sender"] == "report"]
    assert "revisi ke-1" in revisions[1]["text"] and "revisi ke-2" in revisions[2]["text"]
    assert "kategori HIGH tidak ada" in final["agent_messages"][-6]["text"]


# ---------- skenario 5: urutan pesan = urutan node ----------

@pytest.mark.parametrize("index", range(5))
def test_skenario5_urutan_pesan_mengikuti_jalur(index):
    name, final, path = semua_skenario()[index]
    messages = final["agent_messages"]
    assert [m["step"] for m in messages] == list(range(1, len(path) + 1)), name
    for message in messages:
        step = message["step"]
        assert message["sender"] == path[step - 1]
        expected = path[step] if step < len(path) else USER
        assert message["receiver"] == expected, (name, message)


# ---------- skenario 6: angka di pesan = State ----------

def number_tokens(text: str) -> set[str]:
    return set(NUMBER.findall(text))


@pytest.mark.parametrize("index", range(5))
def test_skenario6_setiap_angka_di_teks_berasal_dari_data(index):
    name, final, _ = semua_skenario()[index]
    for message in final["agent_messages"]:
        allowed = set()
        for key, value in message["data"].items():
            allowed |= number_tokens(format_value(key, value))
        assert number_tokens(message["text"]) <= allowed, (name, message["text"])


def test_skenario6_data_pesan_sama_dengan_state():
    final, _ = run_case(build_stub_graph(loops=True), stub_case("stub_near"))
    by_sender = {}
    for message in final["agent_messages"]:
        by_sender.setdefault(message["sender"], []).append(message)
    assert by_sender["classification"][0]["data"]["probability"] == final["probability_rf"]
    for message, result in zip(by_sender["simulation"], final["simulation_results"]):
        assert message["data"]["flip_rate"] == result["flip_rate"]
        assert message["data"]["n_scenarios"] == result["n_scenarios"]
    for message, decision in zip(by_sender["triage"], final["decision_history"]):
        assert message["data"]["category"] == decision["category"]
        assert message["round"] == decision["round"]


# ---------- skenario 7: tanpa LLM ----------

def test_skenario7_pesan_tidak_memakai_llm():
    expected, _ = run_case(build_stub_graph(loops=True), stub_case("stub_near_low"))
    # Paket LLM dibuat tidak bisa diimpor: graph supermen tetap jalan, pesan sama persis.
    with patch.dict(sys.modules, {"langchain_groq": None, "groq": None}):
        final, _ = run_case(build_stub_graph(loops=True), stub_case("stub_near_low"))
    assert final["agent_messages"] == expected["agent_messages"]


# ---------- skenario 8: --no-loop tanpa pesan ----------

def test_skenario8_graph_linear_tidak_menulis_pesan():
    final, _ = run_case(build_graph(), dict(P001))
    assert final.get("agent_messages", []) == []


def test_skenario8_no_loop_dengan_flag_messages_tetap_identik(tmp_path, capsys):
    out = tmp_path / "hasil.txt"
    assert main(["--no-loop", "--messages", "--save", str(out)]) == 0
    assert out.read_bytes() == (ROOT / "docs" / "hasil_main_6agen.txt").read_bytes()


# ---------- template dan main.py ----------

def test_setiap_template_punya_jenis_dan_agen_punya_pemilih():
    assert set(TEMPLATES) == set(CHOOSERS)
    for sender, templates in TEMPLATES.items():
        for key in templates:
            assert (sender, key) in KINDS, (sender, key)


def test_template_tidak_menulis_angka_langsung():
    for sender, templates in TEMPLATES.items():
        for key, text in templates.items():
            literal = "".join(part[0] for part in string.Formatter().parse(text))
            assert not NUMBER.search(literal), (sender, key)


def test_build_message_bentuk_lengkap():
    message = build_message("classification", {}, {"probability_rf": 0.5}, "triage", 3)
    assert set(message) == {"step", "round", "sender", "receiver", "kind", "text", "data"}
    assert message["text"].endswith("50.00%.")


def test_main_demo_messages_mencetak_transkrip(tmp_path, capsys):
    out = tmp_path / "hasil.txt"
    assert main(["--demo", "--messages", "--save", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "Percakapan agen:" in text
    assert "evaluasi -> triase (feedback, putaran 1): Keyakinan belum cukup" in text
    assert ("penerima -> penerima (request, putaran 0): ejection_fraction = 0.2 tidak valid" in text)
    assert "penerima -> data (info, putaran 1): Saya ubah ejection_fraction: 0.2 -> 20.0" in text


def test_main_demo_tanpa_flag_tidak_mencetak_transkrip(tmp_path, capsys):
    out = tmp_path / "hasil.txt"
    assert main(["--demo", "--save", str(out)]) == 0
    assert "Percakapan agen:" not in out.read_text(encoding="utf-8")


def test_format_transcript_satu_baris_per_pesan():
    final, _ = p001_asli()
    lines = format_transcript(final["agent_messages"])
    assert len(lines) == 8 and lines[0].startswith("[ 1] intake -> cleaning")
