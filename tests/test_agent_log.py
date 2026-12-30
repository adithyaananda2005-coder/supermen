"""Tes pesan antaragen di chat Konsultasi (components/agent_log + world_trace.agent_log).

Panel "Percakapan agen" di bawah denah sudah dihapus: pesan antaragen setiap balasan tampil
di kolom chat, di antara gelembung pengguna dan balasan Supermen. Komponen browser
dicatat lewat monkeypatch agar data yang dikirim ke komponen bisa diperiksa.
"""
from __future__ import annotations

from pathlib import Path

import components.agent_log as agent_log_component
import world_trace
from tests.test_auto_demo import UJI_282, open_page
from tests.test_chat import P001_PART1, P001_PART2, P001_RAW, extraction

ROOT = Path(__file__).resolve().parent.parent
WORLD = ROOT / "components" / "hospital_world"
LOG = ROOT / "components" / "agent_log"

UJI_282_TEXT = ("Pasien laki-laki 42 tahun, tidak anemia, CPK 64, tidak diabetes, fraksi ejeksi 30%, "
                "tidak hipertensi, trombosit 215 ribu, kreatinin 3,8, natrium 128, merokok.")


def record_logs(monkeypatch) -> list[dict]:
    calls: list[dict] = []

    def fake(data, *, key, on_done=None):
        calls.append({"key": key, "on_done": on_done, **data})

    monkeypatch.setattr(agent_log_component, "render_agent_log", fake)
    return calls


def chat(at, text):
    at.chat_input[0].set_value(text).run()
    assert not at.exception, at.exception


def sub_graph_messages(raw: dict) -> list[str]:
    trace = world_trace.trace_patient(world_trace.build_single_graph(), {"patient_id": "CHAT-001", "raw_input": raw})
    return [m["text"] for m in trace["final"]["agent_messages"]]


def test_panel_percakapan_agen_di_denah_sudah_dihapus():
    html = (WORLD / "world.html").read_text(encoding="utf-8")
    js = (WORLD / "world.js").read_text(encoding="utf-8")
    for gone in ("hw-side", "hw-log", "hw-kinds", "hw-typing", "Percakapan agen"):
        assert gone not in html, gone
    assert 'class="hw-bar"' in html and html.index("hw-bar") < html.index("hw-stage")   # kontrol di atas denah
    assert "supermen-hw" in js and "supermen-hw-seek" in js                  # sinkron dengan log di chat
    log_html = (LOG / "log.html").read_text(encoding="utf-8")
    assert "notranslate" in log_html and 'translate="no"' in log_html
    for name in ("log.html", "log.css", "log.js"):
        text = (LOG / name).read_text(encoding="utf-8")
        text = text.replace('"http://www.w3.org/2000/svg"', "")      # namespace SVG, bukan permintaan
        assert "http" not in text and "fetch(" not in text and "@import" not in text


def test_pesan_antaragen_di_chat_urut_sama_dengan_agent_messages(monkeypatch):
    calls = record_logs(monkeypatch)
    at, _ = open_page(monkeypatch, [extraction(**UJI_282)])
    chat(at, UJI_282_TEXT)
    entry = at.session_state["history"][-1]
    rows = entry["agent_log"]
    texts = [r["text"] for r in rows]
    expected = sub_graph_messages(dict(UJI_282))
    # Pesan agen tampil berurutan sama dengan agent_messages graph 6 agen (input dict). Pesan
    # Agen Penerima diawali bagian chat_intake; pesan Agen Laporan diakhiri bagian chat_response.
    assert len(texts) == len(expected)
    assert texts[1:-1] == expected[1:-1]
    assert texts[0].endswith(expected[0]) and texts[-1].startswith(expected[-1])
    assert [r["step"] for r in rows] == sorted(r["step"] for r in rows)
    assert all(r["at"] is not None for r in rows)
    assert [r["at"] for r in rows] == sorted(r["at"] for r in rows)        # muncul satu per satu
    # Dekat ambang: label putaran 1 dan 2 dari loop simulasi.
    assert {r["round"] for r in rows} >= {1, 2}
    sim = [r for r in rows if r["nodes"] == "evaluasi → triase"]
    assert sim and {r["round"] for r in sim} >= {1, 2}
    assert {r["kind"] for r in rows} <= {"request", "feedback", "decision", "info"}
    # Balasan terbaru: terbuka, live, terikat turn_key denah.
    slot = len(at.session_state["history"]) - 1
    log = [c for c in calls if c["key"] == f"alog_c_{slot}"][-1]
    assert log["open"] and log["live"] and log["map_key"] == at.session_state["konsul_world_payload"]["turn_key"]
    assert [r["text"] for r in log["rows"]] == texts
    # Kartu hasil ditahan: komponen memicu "done" saat denah mencapai akhir perjalanan pasien.
    assert log["hold"] == entry["id"] == at.session_state["konsul_hold"] and callable(log["on_done"])
    assert log["end"] == at.session_state["konsul_world_payload"]["total"] > rows[-1]["at"]


def test_balasan_lama_terlipat_yang_terbaru_terbuka(monkeypatch):
    calls = record_logs(monkeypatch)
    at, _ = open_page(monkeypatch, [extraction(**P001_PART1), extraction(**P001_PART2)])
    chat(at, "Pasien laki-laki 65 tahun, anemia, fraksi ejeksi 20%, kreatinin 1,9, natrium 130, hipertensi, "
             "tidak diabetes, tidak merokok.")
    first = at.session_state["history"][-1]
    assert first["path"] == ["penerima"] and first["functions"] == ["chat_intake", "ask_missing"]
    assert first["agent_log"]
    start = len(calls)
    chat(at, "CPK 582, trombosit 265 ribu.")
    second = at.session_state["history"][-1]
    assert round(second["result"]["probability_rf"] * 100, 2) == 85.72
    at.run()                                             # rerun biasa: riwayat digambar ulang
    rerun = calls[len(calls) - 2:]
    by_key = {c["key"]: c for c in rerun}
    old, new = by_key["alog_c_1"], by_key["alog_c_3"]      # posisi balasan di riwayat
    assert not old["open"] and not old["live"] and old["rows"]
    assert new["open"] and new["live"] and new["rows"]
    assert len(calls) > start
    # Gelembung pengguna -> log agen -> balasan: log terbaru memuat pesan 6 agen untuk pasien ini
    # (Agen Penerima menyebut bagian chat dulu, Agen Laporan diakhiri balasan chat_response).
    texts = [r["text"] for r in new["rows"]]
    expected = sub_graph_messages(dict(P001_RAW))
    assert len(texts) == len(expected)                   # log per giliran: hanya giliran ini
    assert texts[1:-1] == expected[1:-1]
    assert texts[0].endswith(expected[0]) and texts[-1].startswith(expected[-1])


def test_pasien_contoh_tampil_di_chat_dengan_judul(monkeypatch):
    calls = record_logs(monkeypatch)
    at, _ = open_page(monkeypatch, [])
    label = next(iter(world_trace.example_cases()))
    at.session_state["konsul_map_override"] = {"kind": "example", "label": label, "n": 1}
    at.run()
    assert not at.exception, at.exception
    assert any(m.value == f"**Pasien contoh: {label}**" for m in at.markdown)
    log = [c for c in calls if c["key"] == "alog_override"][-1]
    payload = at.session_state["konsul_world_payload"]
    assert log["map_key"] == payload["turn_key"] and log["open"] and log["live"]
    assert len(log["rows"]) == len(payload["events"])
    assert [r["text"] for r in log["rows"]] == [e["message"]["text"] for e in payload["events"]]
