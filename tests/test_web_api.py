"""Uji API web Supermen (web/server.py) dengan TestClient dan LLM palsu (tanpa jaringan).

Angka dan kategori lewat API harus identik dengan graph 6 agen yang dijalankan langsung.
"""
import copy
import json
import re
import threading
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import auto_demo
import world_trace
from agents.graph import build_agent_graph
from chat_graph import OUT_OF_SCOPE_MESSAGE
from schema import FEATURES, MAX_REPAIR_ROUNDS, MAX_REVIEW_ROUNDS, MAX_SIM_ROUNDS, RECURSION_LIMIT
from tests.test_web_static import OLD_LABELS
from tests.web_fakes import FAKE_REPLY, TableLLM
from web.server import create_app

P001_PROBABILITY = 0.8571610340507765
UJI_282_PROBABILITY = 0.6107346472099084
IMPUTASI_PROBABILITY = 0.3577089082262929
EVENT_TYPES = {"agent_start", "agent_message", "card_update", "agent_end", "ask", "result", "reply",
               "done", "error"}
AGENTS = ("penerima", "data", "prediksi", "triase", "evaluasi", "laporan")
P001_RAW = dict(auto_demo.P001_RAW)


@pytest.fixture
def web():
    llm = TableLLM()
    app = create_app(llm=llm)
    with TestClient(app) as client:
        yield SimpleNamespace(client=client, llm=llm, app=app, core=app.state.supermen)


@pytest.fixture(scope="module")
def direct_graph():
    return build_agent_graph()


def run_direct(graph, case):
    return graph.invoke(copy.deepcopy(case), {"recursion_limit": RECURSION_LIMIT})


def parse(response) -> list[tuple[str, dict]]:
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    out = []
    for block in response.text.split("\n\n"):
        if not block.strip():
            continue
        lines = block.split("\n")
        assert lines[0].startswith("event: ") and lines[1].startswith("data: "), block
        out.append((lines[0][len("event: "):], json.loads(lines[1][len("data: "):])))
    return out


def session(web, **body) -> str:
    response = web.client.post("/api/session", json=body)
    assert response.status_code == 200, response.text
    return response.json()["session_id"]


def chat(web, sid, text):
    return parse(web.client.post("/api/chat", json={"session_id": sid, "message": text}))


def answer(web, sid, **body):
    return parse(web.client.post("/api/answer", json={"session_id": sid, **body}))


def only(events, kind):
    found = [data for name, data in events if name == kind]
    assert len(found) == 1, (kind, [name for name, _ in events])
    return found[0]


def kinds(events):
    return [name for name, _ in events]


def card_after(events, card=None):
    card = dict(card or {})
    for name, data in events:
        if name == "card_update":
            card.update(data["fields"])
    return card


P001_STEPS = auto_demo.EXAMPLES[0].steps
EXAMPLE_IDS = ("P001", "UJI-282", "P001-IMPUTASI", "P003-REPAIR", "P002-INVALID")


# ---------- sesi ----------

def test_sesi_baru_unik_dan_mode(web):
    first = web.client.post("/api/session", json={}).json()
    second = web.client.post("/api/session", json={}).json()
    assert first["session_id"] != second["session_id"]
    assert first["mode"] == "groq" and first["llm_available"] is True
    local = web.client.post("/api/session", json={"no_llm": True}).json()
    assert local["mode"] == "tanpa_llm"


def test_tanpa_kunci_groq_otomatis_tanpa_llm(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with TestClient(create_app()) as client:
        info = client.post("/api/session", json={}).json()
    assert info["mode"] == "tanpa_llm" and info["llm_available"] is False


def test_sesi_tidak_dikenal_404(web):
    response = web.client.post("/api/chat", json={"session_id": "tidak-ada", "message": "halo"})
    assert response.status_code == 404


def test_konsultasi_baru_menghapus_sesi_dan_thread_lama(web):
    sid = session(web)
    chat(web, sid, P001_STEPS[0].text)
    old_thread = web.core.store.get(sid).thread_id
    assert old_thread in web.core.saver.storage
    new = session(web, previous=sid)
    assert new != sid
    assert web.core.store.get(sid) is None
    assert old_thread not in web.core.saver.storage
    assert web.client.post("/api/chat", json={"session_id": sid, "message": "halo"}).status_code == 404


def test_giliran_ganda_ditolak_409(web):
    sid = session(web)
    lock = web.core.store.get(sid).lock
    assert lock.acquire(blocking=False)
    try:
        response = web.client.post("/api/chat", json={"session_id": sid, "message": "halo"})
        assert response.status_code == 409
    finally:
        lock.release()


# ---------- format event ----------

def test_format_sse_dan_urutan_event_per_agen(web):
    sid = session(web)
    chat(web, sid, P001_STEPS[0].text)
    events = chat(web, sid, P001_STEPS[1].text)
    assert set(kinds(events)) <= EVENT_TYPES
    seqs = [data["seq"] for _, data in events]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    assert len({data["turn"] for _, data in events}) == 1
    starts = [data["agent"] for name, data in events if name == "agent_start"]
    assert starts == list(AGENTS)
    for agent in AGENTS:
        positions = {name: [i for i, (n, d) in enumerate(events)
                            if n == name and (d.get("agent") or d.get("sender")) == agent]
                     for name in ("agent_start", "agent_message", "card_update", "agent_end")}
        start, end = positions["agent_start"][0], positions["agent_end"][0]
        assert start < positions["agent_message"][0] < end
        assert all(start < i < end for i in positions["card_update"])
    ends = [data for name, data in events if name == "agent_end"]
    assert all(isinstance(d["duration_ms"], int) and d["duration_ms"] >= 0 for d in ends)
    assert ends[-1]["next"] == "__end__"
    order = kinds(events)
    assert order.index("result") < order.index("reply") < order.index("done") == len(order) - 1


def test_p001_dua_pesan_ditanya_lalu_high(web):
    sid = session(web)
    first = chat(web, sid, P001_STEPS[0].text)
    assert [d["agent"] for n, d in first if n == "agent_start"] == ["penerima"]
    ask = only(first, "ask")
    assert ask["filled"] == 9 and ask["total"] == 11 and ask["can_skip"] is True
    assert [f["name"] for f in ask["fields"]] == ["creatinine_phosphokinase", "platelets"]
    assert only(first, "agent_message")["receiver"] == "pengguna"
    assert "result" not in kinds(first)
    assert card_after(first)["data_pasien"]["value"] == "9 dari 11"

    second = chat(web, sid, P001_STEPS[1].text)
    result = only(second, "result")
    assert result["patient_id"] == "CHAT-001"
    assert result["category"] == "HIGH" and result["probability"] == P001_PROBABILITY
    assert result["probability_text"] == "85.72%" and result["confidence"] == "TINGGI"
    assert result["thresholds"] == [0.30, 0.60]
    assert only(second, "reply")["text"].startswith(FAKE_REPLY)
    assert only(second, "reply")["from"] == "Asisten Jantung Supermen"
    done = only(second, "done")
    assert done["path"] == list(AGENTS) and done["exit"] is True


def test_kartu_pasien_delapan_baris_dengan_agen_pengisi(web):
    sid = session(web)
    chat(web, sid, P001_STEPS[0].text)
    card = card_after(chat(web, sid, P001_STEPS[1].text))
    expected = {"data_pasien": "penerima", "validasi": "penerima", "prediksi_rf": "prediksi",
                "kategori": "triase", "keyakinan": "evaluasi", "simulasi": "evaluasi",
                "rekomendasi": "laporan", "laporan": "laporan"}
    assert {row: card[row]["agent"] for row in expected} == expected
    assert card["prediksi_rf"]["value"] == "85.72%" and card["kategori"]["value"] == "HIGH"
    assert card["data_pasien"]["value"] == "11 dari 11" and card["keyakinan"]["value"] == "TINGGI"
    assert all(card[row]["agent_label"].startswith("Agen ") for row in expected)


def vitals_after(events, vitals=None):
    vitals = dict(vitals or {})
    for name, data in events:
        if name == "card_update":
            vitals.update(data.get("vitals") or {})
    return vitals


def test_monitor_pasien_11_nilai_dengan_agen_pengisi(web):
    sid = session(web)
    first = vitals_after(chat(web, sid, P001_STEPS[0].text))
    # pesan pertama: 9 nilai dibaca Agen Penerima, CPK dan trombosit belum ada
    assert first["creatinine_phosphokinase"]["text"] == first["platelets"]["text"] == "-"
    assert first["ejection_fraction"] == {"value": 20, "text": "20", "unit": "%", "imputed": False,
                                          "agent": "penerima", "agent_label": "Agen Penerima"}
    vitals = vitals_after(chat(web, sid, P001_STEPS[1].text), first)
    assert set(vitals) == set(FEATURES)
    assert {name: vitals[name]["value"] for name in FEATURES} == P001_RAW
    assert all(v["agent"] == "penerima" and not v["imputed"] for v in vitals.values())
    assert vitals["serum_creatinine"]["text"] == "1,9" and vitals["serum_creatinine"]["unit"] == "mg/dL"
    assert vitals["sex"]["text"] == "laki-laki" and vitals["anaemia"]["text"] == "ya"
    assert vitals["diabetes"]["text"] == "tidak"
    last = [data for name, data in chat(web, sid, "Apa itu fraksi ejeksi?") if name == "card_update"]
    assert not last or all("probability" in data for data in last)


def test_monitor_pasien_jarum_risiko_dari_probabilitas_rf(web):
    sid = session(web, no_llm=True)
    updates = [data for name, data in answer(web, sid, example_id="P001") if name == "card_update"]
    with_prob = [u for u in updates if u["probability"] is not None]
    assert with_prob and all(u["probability"] == P001_PROBABILITY for u in with_prob)
    first = next(u for u in updates if u["fields"].get("prediksi_rf", {}).get("value", "-") != "-")
    assert first["probability"] == P001_PROBABILITY and first["fields"]["prediksi_rf"]["value"] == "85.72%"


def test_monitor_pasien_nilai_imputasi_diisi_agen_data(web):
    sid = session(web, no_llm=True)
    vitals = vitals_after(answer(web, sid, example_id="P001-IMPUTASI"))
    for name in ("ejection_fraction", "serum_creatinine"):
        assert vitals[name]["value"] is None and vitals[name]["imputed"] is True
        assert vitals[name]["text"] == "diimputasi" and vitals[name]["agent"] == "data"
    assert vitals["serum_sodium"]["value"] == 130 and vitals["serum_sodium"]["agent"] == "penerima"


def test_pesan_di_luar_topik_hanya_agen_penerima(web):
    sid = session(web)
    events = chat(web, sid, "Siapa presiden Indonesia")
    assert [d["agent"] for n, d in events if n == "agent_start"] == ["penerima"]
    assert only(events, "reply")["text"] == OUT_OF_SCOPE_MESSAGE
    assert "result" not in kinds(events) and "ask" not in kinds(events)
    end = only(events, "agent_end")
    assert end["moves"] is False and "out_of_scope" in end["functions"]


def test_dua_pasien_satu_sesi_tidak_mewarisi_hasil(web, direct_graph):
    sid = session(web)
    chat(web, sid, P001_STEPS[0].text)
    first = only(chat(web, sid, P001_STEPS[1].text), "result")
    imputed = {**P001_RAW, "ejection_fraction": None, "serum_creatinine": None}
    answer(web, sid, fields={k: v for k, v in imputed.items() if v is not None})
    events = answer(web, sid, fields={}, dont_know=True)
    second = only(events, "result")
    assert (first["patient_id"], second["patient_id"]) == ("CHAT-001", "CHAT-002")
    assert second["probability"] == IMPUTASI_PROBABILITY and second["category"] == "UNCERTAIN"
    assert sorted(second["imputed_fields"]) == ["ejection_fraction", "serum_creatinine"]
    card = card_after(events)
    assert card["data_pasien"]["agent"] == "data"


# ---------- angka identik ----------

def test_lima_pasien_contoh(web):
    examples = web.client.get("/api/examples").json()
    assert [e["id"] for e in examples] == list(EXAMPLE_IDS)
    for example in examples:
        assert set(example["fields"]) == set(FEATURES)
        assert "time" not in example["fields"] and "DEATH_EVENT" not in example["fields"]


def test_angka_pasien_contoh_identik_dengan_graph_langsung(web, direct_graph):
    sid = session(web)
    cases = {c["patient_id"]: c for c in world_trace.example_cases().values()}
    for patient_id in EXAMPLE_IDS:
        events = answer(web, sid, example_id=patient_id)
        result, done = only(events, "result"), only(events, "done")
        final = run_direct(direct_graph, {"patient_id": patient_id,
                                          "raw_input": cases[patient_id]["raw_input"]})
        assert result["patient_id"] == patient_id
        assert result["category"] == final["risk_category"]
        assert result["probability"] == final.get("probability_rf")
        assert result["confidence"] == final.get("confidence")
        assert result["final_status"] == final.get("final_status")
        assert result["rounds"] == {"perbaikan_data": int(final.get("repair_attempts") or 0),
                                    "simulasi": int(final.get("simulation_round") or 0),
                                    "revisi_laporan": int(final.get("review_round") or 0)}
        assert done["functions"] == list(final["supermen_path"])
        report = web.client.get(f"/api/report/{sid}").json()
        assert report["patient_id"] == patient_id and report["report"] == final["report"]
    probabilities = {pid: only(answer(web, sid, example_id=pid), "result")["probability"]
                     for pid in ("P001", "UJI-282", "P001-IMPUTASI")}
    assert probabilities == {"P001": P001_PROBABILITY, "UJI-282": UJI_282_PROBABILITY,
                             "P001-IMPUTASI": IMPUTASI_PROBABILITY}


def test_laporan_404_sebelum_ada_pasien(web):
    sid = session(web)
    assert web.client.get(f"/api/report/{sid}").status_code == 404


# ---------- formulir dan skenario ----------

def test_formulir_lengkap_tanpa_llm_sama_dengan_p001(web):
    sid = session(web, no_llm=True)
    result = only(answer(web, sid, fields=P001_RAW), "result")
    assert result["category"] == "HIGH" and result["probability"] == P001_PROBABILITY
    assert web.llm.calls == 0


def test_formulir_mode_groq_tidak_memanggil_ekstraksi(web):
    sid = session(web)
    only(answer(web, sid, fields=P001_RAW), "result")
    assert web.llm.extract_calls == 0


def test_tidak_tahu_dua_kosong_langsung_diimputasi(web):
    sid = session(web, no_llm=True)
    fields = {k: v for k, v in P001_RAW.items() if k not in ("ejection_fraction", "serum_creatinine")}
    result = only(answer(web, sid, fields=fields, dont_know=True), "result")
    assert result["category"] == "UNCERTAIN" and result["probability"] == IMPUTASI_PROBABILITY


def test_tidak_tahu_lebih_dari_dua_kosong_tetap_ditanya(web):
    sid = session(web, no_llm=True)
    fields = {k: v for k, v in P001_RAW.items()
              if k not in ("ejection_fraction", "serum_creatinine", "serum_sodium")}
    events = answer(web, sid, fields=fields, dont_know=True)
    ask = only(events, "ask")
    assert ask["can_skip"] is False and len(ask["fields"]) == 3
    assert "result" not in kinds(events)
    assert "maksimal 2" in only(events, "reply")["text"]


def test_salah_satuan_memicu_loop_perbaikan_data(web):
    sid = session(web, no_llm=True)
    events = answer(web, sid, fields={**P001_RAW, "ejection_fraction": 0.2})
    starts = [d for n, d in events if n == "agent_start"]
    assert [d["agent"] for d in starts[:2]] == ["penerima", "penerima"]
    assert starts[1]["back_edge"] is True and starts[1]["loop"] == "perbaikan data"
    loop_message = [d for n, d in events if n == "agent_message"][1]
    assert (loop_message["sender"], loop_message["round"]) == ("penerima", 1)
    result = only(events, "result")
    assert result["category"] == "HIGH" and result["probability"] == P001_PROBABILITY
    assert result["rounds"]["perbaikan_data"] == 1


def test_nilai_mustahil_review_tanpa_probabilitas(web):
    sid = session(web, no_llm=True)
    events = answer(web, sid, fields={**P001_RAW, "ejection_fraction": 150})
    result = only(events, "result")
    assert result["category"] == "REVIEW" and result["probability"] is None
    assert result["validation_notes"]
    card = card_after(events)
    assert card["prediksi_rf"]["value"] == "-" and card["validasi"]["value"] == "tidak valid"


def test_teks_bebas_di_mode_tanpa_llm_diarahkan_ke_formulir(web):
    sid = session(web, no_llm=True)
    events = chat(web, sid, P001_STEPS[0].text)
    assert kinds(events) == ["reply", "done"]
    assert "formulir" in only(events, "reply")["text"].lower()
    assert web.llm.calls == 0


# ---------- validasi input ----------

@pytest.mark.parametrize("fields", [
    {"gejala": 1}, {"age": "enam puluh"}, {"anaemia": 2}, {"sex": 3}, {"time": 4},
])
def test_formulir_hanya_11_atribut_bertipe_benar(web, fields):
    sid = session(web)
    response = web.client.post("/api/answer", json={"session_id": sid, "fields": fields})
    assert response.status_code == 422


def test_pesan_terlalu_panjang_ditolak(web):
    sid = session(web)
    response = web.client.post("/api/chat", json={"session_id": sid, "message": "a" * 2001})
    assert response.status_code == 422


def test_contoh_tidak_dikenal_ditolak(web):
    sid = session(web)
    response = web.client.post("/api/answer", json={"session_id": sid, "example_id": "P999"})
    assert response.status_code == 404


# ---------- flow dan meta ----------

def test_flow_enam_agen_tiga_loop_enam_belas_fungsi(web):
    flow = web.client.get("/api/flow").json()
    assert [a["name"] for a in flow["agents"]] == list(AGENTS)
    assert all(a["label"].startswith("Agen ") and a["owner"] and a["task"] for a in flow["agents"])
    loops = {(l["from"], l["to"]): (l["name"], l["max"]) for l in flow["loops"]}
    assert loops == {("penerima", "penerima"): ("perbaikan data", MAX_REPAIR_ROUNDS),
                     ("evaluasi", "triase"): ("uji ulang simulasi", MAX_SIM_ROUNDS),
                     ("laporan", "laporan"): ("revisi laporan", MAX_REVIEW_ROUNDS)}
    assert len(flow["functions"]) == 16 and all(f["owner"] for f in flow["functions"])
    graph_edges = {(e.source, e.target) for e in build_agent_graph().get_graph().edges}
    assert {(e["from"], e["to"]) for e in flow["edges"]} == graph_edges
    clinic = flow["clinic"]
    places = [r["node"] for r in clinic["rooms"]] + ["exit"]
    assert set(places) == {"entry", *AGENTS, "exit"}
    for a in places:
        for b in places:
            assert len(clinic["routes"][f"{a}>{b}"]) >= 1
    assert set(clinic["loop_routes"]) == {"penerima", "laporan"}
    assert flow["kinds"] == {kind: {"label": world_trace.KIND_LABELS[kind], "color": world_trace.KIND_COLORS[kind]}
                             for kind in world_trace.KIND_LABELS}


def test_meta_atribut_kategori_glosarium(web):
    meta = web.client.get("/api/meta").json()
    features = {f["name"]: f for f in meta["features"]}
    assert list(features) == list(FEATURES)
    assert {n for n, f in features.items() if f["type"] == "binary"} == {
        "anaemia", "diabetes", "high_blood_pressure", "smoking"}
    assert features["sex"]["type"] == "sex"
    assert features["ejection_fraction"]["unit"] == "%" and features["ejection_fraction"]["hint"]
    assert [c["name"] for c in meta["categories"]] == ["LOW", "UNCERTAIN", "HIGH", "REVIEW"]
    assert meta["thresholds"] == [0.30, 0.60]
    assert [g["name"] for g in meta["glossary"]] == list(FEATURES)
    assert meta["assistant"] == "Asisten Jantung Supermen"
    assert meta["sample"] == auto_demo.patient_sentence(auto_demo.P001_RAW, 0)
    assert meta["footer"] == "Simulasi akademik · Dataset UCI Heart Failure (299 pasien) · Bukan alat diagnosis"
    assert "warning" not in meta and "disclaimer" not in meta   # satu penafian saja: footer
    flow = web.client.get("/api/flow").json()
    entry = next(room for room in flow["clinic"]["rooms"] if room["node"] == "entry")
    assert entry["label"] == "Ruang Tunggu"
    dumped = json.dumps([meta, flow], ensure_ascii=False)
    assert not re.search(r"\bIGD\b|\b119\b", dumped)
    for label in OLD_LABELS:
        assert not re.search(rf"\b{re.escape(label)}\b", dumped), label
    text = json.dumps(meta, ensure_ascii=False).lower()
    for banned in ("dokter", "pusing", "mual", "obat", "resep obat", "medication", "health info"):
        assert banned not in text, banned


def test_kategori_review_lama_dikosongkan_setelah_data_diperbaiki(web):
    """P003-REPAIR: intake pertama menandai REVIEW; setelah repair data valid, kategori itu basi.
    Monitor Pasien tidak boleh menampilkan REVIEW saat Agen Data/Prediksi bekerja."""
    events = answer(web, session(web), example_id="P003-REPAIR")
    updates = [(data["agent"], data["fields"]["kategori"]["value"])
               for name, data in events if name == "card_update" and "kategori" in data["fields"]]
    assert updates == [("penerima", "REVIEW"), ("penerima", "-"), ("triase", "HIGH")]
    assert only(events, "result")["category"] == "HIGH"


# ---------- demo otomatis ----------

def test_demo_urutan_kasus_dan_stop(web):
    sid = session(web)
    run = web.client.post("/api/auto/start", json={"session_id": sid}).json()["run_id"]
    cases = [web.client.get("/api/auto/next", params={"session_id": sid, "run_id": run}).json()
             for _ in range(8)]
    assert [c["title"] for c in cases[:6]] == [f"Pasien ke-{n}" for n in range(1, 6)] + ["Penutup"]
    assert [c["scenario"] for c in cases[6:]] == ["lengkap", "kurang_dilengkapi"]
    assert all(not step["direct"] for c in cases for step in c["steps"])
    assert cases[6]["name"].endswith("(nama samaran, fiktif)")
    assert web.client.post("/api/auto/stop", json={"session_id": sid}).json() == {"stopped": True}
    response = web.client.get("/api/auto/next", params={"session_id": sid, "run_id": run})
    assert response.status_code == 409


def test_demo_tanpa_llm_melewati_penutup_dan_langsung_ke_graph(web):
    sid = session(web, no_llm=True)
    run = web.client.post("/api/auto/start", json={"session_id": sid}).json()["run_id"]
    cases = [web.client.get("/api/auto/next", params={"session_id": sid, "run_id": run}).json()
             for _ in range(7)]
    assert "Penutup" not in [c["title"] for c in cases]
    dataset = cases[5:]
    assert all(step["direct"] and step["patient_id"].startswith("DATA-") for c in dataset for step in c["steps"])


def test_demo_tanpa_batas_tidak_menumpuk_thread(web):
    sid = session(web, no_llm=True)
    run = web.client.post("/api/auto/start", json={"session_id": sid}).json()["run_id"]
    for _ in range(12):
        case = web.client.get("/api/auto/next", params={"session_id": sid, "run_id": run}).json()
        for step in case["steps"]:
            body = ({"fields": step["fields"], "direct": True, "patient_id": step["patient_id"]}
                    if step["direct"] else {"fields": step["fields"] or {}, "dont_know": not step["fields"]})
            events = answer(web, sid, **body)
            assert "error" not in kinds(events)
    assert len(web.core.saver.storage) <= 2


def test_demo_pasien_dataset_identik_dengan_graph_langsung(web, direct_graph):
    sid = session(web, no_llm=True)
    run = web.client.post("/api/auto/start", json={"session_id": sid}).json()["run_id"]
    for _ in range(5):
        web.client.get("/api/auto/next", params={"session_id": sid, "run_id": run})
    for _ in range(6):
        case = web.client.get("/api/auto/next", params={"session_id": sid, "run_id": run}).json()
        step = case["steps"][0]
        result = only(answer(web, sid, fields=step["fields"], direct=True, patient_id=step["patient_id"]),
                      "result")
        final = run_direct(direct_graph, {"patient_id": step["patient_id"], "raw_input": step["fields"]})
        assert (result["category"], result["probability"]) == (final["risk_category"], final.get("probability_rf"))


def test_satu_kunci_per_sesi_dilepas_setelah_stream(web):
    sid = session(web, no_llm=True)
    answer(web, sid, fields=P001_RAW)
    lock: threading.Lock = web.core.store.get(sid).lock
    assert lock.acquire(blocking=False)
    lock.release()
