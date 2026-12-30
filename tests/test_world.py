"""Uji denah rumah sakit di Konsultasi: timeline dari jejak graph asli, populasi yang
divalidasi terhadap DEATH_EVENT, panel kanan Konsultasi (AppTest), dan tanpa request ke internet.

AppTest tidak menjalankan JavaScript komponen; perilaku browser diperiksa dengan
Playwright di luar repo (lihat laporan). Di sini diperiksa data yang dikirim ke komponen.
"""
import html
import itertools
import json
import math
import re
import tomllib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import world_trace
from agents.graph import build_agent_graph
from tests.stubs import LOOP_STUB_NODES, STUB_NODES, stub_raw_input

ROOT = Path(__file__).resolve().parent.parent
PAGE = "app_pages/konsultasi.py"
COMPONENT_DIR = ROOT / "components" / "hospital_world"
SVG_NAMESPACE = "http://www.w3.org/2000/svg"


@pytest.fixture(scope="module")
def single_graph():
    return world_trace.build_single_graph()


@pytest.fixture(scope="module")
def payloads(single_graph):
    return {label: world_trace.single_payload(single_graph, case)
            for label, case in world_trace.example_cases().items()}


@pytest.fixture(scope="module")
def population():
    patients = world_trace.run_population(world_trace.build_population_graph(), world_trace.test_split())
    return patients, world_trace.population_metrics(patients)


def by_id(payloads, patient_id):
    return next(p for p in payloads.values() if p["patient"]["id"] == patient_id)


# ---------- timeline satu pasien (skenario 9) ----------

def test_lima_pasien_pilihan():
    labels = list(world_trace.example_cases())
    assert len(labels) == 5
    assert labels[0].startswith("P001")


def test_timeline_mengikuti_jalur_graph_dan_pesan(payloads):
    for label, payload in payloads.items():
        events = payload["events"]
        assert [e["node"] for e in events] == payload["path"], label
        assert [e["step"] for e in events] == list(range(1, len(events) + 1))
        assert all(e["message"] is not None for e in events), label
        for event in events:
            assert event["message"]["sender"] == event["node"]
        for previous, event in zip(events, events[1:]):
            assert event["from"] == previous["node"]


def test_p001_asli_high_tanpa_loop(payloads):
    payload = by_id(payloads, "P001")
    assert payload["patient"]["category"] == "HIGH"
    assert round(payload["patient"]["probability"], 4) == 0.8572
    assert payload["patient"]["iterations"] == 0
    assert not any(e["back_edge"] for e in payload["events"])


def test_pasien_dekat_ambang_kembali_ke_triage_dengan_putaran(payloads):
    payload = by_id(payloads, "UJI-282")
    assert round(payload["patient"]["probability"], 4) == 0.6107
    back = [e for e in payload["events"] if e["back_edge"]]
    # Node asli: suara pohon terbelah -> dua putaran simulasi (batas MAX_SIM), HIGH tetap.
    assert [(e["from"], e["node"], e["round"]) for e in back] == [
        ("evaluasi", "triase", 1), ("evaluasi", "triase", 2)]
    assert [e["visit"] for e in payload["events"] if e["node"] == "triase"] == [1, 2, 3]
    assert back[0]["loop"] == "uji ulang simulasi"
    assert payload["patient"]["category"] == "HIGH" and payload["patient"]["confidence"] == "RENDAH"


def test_p001_imputasi_memicu_loop_keyakinan(payloads):
    payload = by_id(payloads, "P001-IMPUTASI")
    assert round(payload["patient"]["probability"], 4) == 0.3577
    assert payload["patient"]["category"] == "UNCERTAIN"
    assert payload["path"].count("evaluasi") == 2          # 1 putaran uji ulang simulasi


def test_data_perlu_repair_kembali_ke_pendaftaran(payloads):
    payload = by_id(payloads, "P003-REPAIR")
    assert payload["path"][:3] == ["penerima", "penerima", "data"]
    repair = payload["events"][1]
    assert payload["events"][0]["back_edge"] is False and repair["back_edge"] is True
    assert repair["loop"] == "perbaikan data" and repair["round"] == 1
    assert "0.2 -> 20.0" in repair["message"]["text"]
    assert payload["patient"]["category"] == "HIGH"


def test_data_tidak_valid_berakhir_review(payloads):
    payload = by_id(payloads, "P002-INVALID")
    assert payload["path"] == ["penerima", "laporan"]
    assert payload["patient"]["category"] == "REVIEW"
    assert payload["patient"]["probability"] is None


def test_kategori_event_dari_state_setelah_langkah(payloads):
    payload = by_id(payloads, "P001")
    categories = [e["category"] for e in payload["events"]]
    assert categories[:3] == [None, None, None]          # belum ada kategori sebelum Agen Triase
    assert categories[3:] == ["HIGH"] * (len(categories) - 3)


def test_ruangan_mencakup_semua_node_graph_loop(single_graph):
    nodes = {r["node"] for r in world_trace.rooms()}
    graph_nodes = set(single_graph.get_graph().nodes) - {"__start__", "__end__"}
    assert graph_nodes <= nodes
    edges = world_trace.graph_edges(single_graph)
    assert {(e["from"], e["to"]) for e in edges if e["back"]} == world_trace.BACK_EDGES
    assert {"from": "entry", "to": "penerima", "back": False, "conditional": False} in edges
    assert len(world_trace.rooms()) == 7                 # lobi + 6 ruang agen


def test_timeline_stub_sama_dengan_jejak_graph():
    graph = build_agent_graph({**STUB_NODES, **LOOP_STUB_NODES})
    trace = world_trace.trace_patient(graph, {"patient_id": "stub_near", "raw_input": stub_raw_input()})
    events = world_trace.build_events(trace)
    assert [e["node"] for e in events] == trace["path"]
    assert [e["round"] for e in events if e["node"] == "triase"] == [0, 1, 2]


# ---------- populasi (skenario 10) ----------

def test_populasi_data_uji_sama_dengan_evaluasi_terbaru(population):
    patients, metrics = population
    assert metrics["n"] == len(patients) == 60
    assert round(metrics["accuracy"], 4) == 0.7167
    assert round(metrics["precision"], 4) == 0.5455
    assert round(metrics["recall"], 4) == 0.6316
    assert metrics["confusion"] == [[31, 10], [7, 12]]
    # Graph loop asli: 27 pasien masuk loop (uji ketahanan), 8 berakhir keyakinan RENDAH.
    assert metrics["looped"] == 27
    assert metrics["low_confidence"] == 8


def test_populasi_kalibrasi_per_kategori(population):
    _, metrics = population
    table = {row["kategori"]: row for row in metrics["calibration"]}
    assert {k: table[k]["jumlah"] for k in table} == {"LOW": 23, "UNCERTAIN": 22, "HIGH": 15}
    assert round(table["HIGH"]["death_event_aktual"], 2) == 0.60
    assert round(table["LOW"]["rata_rata_probabilitas"], 3) == 0.200


def test_kategori_populasi_sesuai_ambang_triage(population):
    patients, _ = population
    for patient in patients:
        p = patient["probability"]
        expected = "LOW" if p < 0.30 else "HIGH" if p > 0.60 else "UNCERTAIN"
        assert patient["category"] == expected                       # loop tidak mengubah kategori
        assert patient["path"][:5] == ["penerima", "data", "prediksi", "triase", "evaluasi"]
        assert patient["path"][-1] == "laporan"
        assert patient["path"].count("evaluasi") - 1 == patient["simulation_rounds"] <= 2


# ---------- rumah sakit hidup ----------

def test_ringkasan_akhir_rumah_sakit_hidup_sama_dengan_population_eval(population):
    patients, metrics = population
    official = json.loads((ROOT / "models" / "population_eval.json").read_text(encoding="utf-8"))
    loop = official["loop_keyakinan"]
    live = world_trace.live_population(patients)
    summary = live["summary"]
    assert summary["patients"] == loop["patients"] == 60
    assert summary["entered_simulation"] == loop["entered_simulation"] == 27
    assert summary["looped"] == metrics["looped"] == 27
    assert summary["simulation_rounds"] == loop["simulation_rounds"]
    assert summary["confidence"] == loop["confidence"]
    assert round(summary["accuracy"], 4) == round(metrics["accuracy"], 4) == 0.7167
    # Yang dihitung browser saat pasien terakhir tiba (field per pasien di payload) sama.
    merged = live["patients"]
    assert all(p["done"] <= live["total"] for p in merged)
    scored = [p["correct"] for p in merged if p["correct"] is not None]
    assert round(sum(scored) / len(scored), 4) == 0.7167
    assert sum(1 for p in merged if p["looped"]) == 27
    assert {c: sum(1 for p in merged if p["confidence"] == c) for c in loop["confidence"]} == loop["confidence"]
    assert {c: sum(1 for p in merged if p["category"] == c) for c in ("LOW", "UNCERTAIN", "HIGH")} == {
        "LOW": 23, "UNCERTAIN": 22, "HIGH": 15}


def test_jadwal_hidup_berjeda_acak_tetapi_deterministik(population):
    patients, _ = population
    a = world_trace.population_schedule(patients, seed=world_trace.LIVE_SEED)
    b = world_trace.population_schedule(patients, seed=world_trace.LIVE_SEED)
    plain = world_trace.population_schedule(patients)
    assert a == b                                                        # seed sama -> jadwal sama
    departs = [p["legs"][0]["depart"] for p in a["plans"]]
    gaps = [round(y - x, 3) for x, y in zip(departs, departs[1:])]
    low, high = (world_trace.POP_RELEASE * f for f in world_trace.LIVE_JITTER)
    assert all(low - 0.002 <= g <= high + 0.002 for g in gaps) and len(set(gaps)) > 10
    assert [p["legs"][0]["depart"] for p in plain["plans"]][:3] == [0.0, 0.45, 0.9]   # mode validasi tetap


def test_pasien_chat_digabung_tanpa_mengubah_angka_populasi(population):
    patients, _ = population
    live = world_trace.live_population(patients)
    before = json.dumps(live, sort_keys=True)
    focus = world_trace.session_payload(chat_graph_world(), chat_history(), "CHAT-001")
    empty = world_trace.live_payload(live)
    merged = world_trace.live_payload(live, focus)
    assert json.dumps(live, sort_keys=True) == before                    # populasi tidak diubah
    assert merged["population"] == empty["population"] == live
    assert merged["population"]["summary"] == world_trace.live_summary(patients)
    assert empty["focus"] is None and merged["mode"] == "live"
    assert merged["focus"]["patient"]["id"] == "CHAT-001"
    assert [e["node"] for e in merged["focus"]["events"]] == [e["node"] for e in focus["events"]]
    assert merged["turn_key"] == focus["turn_key"] and merged["source"] == "Konsultasi (sesi ini)"
    assert "patients" not in merged["focus"] and "rooms" not in merged["focus"]


def test_payload_populasi(population):
    patients, _ = population
    payload = world_trace.population_payload(world_trace.build_population_graph(), patients)
    assert payload["mode"] == "population" and len(payload["patients"]) == 60
    assert {p["truth"] for p in payload["patients"]} == {0, 1}


# ---------- cadangan tanpa JavaScript ----------

def test_svg_statis_berisi_semua_ruangan_dan_jalur(payloads):
    payload = by_id(payloads, "UJI-282")
    svg = world_trace.static_svg(payload)
    for room in world_trace.rooms():
        for line in room["lines"]:                               # papan nama bisa dua baris
            assert f">{html.escape(line)}</text>" in svg
    walks = [e["walk"] for e in payload["events"] if len(e["walk"]["points"]) > 1]
    assert svg.count("<polyline") == len(walks) + 1          # + jalan ke pintu keluar
    assert 'stroke-dasharray="8 6"' in svg                    # koridor balik (loop)
    assert 'translate="no"' in svg


# ---------- tanpa internet (skenario 12) ----------

def external_urls(text: str) -> list[str]:
    return [u for u in re.findall(r"(?:https?:)?//[\w.-]+\.[a-z]{2,}[^\s\"'`)]*", text)
            if not u.startswith(SVG_NAMESPACE)]


def test_komponen_tanpa_url_eksternal():
    for name in ("world.html", "world.css", "world.js", "__init__.py"):
        text = (COMPONENT_DIR / name).read_text(encoding="utf-8")
        assert external_urls(text) == [], name


def test_tema_memakai_font_lokal():
    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["server"]["enableStaticServing"] is True
    theme = config["theme"]
    assert "http" not in theme["font"] and "http" not in theme["codeFont"]
    families = {face["family"] for face in theme["fontFaces"]}
    assert families == {"Plus Jakarta Sans", "JetBrains Mono"}
    for face in theme["fontFaces"]:
        assert face["url"].startswith("app/static/fonts/")
        assert (ROOT / face["url"].removeprefix("app/")).is_file()
    assert (ROOT / "static" / "fonts" / "OFL-plus-jakarta-sans.txt").is_file()
    assert (ROOT / "static" / "fonts" / "OFL-jetbrains-mono.txt").is_file()


def test_ui_tidak_memuat_nama_referensi_komersial():
    texts = [(COMPONENT_DIR / n).read_text(encoding="utf-8") for n in ("world.html", "world.css", "world.js")]
    texts.append((ROOT / PAGE).read_text(encoding="utf-8"))
    assert all("simile" not in t.lower() for t in texts)


# ---------- menu: hanya Konsultasi dan Alur Sistem ----------

def test_menu_hanya_konsultasi_dan_alur_sistem():
    text = (ROOT / "app.py").read_text(encoding="utf-8")
    pages = re.findall(r'"app_pages/(\w+)\.py"', text)
    assert pages == ["konsultasi", "alur_sistem"]
    assert not (ROOT / "app_pages" / "simulasi_rumah_sakit.py").exists()
    for path in [ROOT / "app.py", *(ROOT / "app_pages").glob("*.py")]:
        code = path.read_text(encoding="utf-8")
        assert "simulasi_rumah_sakit" not in code and "SIM_PAGE" not in code, path.name


def crosses(segment, rect, margin=1.0) -> bool:
    (x1, y1), (x2, y2) = segment
    left, top = rect["x"] + margin, rect["y"] + margin
    right, bottom = rect["x"] + rect["w"] - margin, rect["y"] + rect["h"] - margin
    lo_x, hi_x, lo_y, hi_y = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
    return lo_x < right and hi_x > left and lo_y < bottom and hi_y > top


def on_segment(point, segment) -> bool:
    (x, y), ((x1, y1), (x2, y2)) = point, segment
    return min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2) and (x1 == x2 == x or y1 == y2 == y)


def test_rute_siku_lewat_pintu_dan_koridor_tidak_menembus_ruangan():
    places = world_trace.places()
    rooms = world_trace.rooms()
    for start, end in itertools.product(places, places):
        for start_at, end_at in (("spot", "spot"), ("staff", "staff")):
            points = world_trace.route(start, end, start_at, end_at)
            assert points[0] == (places[start][start_at]["x"], places[start][start_at]["y"])
            assert points[-1] == (places[end][end_at]["x"], places[end][end_at]["y"])
            for segment in zip(points, points[1:]):
                (x1, y1), (x2, y2) = segment
                assert x1 == x2 or y1 == y2, (start, end, points)       # siku-siku
                for room in rooms:
                    if room["node"] not in (start, end):
                        assert not crosses(segment, room), (start, end, room["node"])
            if start != end and "exit" not in (start, end):
                for node in (start, end):                                # lewat pintu keduanya
                    door = places[node]["door"]
                    assert any(on_segment((door["x"], door["y"]), seg) for seg in zip(points, points[1:]))


def test_pengguna_berdiri_di_lobi():
    assert world_trace.room_of("pengguna") == "entry"
    for agent in ("penerima", "data", "prediksi", "triase", "evaluasi", "laporan"):
        assert world_trace.room_of(agent) == agent                       # satu ruangan per agen
    lobby = world_trace.places()["entry"]
    assert lobby["user"] != lobby["staff"]                                # di depan meja, bukan di kursi petugas


# ---------- urutan pesan per langkah (percakapan yang bergerak) ----------

def test_satu_pesan_per_langkah_dan_pengirim_sebelum_penerima(payloads):
    for label, payload in payloads.items():
        events = payload["events"]
        assert len({e["step"] for e in events}) == len(events), label
        for event in events:
            t, message = event["t"], event["message"]
            # nyala pengirim -> gelembung -> amplop berangkat -> amplop tiba (penerima menyala)
            assert t["start"] < t["arrive"] < t["bubble"] < t["send"] < t["receive"] < t["end"], label
            assert message["sender"] == event["node"]
            assert message["route"][0] == pytest.approx(
                world_trace.route(message["sender_room"], message["receiver_room"], "staff", "staff")[0])
            assert event["walk"]["t1"] == t["arrive"]                  # pasien tiba saat ruangan menyala
        for previous, event in zip(events, events[1:]):
            assert previous["t"]["receive"] < event["t"]["bubble"]     # pesan berikutnya setelah tiba
            assert event["walk"]["t0"] == previous["t"]["send"]        # pasien menyusul amplop
            assert previous["message"]["receiver_room"] == event["room"]
        assert events[-1]["message"]["receiver"] == "pengguna", label
        assert payload["final_walk"]["to"] == "exit"
        assert payload["total"] > payload["final_walk"]["t1"]


def test_panel_bertambah_bertahap_satu_per_satu(payloads):
    payload = by_id(payloads, "UJI-282")
    receives = [e["t"]["receive"] for e in payload["events"]]

    def visible(t):
        return sum(1 for r in receives if r <= t)

    assert visible(0) == 0
    times = [i * 0.05 for i in range(int(payload["total"] / 0.05) + 2)]
    counts = [visible(t) for t in times]
    assert all(b - a in (0, 1) for a, b in zip(counts, counts[1:]))
    assert counts[-1] == len(receives)
    assert payload["seconds_per_message"] == 2.5
    assert receives[1] - receives[0] == pytest.approx(2.5)


def test_loop_tampil_sebagai_koridor_putaran_setelah_dilalui(payloads):
    payload = by_id(payloads, "UJI-282")
    loops = payload["loops"]
    assert [(l["from"], l["to"], l["round"]) for l in loops] == [
        ("evaluasi", "triase", 1), ("evaluasi", "triase", 2)]
    events = payload["events"]
    sims = [events[i - 1] for i, e in enumerate(events) if e["back_edge"]]
    assert [l["t_show"] for l in loops] == [e["t"]["send"] for e in sims]  # baru tampil saat dilalui
    assert loops[0]["points"] == world_trace.route("evaluasi", "triase")
    rounds = [e["message"]["round"] for e in payload["events"] if e["node"] == "triase"]
    assert rounds == [0, 1, 2]                                         # label "putaran n" di panel
    assert by_id(payloads, "P001")["loops"] == []


def test_loop_ke_agen_yang_sama_punya_rute_putar_terlihat(payloads):
    """Perbaikan data (penerima->penerima) dan revisi laporan (laporan->laporan): route(a, a)
    hanya satu titik, sehingga komponen gagal membaca segmen (x1 undefined). Loop harus berupa
    jalur putar lewat pintu dan koridor sendiri."""
    places, rooms = world_trace.places(), world_trace.rooms()
    for agent in ("penerima", "laporan"):
        points = world_trace.loop_route(agent)
        spot = (places[agent]["spot"]["x"], places[agent]["spot"]["y"])
        assert points[0] == points[-1] == spot
        segments = list(zip(points, points[1:]))
        assert len(segments) >= 4 and all(math.dist(*s) > 0 for s in segments)
        door = places[agent]["door"]
        assert any(on_segment((door["x"], door["y"]), s) for s in segments)   # keluar lewat pintu
        for (x1, y1), (x2, y2) in segments:
            assert x1 == x2 or y1 == y2
        for segment in segments:
            for room in rooms:
                if room["node"] != agent:
                    assert not crosses(segment, room), (agent, room["node"])
    self_loops = [l for p in payloads.values() for l in p["loops"] if l["from"] == l["to"]]
    assert self_loops, "contoh EF 0,2 harus memicu loop perbaikan data"
    for loop in self_loops:
        assert loop["points"] == world_trace.loop_route(loop["to"])
    for payload in payloads.values():                                   # setiap loop punya segmen
        for loop in payload["loops"]:
            assert len(loop["points"]) >= 2 and world_trace.route_length(loop["points"]) > 0


# ---------- populasi: antrean rapi ----------

def test_jadwal_populasi_antre_satu_per_ruangan(population):
    patients, _ = population
    payload = world_trace.population_payload(world_trace.build_population_graph(), patients)
    plans = payload["patients"]
    for node in ("penerima", "data", "prediksi", "triase", "evaluasi", "laporan"):
        slots = sorted((leg["start"], leg["end"]) for p in plans for leg in p["legs"] if leg["node"] == node)
        for (s1, e1), (s2, e2) in zip(slots, slots[1:]):
            assert s2 >= e1 - 1e-9, node                               # satu pasien dilayani sekaligus
    departs = [p["legs"][0]["depart"] for p in plans]
    assert departs == sorted(departs)                                   # keluar lobi bergiliran
    assert sorted(p["exit_rank"] for p in plans) == list(range(len(plans)))
    for plan in plans:
        triage = next(leg for leg in plan["legs"] if leg["node"] == "triase")
        assert plan["colored_at"] == triage["end"]                     # baju abu-abu sampai Agen Triase
        for leg in plan["legs"]:
            assert leg["depart"] <= leg["arrive"] <= leg["start"] < leg["end"]
    assert set(payload["routes"]) >= {"entry>penerima", "laporan>exit"}   # Agen Laporan terakhir


# ---------- putar ulang dari Konsultasi ----------

def chat_history():
    """Riwayat Konsultasi P001 dua pesan, berbentuk sama dengan st.session_state.history."""
    from main import P001

    raw = dict(P001["raw_input"])
    first = {k: v for k, v in raw.items() if k not in ("creatinine_phosphokinase", "platelets")}
    return [
        {"id": "u1", "role": "user", "content": "data pasien"},
        {"id": "a1", "role": "assistant", "path": ["penerima"], "collected": first,
         "functions": ["chat_intake", "ask_missing"]},
        {"id": "u2", "role": "user", "content": "CPK 582, trombosit 265 ribu."},
        {"id": "a2", "role": "assistant", "path": ["penerima", "data", "prediksi", "triase", "evaluasi",
                                                    "laporan"],
         "collected": raw,
         "result": {"patient_id": "CHAT-001", "risk_category": "HIGH", "probability_rf": 0.857161034,
                    "supermen_path": ["intake", "cleaning", "classification", "triage", "evaluator",
                                      "recommendation", "report", "reviewer"]}},
    ]


def test_payload_tombol_konsultasi_membawa_jejak_pesan():
    from main import P001

    request = world_trace.chat_replay_request(chat_history(), 3)
    assert request["patient_id"] == "CHAT-001" and request["entry_id"] == "a2"
    assert request["raw_input"] == P001["raw_input"]
    assert [t["path"] for t in request["turns"]] == [
        ["penerima"], ["penerima", "data", "prediksi", "triase", "evaluasi", "laporan"]]
    json.dumps(request)                                                 # aman disimpan/di-cache
    with pytest.raises(ValueError):
        world_trace.chat_replay_request(chat_history(), 1)              # balasan tanpa hasil


def test_putar_ulang_konsultasi_memakai_graph_asli_dan_agen_chat():
    request = world_trace.chat_replay_request(chat_history(), 3)
    payload = world_trace.replay_payload(world_trace.build_chat_supermen_graph(), request)
    assert payload["autoplay"] is True and payload["replay"]["matches"] is True
    assert payload["path"] == ["penerima", "penerima", "data", "prediksi", "triase", "evaluasi", "laporan"]
    pairs = [(e["message"]["sender"], e["message"]["receiver"]) for e in payload["events"]]
    assert pairs[:3] == [("penerima", "pengguna"), ("penerima", "data"), ("data", "prediksi")]
    assert pairs[-1] == ("laporan", "pengguna")
    assert payload["events"][0]["message"]["text"].endswith("Mohon lengkapi CPK dan trombosit.")
    assert payload["events"][0]["moves"] is True and payload["events"][0]["room"] == "penerima"
    assert payload["events"][1]["back_edge"] is False                   # giliran baru, bukan loop
    assert payload["patient"]["category"] == "HIGH"
    assert round(payload["patient"]["probability"], 4) == 0.8572
    assert "85.72%" in payload["events"][3]["message"]["text"]


# ---------- tanpa terjemahan otomatis browser ----------

def test_notranslate_di_komponen_header_dan_meta():
    root = (COMPONENT_DIR / "world.html").read_text(encoding="utf-8")
    first_tag = root.split(">", 1)[0]
    assert 'translate="no"' in first_tag and "notranslate" in first_tag
    import webui

    assert 'name = "google"' in webui.NOTRANSLATE_JS and 'content = "notranslate"' in webui.NOTRANSLATE_JS
    assert 'setAttribute("translate", "no")' in webui.NOTRANSLATE_JS
    assert "install_notranslate()" in (ROOT / "app.py").read_text(encoding="utf-8")
    header = (ROOT / "webui.py").read_text(encoding="utf-8")
    assert 'class="sm-header notranslate" translate="no"' in header


def test_halaman_memasang_skrip_notranslate(monkeypatch):
    at = open_konsultasi(monkeypatch)
    scripts = [h for h in at.get("html") if "notranslate" in h.proto.body]
    assert scripts and scripts[0].proto.unsafe_allow_javascript is True


# ---------- Konsultasi dua kolom: denah tersinkron dengan chat ----------

def chat_graph_world():
    return world_trace.build_chat_supermen_graph()


def assistant(entry_id, path, collected=None, **extra):
    return {"id": entry_id, "role": "assistant", "path": path, "collected": collected or {}, **extra}


def test_tema_rumah_sakit_jantung_nama_ruangan():
    labels = {room["node"]: room["label"] for room in world_trace.rooms()}
    assert labels == {"entry": "Lobi Poli Jantung", "penerima": "Agen Penerima", "data": "Agen Data",
                      "prediksi": "Agen Prediksi", "triase": "Agen Triase", "evaluasi": "Agen Evaluasi",
                      "laporan": "Agen Laporan"}
    lines = {room["node"]: room["lines"][1] for room in world_trace.rooms()}
    assert lines["triase"] == "Triase Kardiologi" and lines["data"] == "Laboratorium Data"
    staff = {room["node"]: room["staff_title"] for room in world_trace.rooms()}
    assert all("dokter" not in title.lower() for title in staff.values())  # bot bukan dokter
    js = (COMPONENT_DIR / "world.js").read_text(encoding="utf-8")
    for decoration in ("function ekg(", "function echoCart(", "hw-heart", "tabung darah"):
        assert decoration in js
    # Merah hanya untuk simbol hati dan kategori HIGH, bukan perabot lain.
    assert js.count("#C5352B") == 1


def test_denah_tanpa_saran_obat_dosis_atau_diagnosis():
    texts = " ".join(
        " ".join([room["label"], room["subtitle"] or "", room["staff_title"]]) for room in world_trace.rooms())
    texts += (COMPONENT_DIR / "world.js").read_text(encoding="utf-8")
    for word in (r"\d+\s?mg\b", r"\btablet\b", r"\bdosis\b", r"\bobat\b", r"\bresep\b", r"diagnosis:"):
        assert not re.search(word, texts.lower()), word


def test_sesi_kosong_peta_kosong_tanpa_pasien():
    payload = world_trace.session_payload(chat_graph_world(), [], "CHAT-001")
    assert payload["layout"] == "compact" and payload["events"] == []
    assert payload["patient"] is None and payload["final_walk"] is None
    assert payload["turn_key"] == "kosong"
    json.dumps(payload)


def test_ask_missing_pasien_menunggu_di_pendaftaran():
    history = chat_history()[:2]
    payload = world_trace.session_payload(chat_graph_world(), history, "CHAT-001")
    nodes = [e["node"] for e in payload["events"]]
    assert nodes == ["penerima"]
    ask = payload["events"][0]
    assert ask["room"] == "penerima" and ask["moves"] is True
    assert ask["walk"]["to"] == "penerima"                                # pasien berjalan ke Agen Penerima
    assert ask["message"]["receiver"] == "pengguna"
    assert ask["message"]["text"].endswith("Mohon lengkapi CPK dan trombosit.")
    assert payload["patient"]["id"] == "CHAT-001"
    assert payload["final_walk"] is None and payload["patient_room"] == "penerima"   # menunggu
    assert payload["autoplay"] is True and payload["start_at"] == payload["events"][0]["t"]["start"]


def test_pasien_yang_sama_melanjutkan_setelah_data_lengkap():
    world = chat_graph_world()
    first = world_trace.session_payload(world, chat_history()[:2], "CHAT-001")
    payload = world_trace.session_payload(world, chat_history(), "CHAT-001")
    assert payload["patient"]["id"] == first["patient"]["id"] == "CHAT-001"
    # giliran pertama tetap ada; pemutaran mulai dari giliran kedua
    assert payload["events"][:1] == first["events"][:1]
    assert payload["start_at"] == payload["events"][1]["t"]["start"] > 0
    assert payload["patient"]["appear"] == first["patient"]["appear"]
    # pasien berangkat dari Agen Penerima (tempat ia menunggu), bukan masuk lagi dari lobi
    assert payload["events"][1]["walk"]["from"] == "penerima" and not payload["events"][1]["back_edge"]
    assert [e["node"] for e in payload["events"][1:]] == [
        "penerima", "data", "prediksi", "triase", "evaluasi", "laporan"]
    assert payload["final_walk"]["to"] == "exit"
    assert payload["patient"]["category"] == "HIGH" and round(payload["patient"]["probability"], 4) == 0.8572
    assert payload["turn_key"] == "a2" != first["turn_key"]


@pytest.mark.parametrize("node, kind, text", [
    ("general_answer", "info", "Pertanyaan tentang sistem dijawab singkat."),
    ("out_of_scope", "decision", "Maaf, di luar cakupan."),
])
def test_pertanyaan_dijawab_agen_penerima_tanpa_pasien(node, kind, text):
    history = [assistant("q1", ["penerima"], functions=["chat_intake", node])]
    payload = world_trace.session_payload(chat_graph_world(), history, "CHAT-001")
    events = payload["events"]
    assert [e["node"] for e in events] == ["penerima"]
    assert all(e["room"] == "penerima" and e["moves"] is False for e in events)
    answer = events[0]["message"]
    assert answer["receiver"] == "pengguna" and answer["kind"] == kind
    assert text in answer["text"]
    assert payload["patient"] is None and payload["final_walk"] is None   # tidak ada pasien berjalan


def test_hasil_menutup_sesi_dan_pertanyaan_berikutnya_mulai_baru():
    history = chat_history() + [{"id": "u3", "role": "user", "content": "Siapa presiden?"},
                                assistant("a3", ["penerima"], functions=["chat_intake", "out_of_scope"])]
    payload = world_trace.session_payload(chat_graph_world(), history, "CHAT-002")
    assert [e["node"] for e in payload["events"]] == ["penerima"]
    assert payload["patient"] is None and payload["turn_key"] == "a3"


def open_konsultasi(monkeypatch, *extractions):
    import chat_graph
    from tests.test_chat import FakeLLM

    monkeypatch.setenv("GROQ_API_KEY", "gsk_palsu_untuk_tes")
    llm = FakeLLM(list(extractions))
    monkeypatch.setattr(chat_graph, "make_llm", lambda: llm)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    return at


def konsul_payload(at):
    return at.session_state["konsul_world_payload"]


def test_konsultasi_dua_kolom_dengan_komponen_denah(monkeypatch):
    at = open_konsultasi(monkeypatch)
    columns = at.columns
    assert len(columns) >= 2
    weights = [c.proto.weight for c in columns[:2]]
    assert weights[0] / sum(weights) == pytest.approx(0.4)               # kiri 40%, kanan 60%
    assert len(at.chat_input) == 1
    payload = konsul_payload(at)
    # Tampilan awal tenang: denah kosong (hanya petugas), populasi tidak berjalan.
    assert payload["mode"] == "single" and payload["layout"] == "compact"
    assert payload["events"] == [] and "population" not in payload
    assert payload["scroll_chat"] == ".st-key-konsul_chat"
    script = (ROOT / "app_pages" / "konsultasi.py").read_text(encoding="utf-8")
    assert 'render_world(payload, key=WORLD_KEY)' in script
    assert 'st.columns([2, 3]' in script
    css = (ROOT / "webui.py").read_text(encoding="utf-8")
    assert "@media (max-width: 1000px)" in css and ".st-key-konsul_chat" in css
    assert '"": "wide"' in (ROOT / "app.py").read_text(encoding="utf-8")


def test_konsultasi_denah_mengikuti_setiap_balasan_dan_pasien_baru(monkeypatch):
    from tests.test_chat import P001_PART1, P001_PART2, extraction

    at = open_konsultasi(monkeypatch, extraction("pertanyaan_umum", "di_luar_cakupan"),
                         extraction(**P001_PART1), extraction(**P001_PART2))
    at.chat_input[0].set_value("Siapa presiden Indonesia").run()
    payload = konsul_payload(at)
    focus = payload
    assert [e["node"] for e in focus["events"]] == ["penerima"]
    assert "di luar cakupan" in focus["events"][0]["message"]["text"]
    assert focus["patient"] is None

    at.chat_input[0].set_value("Pasien laki-laki 65 tahun ...").run()
    focus = konsul_payload(at)
    assert [e["node"] for e in focus["events"]][-1:] == ["penerima"]
    assert focus["patient"]["id"] == "CHAT-001" and focus["patient_room"] == "penerima"
    first_key = focus["turn_key"]

    at.chat_input[0].set_value("CPK 582, trombosit 265 ribu.").run()
    assert not at.exception
    payload = konsul_payload(at)
    focus = payload
    assert payload["mode"] == "single"
    assert focus["patient"]["id"] == "CHAT-001" and payload["turn_key"] != first_key
    assert focus["path"][-1] == "laporan" and focus["final_walk"]["to"] == "exit"
    assert focus["patient"]["category"] == "HIGH"
    assert "85.72%" in focus["events"][-1]["message"]["text"]

    at.button(key="new_patient").click().run()
    payload = konsul_payload(at)
    assert payload["events"] == [] and payload["patient"] is None and payload["turn_key"] == "kosong"


def segmented(at, key):
    return next(b for b in at.get("button_group") if b.key == key)


def test_pasien_contoh_diputar_di_panel_kanan(monkeypatch):
    at = open_konsultasi(monkeypatch)
    labels = list(world_trace.example_cases())
    assert len(labels) == 5
    for label in labels:
        assert at.button(key=f"example_{label}").label == label        # menu "Pasien contoh"
    at.button(key=f"example_{labels[0]}").click().run()
    assert not at.exception
    payload = konsul_payload(at)
    assert payload["layout"] == "compact" and payload["autoplay"] is True
    assert payload["patient"]["id"] == "P001" and payload["patient"]["category"] == "HIGH"
    assert round(payload["patient"]["probability"], 4) == 0.8572
    assert payload["source"] == "Pasien contoh: P001" and payload["stub_nodes"] == []
    assert not any("STUB" in c.value for c in at.caption)                # semua node asli
    assert any("graph 6 agen" in c.value for c in at.caption)

    near = next(label for label in labels if "ambang" in label)
    at.button(key=f"example_{near}").click().run()
    assert any(e["back_edge"] for e in konsul_payload(at)["events"])  # loop keyakinan tampil
    at.button(key="konsul_back").click().run()
    payload = konsul_payload(at)
    assert payload["mode"] == "single" and payload["events"] == []
    assert payload["source"] == "Konsultasi (sesi ini)"


def test_populasi_di_panel_kanan_dan_kembali_ke_pasien_ini(monkeypatch):
    at = open_konsultasi(monkeypatch)
    mode = segmented(at, "konsul_map_mode")
    assert list(mode.options)[:2] == ["Pasien ini", "Validasi populasi"]
    assert mode.value == "Pasien ini"
    mode.set_value("Validasi populasi").run()
    assert not at.exception
    payload = konsul_payload(at)
    assert payload["mode"] == "population" and payload["layout"] == "compact"
    assert len(payload["patients"]) == 60 and {p["truth"] for p in payload["patients"]} == {0, 1}
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Akurasi (ambang 0.5)"] == "0.7167"
    assert metrics["Presisi"] == "0.5455" and metrics["Recall"] == "0.6316"
    assert metrics["Pasien yang berputar"] == "27"
    frames = [d.value for d in at.dataframe]
    assert frames[0].values.tolist() == [[31, 10], [7, 12]]           # confusion matrix
    assert list(frames[1]["Kategori"]) == [r["kategori"] for r in at.session_state["konsul_world_metrics"]["calibration"]]
    assert not any("data latih" in w.value for w in at.warning)

    segmented(at, "konsul_population").set_value("299 pasien (semua data)").run()
    assert not at.exception
    assert any("data latih" in w.value for w in at.warning)
    assert len(konsul_payload(at)["patients"]) == 299

    segmented(at, "konsul_map_mode").set_value("Pasien ini").run()
    payload = konsul_payload(at)
    assert payload["mode"] == "single" and payload["source"] == "Konsultasi (sesi ini)"
    assert len(at.metric) == 0


def test_tombol_putar_ulang_memutar_di_halaman_yang_sama(monkeypatch):
    from tests.test_chat import P001_PART1, P001_PART2, extraction

    at = open_konsultasi(monkeypatch, extraction(**P001_PART1), extraction(**P001_PART2),
                         extraction("pertanyaan_umum", "tentang_sistem"))
    at.chat_input[0].set_value("Pasien laki-laki 65 tahun ...").run()
    assert not [b for b in at.button if b.label == "Putar simulasi pesan ini"]   # belum ada hasil
    at.chat_input[0].set_value("CPK 582, trombosit 265 ribu.").run()
    assert not [b for b in at.button if b.label == "Putar simulasi pesan ini"]   # kartu masih ditahan
    at.session_state["konsul_hold"] = None              # denah: pasien sudah keluar
    segmented(at, "konsul_map_mode").set_value("Validasi populasi").run()
    buttons = [b for b in at.button if b.label == "Putar simulasi pesan ini"]
    assert len(buttons) == 1
    buttons[0].click().run()
    assert not at.exception
    assert len(at.chat_input) == 1 and len(at.session_state.history) == 4     # tetap di Konsultasi
    assert segmented(at, "konsul_map_mode").value == "Pasien ini"
    payload = konsul_payload(at)
    assert payload["mode"] == "single"                                        # tanpa populasi
    assert payload["source"] == "Putar ulang: CHAT-001" and payload["turn_key"] == "ulang-1"
    assert payload["autoplay"] is True and payload["start_at"] == 0.0 and payload["replay"]["matches"]
    assert payload["path"][:2] == ["penerima", "penerima"] and payload["path"][-1] == "laporan"
    assert payload["patient"]["category"] == "HIGH" and round(payload["patient"]["probability"], 4) == 0.8572
    [b for b in at.button if b.label == "Putar simulasi pesan ini"][0].click().run()
    assert konsul_payload(at)["turn_key"] == "ulang-2"                        # tekan lagi = mulai ulang

    at.chat_input[0].set_value("Apa arti kategori HIGH?").run()               # balasan baru: ikuti chat
    payload = konsul_payload(at)
    assert payload["mode"] == "single" and payload["source"] == "Konsultasi (sesi ini)"
    assert [e["node"] for e in payload["events"]] == ["penerima"]


def test_komponen_rumah_sakit_hidup_mengingat_jam_dan_memakai_satu_raf():
    js = (ROOT / "components" / "hospital_world" / "world.js").read_text(encoding="utf-8")
    live = js[js.index("function mountLive"):]
    live = live[:live.index("\nexport default")]
    assert "sessionStorage" in js and "saveLive(storeKey" in live            # jam tidak reset saat rerun
    assert "live_epoch" in live                                                # epoch baru = jam dari nol
    assert 'setTriggerValue("done"' in live and "existing.update(data)" in js  # aba-aba demo, jeda tanpa bangun ulang
    assert live.count("requestAnimationFrame(frame)") == 2                    # satu loop: mulai + lanjut
    assert "Mulai ulang" in js and "st.popT = 0" in live                       # hanya tombol ini yang me-reset
    assert "POP_SLOW" in live and "spot.show" in live                          # populasi melambat, pasien disorot
    assert js.count('href: "#hw-patient-stand"') == 1                         # satu sprite <use> untuk semua pasien
    assert "fetch(" not in js and "http" not in js.replace("http://www.w3.org/2000/svg", "")
