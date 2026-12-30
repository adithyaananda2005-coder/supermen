"""Tes demo otomatis Konsultasi (auto_demo.py + app_pages/konsultasi.py).

Simulasi otomatis = satu pasien, satu masalah, bergantian; lalu pasien dataset tanpa batas.
Aba-aba browser (pengetik selesai mengirim, denah selesai memutar pasien sampai keluar)
diemulasikan dengan menulis kunci auto_demo.SIGNAL_KEY, sama seperti callback komponen.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import auto_demo
import world_trace
from chat_graph import PatientExtraction
from tests.test_chat import P001_PART1, P001_PART2, P001_RAW, extraction

ROOT = Path(__file__).resolve().parent.parent

UJI_282 = {"age": 42, "anaemia": 0, "creatinine_phosphokinase": 64, "diabetes": 0,
           "ejection_fraction": 30, "high_blood_pressure": 0, "platelets": 215000,
           "serum_creatinine": 3.8, "serum_sodium": 128, "sex": 1, "smoking": 1}
P001_EF_RUSAK = {**P001_RAW, "ejection_fraction": 0.2}
P001_EF_150 = {**P001_RAW, "ejection_fraction": 150}
P001_TANPA_EF_KREATININ = {k: v for k, v in P001_RAW.items() if k not in ("ejection_fraction", "serum_creatinine")}

# Ekstraksi LLM palsu untuk kasus contoh dan penutup, sesuai urutan pesan auto_demo.FIXED.
EXAMPLE_EXTRACTIONS = [
    extraction(**P001_PART1), extraction(**P001_PART2),                 # pasien 1 (2 pesan)
    extraction(**UJI_282),                                              # pasien 2
    extraction(**P001_TANPA_EF_KREATININ), extraction(),                # pasien 3 (2 pesan)
    extraction(**P001_EF_RUSAK),                                        # pasien 4
    extraction(**P001_EF_150),                                          # pasien 5
    extraction("pertanyaan_umum", "tentang_sistem"),                    # penutup
    extraction("pertanyaan_umum", "di_luar_cakupan"),
]
CLOSING_EXTRACTIONS = EXAMPLE_EXTRACTIONS[-2:]


class RateLimitError(Exception):
    """Nama kelas sama dengan groq.RateLimitError (429)."""

    status_code = 429


class Structured:
    def __init__(self, llm):
        self.llm = llm

    def invoke(self, messages):
        self.llm.calls += 1
        item = self.llm.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class DemoLLM:
    """LLM palsu: ekstraksi berurutan; item berupa Exception dilempar (Groq gagal)."""

    def __init__(self, items):
        self.items = list(items)
        self.calls = 0

    def with_structured_output(self, schema, **kwargs):
        assert schema is PatientExtraction
        return Structured(self)

    def invoke(self, messages):
        return AIMessage("Penjelasan singkat dari LLM palsu.")


_ROWS: list[dict] = []


def rows() -> list[dict]:
    if not _ROWS:
        data = world_trace.load_dataset()
        _ROWS.extend({**world_trace.row_to_raw(row), "index": int(i), "DEATH_EVENT": int(row["DEATH_EVENT"])}
                     for i, row in data.iterrows())
    return _ROWS


def dataset_raw(number: int) -> dict:
    return dict(auto_demo.dataset_case(number, rows(), no_llm=True).steps[0].raw)


def open_page(monkeypatch, items):
    import chat_graph

    monkeypatch.setenv("GROQ_API_KEY", "gsk_palsu_untuk_tes")
    llm = DemoLLM(items)
    monkeypatch.setattr(chat_graph, "make_llm", lambda: llm)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    return at, llm


def auto(at):
    return at.session_state[auto_demo.AUTO_KEY]


def payload(at):
    return at.session_state["konsul_world_payload"]


def history(at):
    return at.session_state["history"]


def signal(at, kind, value):
    at.session_state[auto_demo.SIGNAL_KEY] = (kind, value)
    at.run()
    assert not at.exception, at.exception


def send_step(at):
    """Pengetik selesai mengetik pesan langkah ini dan menekan kirim."""
    state = auto(at)
    assert state["phase"] == "typing", state["phase"]
    signal(at, "sent", auto_demo.step_id(state))


def finish_animation(at):
    signal(at, "done", auto(at)["await"])


def last_result(at):
    return history(at)[-1].get("result")


def assert_one_patient(at):
    """Selama demo denah hanya berisi petugas dan satu pasien (tanpa populasi)."""
    data = payload(at)
    assert data["mode"] == "single" and "population" not in data and "patients" not in data
    assert data["patient"] is None or isinstance(data["patient"], dict)


ARCHIVE = "konsul_demo_archive"


def archive(at) -> dict:
    return at.session_state[ARCHIVE] if ARCHIVE in at.session_state else None


def markdowns(at) -> list[str]:
    return [m.value for m in at.markdown]


def run_case(at):
    """Jalankan satu kasus penuh (semua pesannya). Mengembalikan kasus dan balasan per pesan."""
    case = auto(at)["current"]
    replies = []
    while auto(at)["current"] is case:
        send_step(at)
        assert_one_patient(at)
        replies.append(history(at)[-1])
        assert auto(at)["phase"] == "animating"
        finish_animation(at)
    return case, replies


def start_demo(at):
    at.button(key="auto_start").click().run()
    assert not at.exception, at.exception


def advance_to_dataset(at):
    """Lompat ke penutup (kasus contoh diuji di tes lain), lalu selesaikan penutup."""
    auto(at).update(case=len(auto_demo.FIXED) - 1, step=0, phase="typing")
    auto(at)["current"] = auto_demo.FIXED[-1]
    for _ in range(2):
        send_step(at)
        finish_animation(at)
    assert auto_demo.in_dataset(auto(at))


# ---------- unit: mesin kasus ----------

def test_urutan_kasus_contoh_dan_penutup():
    assert [c.key for c in auto_demo.FIXED] == ["p1", "p2", "p3", "p4", "p5", "penutup"]
    assert [len(c.steps) for c in auto_demo.FIXED] == [2, 1, 2, 1, 1, 2]
    assert auto_demo.FIXED[0].steps[1].text == "CPK 582, trombosit 265 ribu."
    assert auto_demo.FIXED[1].problem == "contoh: prediksi dekat ambang 60%"
    assert [c.title for c in auto_demo.EXAMPLES] == [f"Pasien ke-{n}" for n in range(1, 6)]
    assert "fraksi ejeksi 0,2" in auto_demo.FIXED[3].steps[0].text
    assert "fraksi ejeksi 150%" in auto_demo.FIXED[4].steps[0].text
    assert [s.text for s in auto_demo.CLOSING.steps] == ["Apa itu gagal jantung?", "Siapa presiden Indonesia"]
    assert not auto_demo.CLOSING.patient


def test_urutan_dataset_seed_42_lalu_diacak_ulang():
    first = auto_demo.dataset_order(299, 0)
    assert sorted(first) == list(range(299)) and first == auto_demo.dataset_order(299, 0)
    assert auto_demo.dataset_order(299, 1) != first
    case = auto_demo.dataset_case(0, rows(), no_llm=False)
    assert case.dataset_index == first[0] and case.title == "Pasien ke-6" and case.label == "P6"
    assert case.truth == rows()[first[0]]["DEATH_EVENT"]
    wrapped = auto_demo.dataset_case(299, rows(), no_llm=False)
    assert wrapped.dataset_index == auto_demo.dataset_order(299, 1)[0]


def test_kalimat_pasien_memuat_sebelas_atribut():
    raw = dict(UJI_282)
    for variant in range(4):
        text = auto_demo.patient_sentence(raw, variant)
        for piece in ("laki-laki", "42 tahun", "tidak anemia", "fraksi ejeksi 30%", "kreatinin", "3,8",
                      "natrium", "128", "cpk 64", "trombosit 215 ribu", "tidak diabetes",
                      "tidak hipertensi", "merokok"):
            assert piece in text.lower(), (variant, piece)
    assert len({auto_demo.patient_sentence(raw, v) for v in range(4)}) == 4


def test_batas_groq_menunggu_lalu_dikirim_ulang_tanpa_hitung_ganda():
    state: dict = {}
    auto_demo.start(state, rows())
    auto = state[auto_demo.AUTO_KEY]
    first_id = auto_demo.step_id(auto)
    assert auto_demo.handle_signal(state, "sent", first_id, rows()).step.text.startswith("Pasien laki-laki 65")
    status = auto_demo.record_turn(state, {"id": "x", "error": "batas", "retry_later": True, "path": []},
                                   rows(), now=100.0)
    assert status == "retry_later" and auto["phase"] == "typing" and auto["hold_s"] == auto_demo.RATE_WAIT_S
    assert "Menunggu batas Groq" in auto["notice"] and auto["stats"]["processed"] == 0
    typer = auto_demo.typer_data(state, now=100.0)
    assert typer["hold_ms"] == 60000 and typer["step_id"] != first_id
    # Aba-aba lama (percobaan pertama) tidak berlaku lagi.
    assert auto_demo.handle_signal(state, "sent", first_id, rows()) is None


def test_jeda_minimal_antarpanggilan_groq():
    state: dict = {}
    auto_demo.start(state, rows())
    auto = state[auto_demo.AUTO_KEY]
    auto["last_call"] = 50.0
    assert auto_demo.typer_data(state, now=53.0)["hold_ms"] == 6000
    assert auto_demo.typer_data(state, now=70.0)["hold_ms"] == 0


def test_pintu_keluar_hanya_sepuluh_pasien_terakhir():
    state: dict = {}
    auto_demo.start(state, rows())
    auto = state[auto_demo.AUTO_KEY]
    auto["case"] = len(auto_demo.FIXED)
    auto["current"] = auto_demo.case_at(auto, rows())
    outcome = {"category": "LOW", "probability": 0.1, "confidence": "TINGGI", "rounds": 0,
               "repairs": 0, "imputed": 0, "looped": False, "correct": True,
               "loops": {"repair": 0, "simulasi": 0, "revisi laporan": 0}}
    n = 0
    while auto["stats"]["processed"] < 13:          # pasien 2 pesan: dua giliran, dihitung sekali
        auto["phase"] = "waiting"
        auto_demo.record_turn(state, {"id": f"e{n}", "path": ["run_supermen"]}, rows(), outcome=outcome)
        auto_demo.handle_signal(state, "done", f"e{n}", rows())
        n += 1
    assert len(auto["exited"]) == 10 and auto["exited"][-1]["label"] == "P18"
    assert auto["stats"]["processed"] == 13 and auto["stats"]["scored"] == 13
    assert len(auto["summaries"]) == 13 and auto["summaries"][-1]["label"] == "P18"


# ---------- halaman ----------

def test_halaman_awal_tenang_tanpa_populasi(monkeypatch):
    at, _ = open_page(monkeypatch, [])
    data = payload(at)
    assert data["mode"] == "single" and data["events"] == [] and "population" not in data
    assert "demo" not in data and not history(at)
    assert at.button(key="auto_start").label == "Simulasi otomatis"
    assert not [b for b in at.button if b.key in ("auto_reset", "auto_stop")]   # Stop hanya saat demo
    assert len(at.chat_input) == 1                       # kotak ketik biasa, tidak terkunci


def test_lima_pasien_contoh_bergantian_dengan_jalur_benar(monkeypatch):
    at, llm = open_page(monkeypatch, EXAMPLE_EXTRACTIONS)
    start_demo(at)
    data = payload(at)
    assert data["mode"] == "single" and "population" not in data and data["demo"]["exited"] == []
    assert len(at.chat_input) == 0 and at.button(key="auto_pause").label == "Jeda demo"
    assert at.button(key="new_patient").disabled

    # Pasien 1: pesan a -> menunggu di Pendaftaran (ask_missing), pasien yang sama berlanjut.
    send_step(at)
    assert history(at)[-1]["functions"] == ["chat_intake", "ask_missing"]
    assert payload(at)["demo"]["wait"] == history(at)[-1]["id"] and not payload(at)["demo"]["leave"]
    # Aba-aba "done" lain diabaikan: pasien 1 tetap di pesan a.
    signal(at, "done", "id-lain")
    assert auto(at)["case"] == 0 and auto(at)["step"] == 0
    finish_animation(at)
    assert auto(at)["case"] == 0 and auto(at)["step"] == 1
    send_step(at)
    result = last_result(at)
    assert result["risk_category"] == "HIGH" and round(result["probability_rf"] * 100, 2) == 85.72
    # Kartu hasil ditahan sampai pasien keluar di denah.
    assert at.session_state["konsul_hold"] == history(at)[-1]["id"]
    assert len(at.metric) == 0 and any("Menunggu pasien selesai di denah" in c.value for c in at.caption)
    at.session_state["konsul_hold"] = None                # trigger "done" dari komponen pesan antaragen
    at.run()
    assert len(at.metric) == 1 and at.metric[0].value == "85.72%"
    assert auto(at)["outcome"]["confidence"] == "TINGGI" and auto(at)["outcome"]["rounds"] == 0
    assert payload(at)["demo"]["leave"]                  # pesan terakhir: pasien keluar setelah animasi
    # Pasien berikutnya baru mulai setelah pasien 1 keluar (aba-aba done).
    assert auto(at)["case"] == 0 and auto(at)["stats"]["processed"] == 0
    thread = at.session_state["thread_id"]
    finish_animation(at)
    assert auto(at)["case"] == 1 and auto(at)["exited"] == [{"label": "P1", "category": "HIGH"}]
    assert payload(at)["demo"]["exited"] == [{"label": "P1", "category": "HIGH"}]
    assert history(at) == []                             # thread graph pasien 1 sudah dihapus...
    blocks = archive(at)["blocks"]                       # ...tetapi percakapannya tetap di chat
    assert len(blocks) == 1 and blocks[0]["header"].startswith("Pasien ke-1 · ")
    assert "fraksi ejeksi rendah (20%)" in blocks[0]["header"]
    assert f"**{blocks[0]['header']}**" in markdowns(at)
    mini = [m for m in markdowns(at) if "sm-mini-card" in m]
    assert len(mini) == 1 and "HIGH" in mini[0] and "85.72%" in mini[0]
    assert [e["role"] for e in blocks[0]["entries"]] == ["user", "assistant"] * 2
    assert all(e["agent_log"] for e in blocks[0]["entries"] if e["role"] == "assistant")

    # Pasien 2: dekat ambang -> loop simulasi 2 putaran, keyakinan RENDAH.
    case, replies = run_case(at)
    assert case.key == "p2" and at.session_state["thread_id"] != thread
    path = replies[-1]["result"]["supermen_path"]
    assert path.count("simulation") == 2 and path.count("evaluator") == 3
    assert auto(at)["last_summary"]["confidence"] == "RENDAH"

    # Pasien 3: dua data kosong -> ditanya sekali, lalu diimputasi, 1 putaran, UNCERTAIN.
    case, replies = run_case(at)
    assert case.key == "p3" and replies[0]["functions"] == ["chat_intake", "ask_missing"]
    result = replies[-1]["result"]
    assert sorted(result["imputed_fields"]) == ["ejection_fraction", "serum_creatinine"]
    assert result["risk_category"] == "UNCERTAIN" and result["supermen_path"].count("simulation") == 1

    # Pasien 4 mulai: pasien 1-3 tetap di chat, di atas pasien 4 (berurutan).
    case = auto(at)["current"]
    send_step(at)
    replies = [history(at)[-1]]
    headers = [b["header"] for b in archive(at)["blocks"]]
    assert [h.split(" · ")[0] for h in headers] == ["Pasien ke-1", "Pasien ke-2", "Pasien ke-3"]
    md = markdowns(at)
    order = [md.index(f"**{h}**") for h in headers] + [md.index(f"**{case.header}**")]
    assert order == sorted(order)
    assert history(at)[0]["role"] == "user" and len(history(at)) == 2      # pasien 4 di bawahnya
    finish_animation(at)
    while auto(at)["current"] is case:
        send_step(at)
        replies.append(history(at)[-1])
        finish_animation(at)
    # Pasien 4: salah satuan -> repair lalu kembali ke Pendaftaran.
    assert case.key == "p4" and replies[-1]["result"]["supermen_path"][:3] == ["intake", "repair", "intake"]

    # Pasien 5: tidak valid -> REVIEW, langsung ke Rekomendasi tanpa model.
    case, replies = run_case(at)
    result = replies[-1]["result"]
    assert case.key == "p5" and result["risk_category"] == "REVIEW" and result["probability_rf"] is None
    assert result["supermen_path"][:2] == ["intake", "recommendation"]

    # Penutup: pertanyaan umum dan di luar cakupan, tanpa pasien di denah.
    case, replies = run_case(at)
    assert case.key == "penutup"
    assert [r["functions"] for r in replies] == [["chat_intake", "general_answer"], ["chat_intake", "out_of_scope"]]

    state = auto(at)
    assert [p["label"] for p in state["exited"]] == ["P1", "P2", "P3", "P4", "P5"]
    assert [p["category"] for p in state["exited"]] == ["HIGH", "HIGH", "UNCERTAIN", "HIGH", "REVIEW"]
    assert state["stats"]["processed"] == 5 and state["stats"]["looped"] == 3 and state["stats"]["scored"] == 0
    assert state["running"] and state["current"].dataset_index is not None   # tidak berhenti: lanjut dataset
    assert any("Kasus contoh selesai" in m.value for m in at.markdown)
    assert llm.items == [] and state["skipped"] == []


def step_extractions(numbers, no_llm=False):
    """Ekstraksi LLM palsu per pesan pasien dataset: atribut yang disebut pesan itu (Step.raw)."""
    return [extraction(**step.raw) for n in numbers
            for step in auto_demo.dataset_case(n, rows(), no_llm).steps]


SYMPTOMS = ("sesak", "nyeri", "bengkak", "batuk", "pusing", "lelah", "mual", "demam", "pingsan", "berdebar")


def test_tiga_puluh_pasien_dataset_semua_masalah_data_bergantian(monkeypatch):
    count = 30
    at, llm = open_page(monkeypatch, CLOSING_EXTRACTIONS + step_extractions(range(count)))
    start_demo(at)
    advance_to_dataset(at)
    expected = {"processed": 0, "looped": 0, "scored": 0, "correct": 0}
    loops = {name: 0 for name in auto_demo.LOOP_TYPES}
    scenarios, highlights = [], set()
    for n in range(count):
        case = auto(at)["current"]
        assert case.title == f"Pasien ke-{6 + n}" and case.scenario == auto_demo.SCENARIO_CYCLE[n % 6]
        scenarios.append(case.scenario)
        highlights.add(case.highlights)
        assert any(m.value == f"**{case.header}**" for m in at.markdown)   # header pasien di chat
        replies = []
        while auto(at)["current"] is case:
            send_step(at)
            assert_one_patient(at)
            replies.append(history(at)[-1])
            if auto(at)["current"] is case and auto(at)["step"] == len(case.steps) - 1:
                # Pasien berikutnya belum masuk sebelum pasien ini keluar.
                assert auto(at)["stats"]["processed"] == n
            finish_animation(at)
        assert len(replies) == len(case.steps)
        result = replies[-1]["result"]
        path = result["supermen_path"]
        if case.scenario == "salah_satuan":
            assert "repair" in path and result["risk_category"] != "REVIEW"
        if case.scenario == "mustahil":
            assert result["risk_category"] == "REVIEW"
        if case.scenario in ("kurang_dilengkapi", "kurang_imputasi"):
            assert replies[0]["functions"] == ["chat_intake", "ask_missing"]
        if case.scenario == "kurang_imputasi":
            assert result["imputed_fields"]
        summary = auto(at)["last_summary"]
        assert summary["label"] == case.label and summary["category"] == result["risk_category"]
        expected["processed"] += 1
        expected["looped"] += int(summary["looped"])
        for name in loops:
            loops[name] += int(bool(summary["loops"][name]))
        if case.scored:
            truth = rows()[case.dataset_index]["DEATH_EVENT"]
            assert summary["correct"] == ((result["probability_rf"] >= 0.5) == bool(truth))
            expected["scored"] += 1
            expected["correct"] += int(summary["correct"])
        else:
            assert summary["correct"] is None          # skenario uji tidak ikut akurasi
    assert set(scenarios) == set(auto_demo.SCENARIO_CYCLE)
    assert len(highlights) > 10                          # kondisi menonjol berbeda-beda
    stats = auto(at)["stats"]
    assert {k: stats[k] for k in expected} == expected and stats["loops"] == loops
    assert loops["repair"] >= 5 and loops["simulasi"] >= 1
    assert sum(stats["categories"].values()) == count and stats["categories"].get("REVIEW", 0) >= 5
    assert len(auto(at)["exited"]) == 10 and auto(at)["exited"][-1]["label"] == f"P{5 + count}"
    assert len(auto(at)["summaries"]) == auto_demo.SUMMARY_KEEP
    # Chat: maksimal 15 pasien (14 selesai + pasien aktif); sisanya satu baris keterangan.
    kept = archive(at)
    assert len(kept["blocks"]) == 14 and kept["hidden"] == 1 + count - 14      # penutup + 30 pasien
    assert kept["blocks"][-1]["header"].startswith(f"Pasien ke-{5 + count} ")
    assert any(c.value == f"{kept['hidden']} pasien sebelumnya disembunyikan" for c in at.caption)
    shown = {f"**{b['header']}**" for b in kept["blocks"]} | {f"**{auto(at)['current'].header}**"}
    assert len(shown) == 15 and sum(m in shown for m in markdowns(at)) == 15
    assert len(payload(at)["demo"]["exited"]) == 10
    assert llm.items == [] and auto(at)["running"]        # tidak berhenti sendiri
    assert any(f"Diproses **{count}**" in c.value for c in at.caption)
    assert any("repair" in c.value and "revisi laporan" in c.value for c in at.caption)


def test_kondisi_menonjol_dari_nilai_pasien_tanpa_gejala_karangan():
    for n in range(120):
        case = auto_demo.dataset_case(n, rows(), no_llm=False)
        raw = rows()[case.dataset_index]
        text = case.header.lower() + " " + " ".join(step.text.lower() for step in case.steps)
        assert not [w for w in SYMPTOMS if w in text], (n, text)
        assert case.problem == "data lengkap" or case.problem.startswith("skenario uji: ")
        if case.highlights == "tidak ada nilai menonjol":
            continue
        for item in case.highlights.split(", "):
            if item.startswith("fraksi ejeksi rendah"):
                assert raw["ejection_fraction"] < 30 and f"({auto_demo._num(raw['ejection_fraction'])}%)" in item
            elif item.startswith("kreatinin tinggi"):
                assert raw["serum_creatinine"] > 1.5 and auto_demo._num(raw["serum_creatinine"]) in item
            elif item.startswith("natrium rendah"):
                assert raw["serum_sodium"] < 135 and auto_demo._num(raw["serum_sodium"]) in item
            elif item.startswith("CPK tinggi"):
                assert raw["creatinine_phosphokinase"] > 1000
            elif item.startswith("trombosit rendah"):
                assert raw["platelets"] < 150000
            elif item.startswith("usia lanjut"):
                assert raw["age"] > 75
            else:
                name = {"anemia": "anaemia", "hipertensi": "high_blood_pressure", "diabetes": "diabetes",
                        "merokok": "smoking"}[item]
                assert raw[name] == 1, (n, item)
        assert len(case.highlights.split(", ")) <= 3
    # Nilai yang sengaja dirusak (salah satuan / mustahil) tidak disebut sebagai kondisi.
    for n in range(120):
        case = auto_demo.dataset_case(n, rows(), no_llm=False)
        if case.scenario == "mustahil":
            assert "fraksi ejeksi" not in case.highlights


def test_tanpa_llm_mengirim_langsung_ke_graph(monkeypatch):
    at, llm = open_page(monkeypatch, list(CLOSING_EXTRACTIONS))
    start_demo(at)
    advance_to_dataset(at)
    at.toggle(key="auto_no_llm").set_value(True).run()
    calls = llm.calls
    for n in range(3):
        case = auto(at)["current"]
        assert case.steps[0].direct and case.steps[0].raw == dataset_raw(n)
        send_step(at)
        user, entry = history(at)
        assert user["direct"] and entry["direct"] and entry["path"][0] == "penerima" and entry["path"][-1] == "laporan"
        assert entry["result"]["patient_id"] == f"DATA-{case.dataset_index:03d}"
        assert payload(at)["patient"]["id"] == entry["result"]["patient_id"]
        assert any("dikirim langsung ke sistem" in m.value for m in at.markdown)
        finish_animation(at)
    assert llm.calls == calls and auto(at)["stats"]["processed"] == 3


def test_error_429_menunggu_lalu_lanjut_tanpa_hitung_ganda(monkeypatch):
    items = CLOSING_EXTRACTIONS + [RateLimitError("429 Too Many Requests"), extraction(**dataset_raw(0))]
    at, llm = open_page(monkeypatch, items)
    start_demo(at)
    advance_to_dataset(at)
    case = auto(at)["current"]
    send_step(at)
    state = auto(at)
    assert state["current"] is case and state["phase"] == "typing" and state["attempt"] == 1
    assert state["hold_s"] == auto_demo.RATE_WAIT_S and "Menunggu batas Groq" in state["notice"]
    assert history(at) == [] and state["stats"]["processed"] == 0
    assert any("Menunggu batas Groq" in w.value for w in at.warning)
    send_step(at)                                        # setelah 60 detik di browser
    assert last_result(at) is not None and len(history(at)) == 2
    finish_animation(at)
    assert auto(at)["stats"]["processed"] == 1 and auto(at)["exited"][-1]["label"] == "P6"
    assert llm.items == []


def test_groq_gagal_dicoba_ulang_sekali_lalu_kasus_berikutnya(monkeypatch):
    at, _ = open_page(monkeypatch, [ValueError("rusak"), ValueError("rusak lagi"), extraction(**UJI_282)])
    start_demo(at)
    send_step(at)                                        # pasien 1 gagal dua kali
    state = auto(at)
    assert state["skipped"] == ["p1"] and state["current"].key == "p2" and "dilewati" in state["notice"]
    send_step(at)
    assert last_result(at)["supermen_path"].count("simulation") == 2


def test_jeda_menghentikan_chat_dan_denah_bersamaan(monkeypatch):
    at, _ = open_page(monkeypatch, EXAMPLE_EXTRACTIONS)
    start_demo(at)
    at.button(key="auto_pause").click().run()
    assert auto(at)["paused"] and payload(at)["demo"]["paused"] is True
    assert at.button(key="auto_pause").label == "Lanjutkan demo"
    signal(at, "sent", auto_demo.step_id(auto(at)))      # aba-aba saat jeda diabaikan
    assert history(at) == [] and auto(at)["phase"] == "typing"
    at.button(key="auto_pause").click().run()
    assert not auto(at)["paused"] and payload(at)["demo"]["paused"] is False
    send_step(at)
    assert history(at)[-1]["functions"] == ["chat_intake", "ask_missing"]


def test_kecepatan_demo_ke_denah_dan_pengetik(monkeypatch):
    at, _ = open_page(monkeypatch, EXAMPLE_EXTRACTIONS)
    start_demo(at)
    groups = [g for g in at.get("button_group") if g.key == "auto_speed"]
    assert len(groups) == 1
    groups[0].set_value("4×").run()
    assert auto(at)["speed"] == 4 and payload(at)["demo"]["speed"] == 4
    assert auto_demo.typer_data(at.session_state)["char_ms"] == round(38 / 4)


def test_stop_mengosongkan_chat_dan_menghentikan_demo(monkeypatch):
    at, _ = open_page(monkeypatch, EXAMPLE_EXTRACTIONS)
    start_demo(at)
    run_case(at)                                         # pasien 1 selesai: tetap di chat
    send_step(at)
    assert history(at) and "demo" in payload(at) and archive(at)["blocks"]
    thread = at.session_state["thread_id"]
    epoch = auto(at)["epoch"]
    assert at.button(key="auto_stop").label == "Stop"
    at.button(key="auto_stop").click().run()
    assert not at.exception, at.exception
    assert at.session_state[auto_demo.AUTO_KEY] is None
    assert history(at) == [] and at.session_state["thread_id"] != thread
    assert archive(at) is None and not [m for m in markdowns(at) if m.startswith("**Pasien ke-")]
    data = payload(at)
    assert data["mode"] == "single" and data["events"] == [] and "demo" not in data
    assert len(at.chat_input) == 1
    start_demo(at)
    assert auto(at)["epoch"] > epoch and auto(at)["case"] == 0


def test_demo_hanya_berhenti_saat_stop(monkeypatch):
    """Tanpa batas pasien: sesudah ratusan pasien (melewati 299, diacak ulang) demo tetap jalan."""
    state: dict = {}
    auto_demo.start(state, rows())
    auto = state[auto_demo.AUTO_KEY]
    outcome = {"category": "LOW", "probability": 0.1, "confidence": "TINGGI", "rounds": 0, "repairs": 0,
               "imputed": 0, "looped": False, "correct": None,
               "loops": {"repair": 0, "simulasi": 0, "revisi laporan": 0}}
    for n in range(320):
        while True:
            case, step = auto["current"], auto["step"]
            assert auto_demo.handle_signal(state, "sent", auto_demo.step_id(auto), rows()) is not None
            auto_demo.record_turn(state, {"id": f"e{n}-{step}", "path": ["x"]}, rows(), outcome=outcome)
            auto_demo.handle_signal(state, "done", f"e{n}-{step}", rows())
            if auto["current"] is not case:
                break
    assert auto["running"] and auto["case"] == 320 and len(auto["summaries"]) == auto_demo.SUMMARY_KEEP
    auto_demo.stop(state)
    assert state[auto_demo.AUTO_KEY] is None


def test_pasien_baru_mengosongkan_chat_mode_manual(monkeypatch):
    from tests.test_chat import P001_PART1, extraction as chat_extraction

    at, _ = open_page(monkeypatch, [chat_extraction(**P001_PART1)])
    at.chat_input[0].set_value("Pasien laki-laki 65 tahun ...").run()
    assert history(at)
    at.session_state[ARCHIVE] = {"blocks": [{"header": "Pasien ke-1", "entries": []}], "hidden": 0}
    thread = at.session_state["thread_id"]
    at.button(key="new_patient").click().run()
    assert not at.exception, at.exception
    assert history(at) == [] and archive(at) is None and at.session_state["thread_id"] != thread
