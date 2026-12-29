"""Uji halaman Streamlit app.py dengan AppTest dan LLM palsu. Tidak memanggil Groq."""
import re
from pathlib import Path

import groq
import httpx
import pytest
from streamlit.testing.v1 import AppTest

import chat_graph
from chat_graph import DISCLAIMER, format_probability
from graph import build_graph
from main import P001, run_case
from nodes import cleaning
from flow_diagram import FADED
from tests.test_chat import P001_PART1, P001_PART2, P001_RAW, FakeLLM, extraction
from tests.test_flow import node_fills

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
needs_model = pytest.mark.skipif(
    not cleaning.MODEL_PATH.exists(), reason="Model belum dilatih (train_model.py)."
)


@pytest.fixture
def fake_llm(monkeypatch):
    """Pasang LLM palsu: build_chat_graph memanggil chat_graph.make_llm saat pertama dipakai."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_palsu_untuk_tes")

    def install(*extractions, replies=None):
        llm = FakeLLM(extractions, replies)
        monkeypatch.setattr(chat_graph, "make_llm", lambda: llm)
        return llm

    return install


def start() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def send(at: AppTest, text: str) -> AppTest:
    at.chat_input[0].set_value(text).run()
    assert not at.exception, at.exception
    return at


def map_done(at: AppTest) -> AppTest:
    """Denah: pasien sampai Pintu Keluar (trigger "done" komponen pesan antaragen di browser)."""
    held = at.session_state["konsul_hold"]
    assert held, "kartu hasil seharusnya masih ditahan"
    at.session_state["konsul_hold"] = None
    at.run()
    assert not at.exception, at.exception
    return at


# Baris data pasien di atas chat (pengganti sidebar): label tombol -> kunci.
PATIENT_ROW_KEYS = {"Pasien baru": "new_patient", "Lihat alur sistem": "see_flow"}


def patient_button(at: AppTest, label: str):
    return at.button(key=PATIENT_ROW_KEYS[label])


def starter(at: AppTest, key: str):
    return at.button(key=f"starter_{key}")


def assistant_text(at: AppTest) -> str:
    last = [m for m in at.chat_message if m.name == "assistant"][-1]
    return "\n".join(md.value for md in last.markdown)


def markdown_with(at: AppTest, marker: str) -> list[str]:
    return [m.value for m in at.markdown if marker in m.value]


def patient_counter(at: AppTest) -> str:
    count = markdown_with(at, "sm-count")[0]
    return re.search(r"<span>(\d+ dari 11 terisi)</span>", count).group(1)


# ---------- halaman tampil ----------

@needs_model
def test_halaman_kosong_menampilkan_sambutan_dan_tiga_kartu(fake_llm):
    fake_llm()
    at = start()
    header = markdown_with(at, "sm-header")[0]
    assert "Supermen" in header and "bukan alat diagnosis" in header
    assert "AI" not in header  # identitas tanpa embel-embel "AI"
    assert markdown_with(at, "Selamat datang")  # sambutan, bukan halaman kosong
    titles = ["Cek risiko pasien", "Arti kategori risiko", "Data apa saja yang dibutuhkan?"]
    for key, title in zip(("cek", "kategori", "data"), titles):
        assert f"**{title}**" in starter(at, key).label
    assert len(at.chat_input) == 1
    assert at.chat_input[0].placeholder == "Tulis data pasien atau pertanyaan Anda"
    assert len(at.chat_message) == 0
    # Penafian tampil satu kali di bawah kotak ketik.
    assert [c.value for c in at.caption if DISCLAIMER in c.value] == [DISCLAIMER]
    # Baris data pasien di atas chat; sidebar tidak dipakai lagi.
    assert "<b>Data pasien</b>" in markdown_with(at, "sm-count")[0]
    assert patient_counter(at) == "0 dari 11 terisi"
    assert patient_button(at, "Pasien baru").label == "Pasien baru"
    assert patient_button(at, "Lihat alur sistem").help == "Lihat alur sistem"
    assert len(at.sidebar.button) == 0 and len(at.sidebar.markdown) == 0


# ---------- kirim pesan ----------

@needs_model
def test_kirim_pesan_memunculkan_balasan(fake_llm):
    fake_llm(extraction("pertanyaan_umum"), replies=["Ejection fraction adalah persen darah yang dipompa ..."])
    at = send(start(), "Apa arti ejection fraction?")
    roles = [m.name for m in at.chat_message]
    assert roles == ["user", "assistant"]
    assert at.chat_message[0].markdown[0].value == "Apa arti ejection fraction?"
    text = assistant_text(at)
    assert "Ejection fraction adalah persen darah" in text
    # Tidak mengulang penafian dan paragraf kemampuan di setiap balasan.
    assert DISCLAIMER not in text
    assert chat_graph.CAPABILITIES not in text
    assert not markdown_with(at, "Selamat datang")  # sambutan hilang setelah ada pesan
    path = markdown_with(at, "sm-path")[-1]
    assert ">chat_intake<" in path and ">general_answer<" in path
    assert len(at.metric) == 0  # pertanyaan umum tidak memunculkan kartu hasil


@needs_model
def test_kartu_contoh_mengirim_pesan(fake_llm):
    fake_llm(extraction("pertanyaan_umum"))
    at = start()
    starter(at, "kategori").click().run()
    assert not at.exception
    assert at.chat_message[0].markdown[0].value == "Apa beda kategori LOW, UNCERTAIN, HIGH, dan REVIEW?"
    assert at.chat_message[1].name == "assistant"


@needs_model
def test_pertanyaan_kemampuan_dijawab_dengan_daftar_data(fake_llm):
    fake_llm(extraction("pertanyaan_umum"), replies=["Berikut data yang dibutuhkan."])
    at = start()
    starter(at, "data").click().run()
    assert chat_graph.CAPABILITIES in assistant_text(at)
    assert DISCLAIMER not in assistant_text(at)


@needs_model
def test_p001_dua_pesan_menampilkan_kartu_hasil_dari_state(fake_llm):
    expected, _ = run_case(build_graph(), dict(P001))
    fake_llm(extraction(**P001_PART1), extraction(**P001_PART2))
    at = start()
    starter(at, "cek").click().run()
    assert len(at.metric) == 0  # masih menanyakan CPK dan trombosit
    assert patient_counter(at) == "9 dari 11 terisi"
    rows = markdown_with(at, "sm-rows")[0]
    assert "Laki-laki" in rows and "65 tahun" in rows and "1,9 mg/dL" in rows
    assert rows.count("sm-row empty") == 2  # CPK dan trombosit belum

    send(at, "CPK 582, trombosit 265 ribu.")
    # Kartu hasil dan balasan akhir menunggu pasien keluar dari denah.
    assert len(at.metric) == 0 and not markdown_with(at, "sm-pill")
    assert any("Menunggu pasien selesai di denah" in c.value for c in at.caption)
    map_done(at)
    assert not any("Menunggu pasien selesai di denah" in c.value for c in at.caption)
    assert len(at.metric) == 1
    assert at.metric[0].value == format_probability(expected["probability_rf"]) == "85.72%"
    pill = markdown_with(at, "sm-pill")[-1]
    assert "HIGH" in pill and "Risiko tinggi" in pill and "#C5352B" in pill
    bar = markdown_with(at, "sm-bar")[-1]
    assert "width:85.72%" in bar and "left:30%" in bar and "left:60%" in bar
    meta = markdown_with(at, "sm-meta")[-1]
    assert "CHAT-001" in meta and "<dd>0</dd>" in meta
    assert [e.label for e in at.expander] == ["Lihat laporan lengkap", "Lihat alur agen"]
    assert "SUPERMEN AI - LAPORAN PASIEN" in at.expander[0].code[0].value
    # Diagram kecil menyorot node yang benar-benar dilewati, termasuk di dalam sub-graph.
    spec = at.expander[1].get("graphviz_chart")[0].proto.spec
    assert re.search(r"sup_intake -> sup_cleaning \[[^\]]*penwidth=2.2", spec)
    assert not re.search(r"sup_intake -> sup_recommendation \[[^\]]*penwidth=2.2", spec)
    fills = node_fills(spec)
    for name in ("sup_intake", "sup_cleaning", "sup_classification", "sup_triage",
                 "sup_recommendation", "sup_report", "chat_chat_intake", "chat_chat_response"):
        assert fills[name] != FADED.fill, name
    for name in ("chat_general_answer", "chat_ask_missing"):
        assert fills[name] == FADED.fill, name
    text = assistant_text(at)
    assert "SUPERMEN AI - LAPORAN PASIEN" not in text  # jawaban utama ringkas
    assert DISCLAIMER not in text
    path = markdown_with(at, "sm-path")[-1]
    assert path.index(">chat_intake<") < path.index(">run_supermen<") < path.index(">chat_response<")
    assert path.index(">intake<") < path.index(">classification<") < path.index(">report<")
    # Hasil akhir: panel kosong lagi untuk pasien berikutnya.
    assert patient_counter(at) == "0 dari 11 terisi"
    assert any("CHAT-001 sudah diproses" in c.value for c in at.caption)


@needs_model
def test_review_menampilkan_kartu_abu_abu(fake_llm):
    fake_llm(extraction(**{**P001_RAW, "ejection_fraction": 150}))
    at = map_done(send(start(), "data P001 dengan EF 150%"))
    assert at.metric[0].value == "Tidak dihitung"
    pill = markdown_with(at, "sm-pill")[-1]
    assert "REVIEW" in pill and "#5F6B73" in pill
    assert not markdown_with(at, "sm-bar")  # tanpa probabilitas, tanpa bar
    fills = node_fills(at.expander[1].get("graphviz_chart")[0].proto.spec)
    for name in ("sup_intake", "sup_recommendation", "sup_report"):
        assert fills[name] != FADED.fill, name
    for name in ("sup_cleaning", "sup_classification", "sup_triage"):
        assert fills[name] == FADED.fill, name
    assert "Cukup kirim nilai yang diperbaiki saja" in assistant_text(at)
    assert patient_counter(at) == "11 dari 11 terisi"  # data disimpan untuk diperbaiki


# ---------- pasien baru ----------

@needs_model
def test_pasien_baru_mengosongkan_percakapan(fake_llm):
    llm = fake_llm(extraction(**P001_PART1), extraction(age=50))
    at = send(start(), "Pasien laki-laki 65 tahun ...")
    assert len(at.chat_message) == 2
    assert patient_counter(at) == "9 dari 11 terisi"
    old_thread = at.session_state.thread_id

    patient_button(at, "Pasien baru").click().run()
    assert not at.exception
    assert len(at.chat_message) == 0
    assert at.session_state.thread_id != old_thread
    assert patient_counter(at) == "0 dari 11 terisi"
    assert markdown_with(at, "Selamat datang")

    send(at, "umur 50")  # thread baru: data pasien lama tidak terbawa
    assert "1 dari 11 data sudah tercatat" in assistant_text(at)
    assert patient_counter(at) == "1 dari 11 terisi"
    assert len(llm.extract_inputs) == 2


# ---------- error ramah ----------

def test_tanpa_groq_api_key_pesan_ramah(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = start()
    assert "GROQ_API_KEY belum diatur" in at.error[0].value
    assert len(at.chat_input) == 0


@needs_model
def test_key_ditolak_pesan_ramah_bukan_traceback(fake_llm):
    llm = fake_llm()
    response = httpx.Response(401, request=httpx.Request("POST", "https://api.groq.com"))

    def rejected(messages):
        raise groq.AuthenticationError("Invalid API Key", response=response, body=None)

    llm.with_structured_output = lambda schema, **kw: type("R", (), {"invoke": staticmethod(rejected)})()
    at = send(start(), "Halo")
    assert not at.exception
    assert "GROQ_API_KEY ditolak Groq (401)" in at.error[0].value


def test_model_belum_ada_minta_train_model(fake_llm, monkeypatch, tmp_path):
    fake_llm()
    monkeypatch.setattr(cleaning, "MODEL_PATH", tmp_path / "tidak_ada.joblib")
    at = start()
    assert "train_model.py" in at.error[0].value
    assert len(at.chat_input) == 0


# ---------- halaman Alur Sistem ----------

ALUR = "app_pages/alur_sistem.py"


def open_alur(at: AppTest) -> AppTest:
    at.switch_page(ALUR).run()
    assert not at.exception, at.exception
    return at


def page_text(at: AppTest) -> str:
    return "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption])


def test_alur_sistem_diagram_tabel_dan_kesesuaian():
    at = open_alur(start())
    dot = at.get("graphviz_chart")[0].proto.spec
    # 17 node: 6 chatbot (run_supermen = kotak sub-graph) + 11 node inti graph supermen versi loop.
    for name in ("chat_intake", "general_answer", "out_of_scope", "ask_missing", "chat_response"):
        assert f"chat_{name} [" in dot
    assert "cluster_run_supermen" in dot and "graph supermen (11 node)" in dot
    for name in ("intake", "repair", "cleaning", "classification", "triage", "evaluator", "simulation",
                 "recommendation", "report", "reviewer", "safe_report"):
        assert f"sup_{name} [" in dot, name
    for src, dst, label in (("repair", "intake", "perbaikan data"), ("simulation", "triage", "uji ulang"),
                            ("reviewer", "report", "revisi laporan")):
        assert re.search(rf'sup_{src} -> sup_{dst} \[label=" {label} ", style="dashed", color="#D9822B"', dot)
    for label in ("valid", "tidak valid", "perlu repair", "yakin", "perlu simulasi", "lolos", "gagal"):
        assert f'label=" {label} "' in dot, label
    legend = markdown_with(at, "sm-legend")[0]
    for agent in ("Agen Prediksi", "Agen Perbaikan Data", "Agen Evaluator", "Agen Simulasi", "Agen Peninjau",
                  "Agen Laporan Aman", "loop umpan balik"):
        assert agent in legend
    table = at.table[0].value
    assert len(table) == 17
    assert list(table.columns) == ["Node", "Graph", "Agen", "Tugas", "Membaca", "Menulis", "Loop", "Pemilik"]
    assert set(table["Pemilik"]) == {"Adithya", "Niken", "Devina"}
    assert {"out_of_scope", "repair", "simulation", "safe_report"} <= set(table["Node"])
    text = page_text(at)
    for phrase in ("LangGraph dan LangChain", "Minimal 3 agen", "17 node", "11 node inti", "6 node chatbot",
                   "Random Forest", "Satu agen satu tugas", "3 loop umpan balik", "maks 1x", "maks 2x",
                   "recursion_limit` 30", "LangSmith Studio", "simulasi rumah", "Simile", "DEATH_EVENT",
                   "60 pasien data uji", "299 pasien", "Dataset UCI"):
        assert phrase in text, phrase
    for old in ("enam agen", "graph supermen 6 node", "supermen (6 node)", "5 peran", "6 node sebagai"):
        assert old not in text, old
    assert any(s.value == "Kesesuaian dengan instruksi tugas besar" for s in at.subheader)


def scenario_nodes(at: AppTest, label: str) -> list[str]:
    """Pilih skenario lalu tekan Berikutnya sampai habis; kembalikan node tiap langkah."""
    at.segmented_control(key="flow_scenario").set_value(label).run()
    assert not at.exception, at.exception
    assert at.button(key="step_prev").disabled
    nodes = []
    while True:
        card = markdown_with(at, "sm-step-title")[0]
        nodes.append(re.search(r'sm-step-title">([a-z_]+)<', card).group(1))
        if at.button(key="step_next").disabled:
            return nodes
        at.button(key="step_next").click().run()


@needs_model
def test_alur_sistem_langkah_demi_langkah_empat_skenario():
    import world_trace
    from graph import graph

    at = open_alur(start())
    at.segmented_control(key="flow_mode").set_value("Langkah demi langkah").run()
    assert list(at.segmented_control(key="flow_scenario").options) == [
        "a. P001 lengkap", "b. Dekat ambang UJI-282", "c. EF 0,2 (repair)", "d. EF 150 (REVIEW)"]

    a = scenario_nodes(at, "a. P001 lengkap")
    assert a == ["intake", "cleaning", "classification", "triage", "evaluator", "recommendation", "report",
                 "reviewer"]
    assert any("HIGH 85.72%" in c.value and "keyakinan TINGGI" in c.value for c in at.caption)

    b = scenario_nodes(at, "b. Dekat ambang UJI-282")
    case = world_trace.example_cases()["Pasien dekat ambang (data uji indeks 282)"]
    expected = world_trace.trace_patient(graph, {"patient_id": case["patient_id"], "raw_input": case["raw_input"]})
    assert b == expected["path"] and b.count("simulation") == 2           # dihitung dari graph asli
    # Mundur ke simulasi putaran 2: node aktif disorot, pesan antaragen berlabel putaran 2.
    second = [i for i, n in enumerate(b) if n == "simulation"][1]
    at.session_state["flow_step"] = second
    at.run()
    card = markdown_with(at, "sm-step-title")[0]
    assert ">simulation<" in card and "↺ putaran 2" in card and "putaran 2" in card.split("sm-step-title")[0]
    dot = at.get("graphviz_chart")[0].proto.spec
    assert re.search(r"^\s*sup_simulation \[.*penwidth=4.0", dot, re.M)
    assert re.search(r'sup_simulation -> sup_triage \[[^\]]*penwidth=2.6', dot)   # loop disorot

    c = scenario_nodes(at, "c. EF 0,2 (repair)")
    assert c[:3] == ["intake", "repair", "intake"] and "classification" in c
    at.session_state["flow_step"] = 1                                     # langkah repair
    at.run()
    card = markdown_with(at, "sm-step-title")[0]
    assert ">repair<" in card and "repair_log" in card and "Agen Perbaikan Data" in card

    d = scenario_nodes(at, "d. EF 150 (REVIEW)")
    assert "classification" not in d and d[:2] == ["intake", "recommendation"]
    assert any("hasil REVIEW" in cap.value for cap in at.caption)


@needs_model
def test_tombol_lihat_alur_sistem_membuka_halaman(fake_llm):
    fake_llm()
    at = start()
    patient_button(at, "Lihat alur sistem").click().run()
    assert not at.exception
    assert any(s.value == "Alur sistem multi-agen" for s in at.subheader)


# ---------- pertanyaan di luar cakupan ----------

@needs_model
@pytest.mark.parametrize("question", ["Siapa presiden Indonesia", "Makan apa hari ini"])
def test_pertanyaan_di_luar_cakupan_ditolak_di_web(fake_llm, question):
    llm = fake_llm(extraction("pertanyaan_umum", "di_luar_cakupan"))
    at = send(start(), question)
    last = [m for m in at.chat_message if m.name == "assistant"][-1]
    assert last.markdown[0].value == chat_graph.OUT_OF_SCOPE_MESSAGE
    assert llm.reply_inputs == []  # out_of_scope tidak memanggil LLM
    path = markdown_with(at, "sm-path")[-1]
    assert ">out_of_scope<" in path and ">general_answer<" not in path
    assert len(at.metric) == 0
    # Teks menyebut "Cek risiko pasien": tombolnya tersedia di bawah balasan.
    oos = [b for b in at.button if b.key and b.key.startswith("oos_")]
    assert [b.label for b in oos] == ["Cek risiko pasien"]
    llm.extractions.append(extraction(**P001_PART1))
    oos[0].click().run()
    assert not at.exception
    assert patient_counter(at) == "9 dari 11 terisi"
