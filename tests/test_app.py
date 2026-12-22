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
    at = send(start(), "data P001 dengan EF 150%")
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


def test_alur_sistem_diagram_tabel_dan_kesesuaian():
    at = open_alur(start())
    dot = at.get("graphviz_chart")[0].proto.spec
    for name in ("chat_intake", "general_answer", "out_of_scope", "ask_missing", "chat_response"):
        assert f"chat_{name} [" in dot
    for name in ("intake", "cleaning", "classification", "triage", "recommendation", "report"):
        assert f"sup_{name} [" in dot
    assert "cluster_run_supermen" in dot
    assert markdown_with(at, "sm-legend") and "Agen Prediksi" in markdown_with(at, "sm-legend")[0]
    table = at.table[0].value
    assert len(table) == 12
    assert "out_of_scope" in list(table["Node"])
    assert list(table.columns) == ["Node", "Graph", "Agen", "Tugas", "Membaca", "Menulis"]
    fit = "\n".join(m.value for m in at.markdown)
    for phrase in ("LangGraph dan LangChain", "Minimal 3 agen", "Random Forest", "Satu agen satu tugas",
                   "Dataset UCI"):
        assert phrase in fit
    assert any(s.value == "Kesesuaian dengan instruksi tugas besar" for s in at.subheader)


@needs_model
def test_alur_sistem_langkah_demi_langkah_p001():
    at = open_alur(start())
    at.segmented_control(key="flow_mode").set_value("Langkah demi langkah").run()
    assert at.button(key="step_prev").disabled
    card = markdown_with(at, "sm-step-title")[0]
    assert ">chat_intake<" in card and "Pesan 1" in card

    nodes = []
    for _ in range(11):
        card = markdown_with(at, "sm-step-title")[0]
        nodes.append(re.search(r'sm-step-title">([a-z_]+)<', card).group(1))
        if not at.button(key="step_next").disabled:
            at.button(key="step_next").click().run()
    assert nodes == ["chat_intake", "ask_missing", "chat_intake", "run_supermen", "intake", "cleaning",
                     "classification", "triage", "recommendation", "report", "chat_response"]
    assert at.button(key="step_next").disabled  # langkah terakhir
    dot = at.get("graphviz_chart")[0].proto.spec
    assert re.search(r"^\s*chat_chat_response \[.*penwidth=4.0", dot, re.M)

    at.button(key="step_prev").click().run()  # mundur ke report
    assert ">report<" in markdown_with(at, "sm-step-title")[0]
    # Angka di penjelasan berasal dari menjalankan graph asli untuk P001.
    at.session_state.flow_step = 6
    at.run()
    assert "85.72%" in markdown_with(at, "sm-step-title")[0]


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
