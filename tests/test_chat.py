"""Uji percakapan di graph 6 agen (Agen Penerima + Agen Laporan) dengan LLM palsu.
Tidak memanggil API Groq."""
import json
import uuid
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

import chat_graph
import graph as graph_module
from chat_graph import (
    DISCLAIMER,
    FRIENDLY_NAMES,
    CAPABILITIES,
    OUT_OF_SCOPE_MESSAGE,
    SYSTEM_FACTS,
    PatientExtraction,
    asks_capabilities,
    build_chat_graph,
    format_probability,
    merge_extraction,
    missing_fields,
    route_after_chat_intake,
)
from graph import build_graph
from main import P001, run_case
from schema import FEATURES, MAX_MISSING

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "rf_bundle.joblib"

P001_RAW = P001["raw_input"]
# Pesan 1 skenario demo: semua atribut P001 kecuali CPK dan trombosit.
P001_PART1 = {k: v for k, v in P001_RAW.items() if k not in ("creatinine_phosphokinase", "platelets")}
P001_PART2 = {"creatinine_phosphokinase": 582, "platelets": 265000}


def extraction(kind="data_pasien", topic=None, **values):
    """PatientExtraction dengan atribut yang tidak disebut bernilai None.

    Pertanyaan tanpa topic dianggap "tentang_sistem" (dijawab general_answer).
    """
    if kind == "pertanyaan_umum" and topic is None:
        topic = "tentang_sistem"
    return PatientExtraction(
        jenis_pesan=kind, topik_pertanyaan=topic, **{name: values.get(name) for name in FEATURES}
    )


class FakeStructured:
    def __init__(self, llm):
        self.llm = llm

    def invoke(self, messages):
        self.llm.extract_inputs.append(messages)
        return self.llm.extractions.pop(0)


class FakeLLM:
    """Pengganti ChatGroq: ekstraksi dan balasan diatur oleh tes."""

    def __init__(self, extractions, replies=None):
        self.extractions = list(extractions)
        self.replies = list(replies or [])
        self.extract_inputs = []
        self.reply_inputs = []
        self.structured_kwargs = None

    def with_structured_output(self, schema, **kwargs):
        assert schema is PatientExtraction
        self.structured_kwargs = kwargs
        return FakeStructured(self)

    def invoke(self, messages):
        self.reply_inputs.append(messages)
        text = self.replies.pop(0) if self.replies else "Penjelasan singkat dari LLM palsu."
        return AIMessage(text)


class FakeSupermen:
    """Fungsi node pengganti (intake, cleaning, ...) yang mencatat input pasien dan
    mengembalikan hasil tetap. Kategori dihitung triage asli dari probabilitasnya."""

    def __init__(self, probability=0.857161034, category="HIGH"):
        self.probability = probability
        self.category = category
        self.inputs = []

    def nodes(self):
        def intake(state):
            self.inputs.append({"patient_id": state["patient_id"], "raw_input": dict(state["raw_input"])})
            return {"is_valid": True, "validation_notes": ["Data pasien lolos validasi."], "repair_hints": []}

        return {
            "intake": intake,
            "cleaning": lambda state: {"cleaned_input": {}, "imputed_fields": []},
            "classification": lambda state: {"probability_rf": self.probability},
            "evaluator": lambda state: {"evaluation": {"margin": 0.2, "vote_fraction": None, "se": None,
                                                       "imputed_key": [], "needs_simulation": False,
                                                       "converged": True, "reasons": []},
                                        "confidence": "TINGGI"},
            "recommendation": lambda state: {"recommendation": "Rekomendasi palsu."},
            "report": lambda state: {"report": "LAPORAN PALSU"},
            "reviewer": lambda state: {"review_passed": True, "review_notes": [], "final_status": "SELESAI"},
        }


CHAT_FUNCTIONS = ("chat_intake", "general_answer", "out_of_scope", "ask_missing", "chat_response")


class Chat:
    """Percakapan multi-pesan dalam satu thread (seperti tab Chat Studio).

    path: agen yang dilewati giliran terakhir. functions: fungsi lama yang dipanggil.
    route: fungsi chat dengan "run_supermen" sebagai pengganti fungsi pasien (rute lama).
    """

    def __init__(self, llm, supermen=None, include_notices=True):
        self.graph = build_chat_graph(
            llm=llm, nodes=supermen.nodes() if supermen else None, checkpointer=InMemorySaver(),
            include_notices=include_notices,
        )
        self.config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        self.path = []
        self.functions = []

    def send(self, text):
        self.path, self.functions = [], []
        for update in self.graph.stream(
            {"messages": [{"role": "user", "content": text}]}, self.config, stream_mode="updates"
        ):
            self.path.extend(update)
            for change in update.values():
                for message in (change or {}).get("agent_messages") or []:
                    self.functions += [part["function"] for part in message["parts"]]
        return self.graph.get_state(self.config).values

    @property
    def route(self):
        out = []
        for name in self.functions:
            if name in CHAT_FUNCTIONS:
                out.append(name)
            elif not out or out[-1] != "run_supermen":
                out.append("run_supermen")
        return out

    @staticmethod
    def answer(state):
        return state["messages"][-1].text


# ---------- routing keempat cabang ----------

def test_route_pertanyaan_umum_ke_general_answer():
    state = {"message_kind": "pertanyaan_umum", "question_topic": "tentang_sistem",
             "collected_input": dict(P001_RAW)}
    assert route_after_chat_intake(state) == "general_answer"


@pytest.mark.parametrize("topic", ["di_luar_cakupan", None])
def test_route_di_luar_cakupan_ke_out_of_scope(topic):
    state = {"message_kind": "pertanyaan_umum", "question_topic": topic, "collected_input": dict(P001_RAW)}
    assert route_after_chat_intake(state) == "out_of_scope"


def test_route_data_kurang_ke_ask_missing():
    collected = {k: P001_RAW[k] for k in list(FEATURES)[: len(FEATURES) - MAX_MISSING - 1]}
    assert len(missing_fields(collected)) > MAX_MISSING
    state = {"message_kind": "data_pasien", "collected_input": collected, "missing_asked": True}
    assert route_after_chat_intake(state) == "ask_missing"


def test_route_data_lengkap_ke_run_supermen():
    state = {"message_kind": "data_pasien", "collected_input": dict(P001_RAW)}
    assert route_after_chat_intake(state) == "run_supermen"


def test_route_kosong_sedikit_ditanya_sekali_lalu_diimputasi():
    state = {"message_kind": "data_pasien", "collected_input": dict(P001_PART1)}
    assert route_after_chat_intake(state) == "ask_missing"
    assert route_after_chat_intake({**state, "missing_asked": True}) == "run_supermen"


def test_tiga_cabang_lewat_graph():
    llm = FakeLLM([
        extraction("pertanyaan_umum"),
        extraction(**P001_PART1),
        extraction(**P001_PART2),
    ])
    chat = Chat(llm, FakeSupermen())
    chat.send("Apa arti ejection fraction?")
    assert chat.route == ["chat_intake", "general_answer"] and chat.path == ["penerima"]
    chat.send("Pasien laki-laki 65 tahun ...")
    assert chat.route == ["chat_intake", "ask_missing"]
    chat.send("CPK 582, trombosit 265 ribu.")
    assert chat.route == ["chat_intake", "run_supermen", "chat_response"]
    assert chat.path == ["penerima", "data", "prediksi", "triase", "evaluasi", "laporan"]
    assert chat.functions == ["chat_intake", "intake", "cleaning", "classification", "triage", "evaluator",
                              "recommendation", "report", "reviewer", "chat_response"]


def test_ekstraksi_memakai_structured_output_strict():
    llm = FakeLLM([extraction("pertanyaan_umum")])
    Chat(llm).send("Halo")
    assert llm.structured_kwargs == {"method": "json_schema", "strict": True}


# ---------- penggabungan atribut lintas pesan ----------

def test_merge_nilai_baru_menimpa_nilai_lama():
    merged = merge_extraction({"age": 60, "sex": 0}, extraction(age=65, smoking=0))
    assert merged == {"age": 65, "sex": 0, "smoking": 0}


def test_atribut_dari_dua_pesan_digabung():
    supermen = FakeSupermen()
    llm = FakeLLM([extraction(**P001_PART1), extraction(**P001_PART2)])
    chat = Chat(llm, supermen)

    state = chat.send("Pasien laki-laki 65 tahun, anemia, ...")
    assert state["collected_input"] == P001_PART1
    answer = Chat.answer(state)
    assert FRIENDLY_NAMES["creatinine_phosphokinase"] in answer
    assert FRIENDLY_NAMES["platelets"] in answer
    assert "creatinine_phosphokinase" not in answer  # bahasa awam, bukan nama kolom

    chat.send("CPK 582, trombosit 265 ribu.")
    assert supermen.inputs == [{"patient_id": "CHAT-001", "raw_input": dict(P001_RAW)}]


def test_pesan_kedua_menyertakan_pertanyaan_sebelumnya_sebagai_konteks():
    llm = FakeLLM([extraction(**P001_PART1), extraction(**P001_PART2)])
    chat = Chat(llm, FakeSupermen())
    chat.send("Pasien laki-laki 65 tahun ...")
    chat.send("582 dan 265 ribu")
    prompt = llm.extract_inputs[1][-1].content
    assert "PESAN ASISTEN SEBELUMNYA" in prompt and "582 dan 265 ribu" in prompt


def test_atribut_kosong_dikirim_none_ke_subgraph_setelah_ditanya():
    supermen = FakeSupermen()
    llm = FakeLLM([extraction(**P001_PART1), extraction()])
    chat = Chat(llm, supermen)
    chat.send("Pasien laki-laki 65 tahun ...")
    chat.send("CPK dan trombosit tidak tersedia.")
    raw = supermen.inputs[0]["raw_input"]
    assert tuple(raw) == FEATURES
    assert raw["creatinine_phosphokinase"] is None and raw["platelets"] is None


# ---------- angka di jawaban berasal dari state ----------

def test_angka_jawaban_sama_dengan_probability_rf_subgraph():
    supermen = FakeSupermen(probability=0.857161034, category="HIGH")
    llm = FakeLLM([extraction(**P001_RAW)], replies=["Hasil ini perlu ditinjau tenaga kesehatan."])
    state = Chat(llm, supermen).send("data lengkap")
    answer = Chat.answer(state)
    assert state["probability_rf"] == 0.857161034
    assert f"Probabilitas model Random Forest: {format_probability(0.857161034)}" in answer
    assert "85.72%" in answer
    assert "Kategori risiko: HIGH" in answer
    assert "LAPORAN PALSU" in answer and DISCLAIMER in answer
    # LLM tidak menerima angka probabilitas, sehingga tidak bisa mengarangnya.
    assert "0.857" not in llm.reply_inputs[0][-1].content
    assert "85" not in llm.reply_inputs[0][-1].content


def test_kalimat_llm_berangka_dibuang():
    supermen = FakeSupermen(probability=0.2, category="LOW")
    llm = FakeLLM([extraction(**P001_RAW)], replies=["Risikonya sekitar 90% menurut saya."])
    answer = Chat.answer(Chat(llm, supermen).send("data lengkap"))
    assert "90%" not in answer
    assert "Rekomendasi palsu." in answer  # diganti rekomendasi dari node Devina
    assert "20.00%" in answer


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Model belum dilatih (train_model.py).")
def test_p001_lewat_chat_sama_dengan_main_py():
    expected, _ = run_case(build_graph(), dict(P001))
    llm = FakeLLM([extraction(**P001_PART1), extraction(**P001_PART2)])
    chat = Chat(llm)  # sub-graph asli: build_graph() dengan Random Forest
    chat.send("Pasien laki-laki 65 tahun ...")
    state = chat.send("CPK 582, trombosit 265 ribu.")
    assert state["probability_rf"] == expected["probability_rf"]
    assert state["risk_category"] == expected["risk_category"] == "HIGH"
    assert format_probability(expected["probability_rf"]) in Chat.answer(state)


# ---------- data tidak valid ----------

def test_data_tidak_valid_berakhir_review_dengan_penjelasan():
    invalid = {**P001_RAW, "ejection_fraction": 150}  # di luar rentang intake 10-80
    llm = FakeLLM([extraction(**invalid)], replies=["Mohon periksa kembali data yang ditandai."])
    state = Chat(llm).send("data dengan EF 150")  # sub-graph asli; intake Devina menolak
    answer = Chat.answer(state)
    assert state["risk_category"] == "REVIEW"
    assert state["probability_rf"] is None
    assert "REVIEW" in answer
    assert FRIENDLY_NAMES["ejection_fraction"] in answer
    assert "rentang 10-80" in answer
    assert "Probabilitas model Random Forest:" not in answer  # tidak ada angka palsu
    assert "Cukup kirim nilai yang diperbaiki saja" in answer
    assert DISCLAIMER in answer
    # REVIEW bukan hasil akhir: data lama disimpan untuk diperbaiki.
    assert state["collected_input"] == invalid
    assert state.get("patient_count", 0) == 0


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Model belum dilatih (train_model.py).")
def test_review_lalu_perbaikan_satu_nilai_diproses_ulang():
    expected, _ = run_case(build_graph(), dict(P001))
    invalid = {**P001_RAW, "ejection_fraction": 150}
    llm = FakeLLM([extraction(**invalid), extraction(ejection_fraction=20)])
    chat = Chat(llm)  # sub-graph asli

    review = chat.send("data P001 tetapi EF 150%")
    assert review["risk_category"] == "REVIEW"

    state = chat.send("EF-nya 20%")  # hanya satu nilai, tanpa mengirim ulang data lain
    assert chat.route == ["chat_intake", "run_supermen", "chat_response"]
    assert state["patient_id"] == review["patient_id"] == "CHAT-001"
    assert state["risk_category"] == "HIGH"
    assert state["probability_rf"] == expected["probability_rf"]
    assert format_probability(expected["probability_rf"]) in Chat.answer(state)
    assert state["collected_input"] == {}  # hasil akhir: mulai dari awal lagi
    assert state["patient_count"] == 1


# ---------- reset setelah jawaban akhir ----------

def test_collected_input_kosong_setelah_jawaban_akhir():
    llm = FakeLLM([extraction(**P001_RAW), extraction(age=50)])
    chat = Chat(llm, FakeSupermen())
    state = chat.send("data lengkap")
    assert state["collected_input"] == {}
    assert state["missing_asked"] is False
    assert state["patient_count"] == 1

    state = chat.send("pasien baru umur 50")
    assert chat.route == ["chat_intake", "ask_missing"]
    assert state["collected_input"] == {"age": 50}


def test_pasien_kedua_mendapat_id_baru():
    supermen = FakeSupermen()
    llm = FakeLLM([extraction(**P001_RAW), extraction(**P001_RAW)])
    chat = Chat(llm, supermen)
    chat.send("pasien 1")
    chat.send("pasien 2")
    assert [s["patient_id"] for s in supermen.inputs] == ["CHAT-001", "CHAT-002"]


# ---------- pertanyaan umum ----------

def test_general_answer_selalu_dengan_penafian():
    llm = FakeLLM([extraction("pertanyaan_umum")], replies=["Ejection fraction adalah persen darah yang dipompa ..."])
    answer = Chat.answer(Chat(llm).send("Apa arti ejection fraction?"))
    assert answer.startswith("Ejection fraction adalah persen darah")
    assert "Random Forest" in answer
    assert DISCLAIMER in answer


def test_pertanyaan_umum_tidak_menghapus_data_yang_sudah_dikumpulkan():
    llm = FakeLLM([extraction(**P001_PART1), extraction("pertanyaan_umum")])
    chat = Chat(llm, FakeSupermen())
    chat.send("Pasien laki-laki 65 tahun ...")
    state = chat.send("Apa itu CPK?")
    assert state["collected_input"] == P001_PART1
    assert "9 dari 11" in Chat.answer(state)


# ---------- mode halaman web (include_notices=False) ----------

@pytest.mark.parametrize("text, expected", [
    ("Apa arti ejection fraction?", False),
    ("Halo", False),
    ("Data apa saja yang dibutuhkan?", True),
    ("Kamu bisa apa?", True),
    ("Apa yang bisa kamu lakukan?", True),
])
def test_deteksi_pertanyaan_kemampuan(text, expected):
    assert asks_capabilities(text) is expected


def test_web_jawaban_umum_tanpa_penafian_dan_kemampuan():
    llm = FakeLLM([extraction("pertanyaan_umum")], replies=["Ejection fraction adalah persen darah yang dipompa ..."])
    answer = Chat.answer(Chat(llm, include_notices=False).send("Apa arti ejection fraction?"))
    assert answer == "Ejection fraction adalah persen darah yang dipompa ..."


def test_web_kemampuan_hanya_jika_ditanya():
    llm = FakeLLM([extraction("pertanyaan_umum")], replies=["Ini datanya."])
    answer = Chat.answer(Chat(llm, include_notices=False).send("Data apa saja yang dibutuhkan?"))
    assert CAPABILITIES in answer and DISCLAIMER not in answer


def test_web_ask_missing_tanpa_penafian():
    llm = FakeLLM([extraction(**P001_PART1)])
    chat = Chat(llm, FakeSupermen(), include_notices=False)
    answer = Chat.answer(chat.send("Pasien laki-laki 65 tahun ..."))
    assert chat.route == ["chat_intake", "ask_missing"]
    assert "9 dari 11 data sudah tercatat" in answer
    assert DISCLAIMER not in answer


def test_web_hasil_sama_dengan_mode_cli_tanpa_pengulangan():
    """Angka dan kategori di state identik; hanya teks balasan yang lebih ringkas."""
    states = {}
    for notices in (True, False):
        llm = FakeLLM([extraction(**P001_RAW)], replies=["Hasil ini perlu ditinjau tenaga kesehatan."])
        states[notices] = Chat(llm, FakeSupermen(), include_notices=notices).send("data lengkap")
    cli, web = states[True], states[False]
    for key in ("patient_id", "probability_rf", "risk_category", "imputed_fields", "report"):
        assert web[key] == cli[key]
    assert web["probability_rf"] == 0.857161034
    answer = Chat.answer(web)
    assert DISCLAIMER not in answer
    assert "85.72%" not in answer  # angka tampil di kartu hasil, dibaca dari state
    assert answer.startswith("Hasil ini perlu ditinjau tenaga kesehatan.")
    assert "Laporan lengkap:\nLAPORAN PALSU" in answer
    assert DISCLAIMER in Chat.answer(cli)  # CLI dan Studio tetap dengan penafian


def test_web_review_tanpa_penafian_tetap_menyimpan_data():
    invalid = {**P001_RAW, "ejection_fraction": 150}
    llm = FakeLLM([extraction(**invalid)])
    state = Chat(llm, include_notices=False).send("data dengan EF 150")  # sub-graph asli
    answer = Chat.answer(state)
    assert state["risk_category"] == "REVIEW"
    assert "Cukup kirim nilai yang diperbaiki saja" in answer
    assert DISCLAIMER not in answer
    assert "bukan alat diagnosis" in state["report"]  # penafian tetap di laporan lengkap
    assert state["collected_input"] == invalid


# ---------- batas cakupan ----------

@pytest.mark.parametrize("question", ["Siapa presiden Indonesia", "Makan apa hari ini"])
def test_di_luar_cakupan_ke_out_of_scope_dengan_teks_tetap(question):
    llm = FakeLLM([extraction("pertanyaan_umum", "di_luar_cakupan")])
    chat = Chat(llm, FakeSupermen(), include_notices=False)
    state = chat.send(question)
    assert chat.route == ["chat_intake", "out_of_scope"]
    assert Chat.answer(state) == OUT_OF_SCOPE_MESSAGE
    assert llm.reply_inputs == []  # tidak ada panggilan LLM untuk menjawab


def test_out_of_scope_di_cli_tetap_dengan_penafian():
    llm = FakeLLM([extraction("pertanyaan_umum", "di_luar_cakupan")])
    answer = Chat.answer(Chat(llm, FakeSupermen()).send("Siapa presiden Indonesia"))
    assert answer == OUT_OF_SCOPE_MESSAGE + "\n\n" + DISCLAIMER


@pytest.mark.parametrize("question", ["Apa arti ejection fraction", "Apa beda kategori HIGH dan UNCERTAIN"])
def test_tentang_sistem_ke_general_answer_dengan_fakta_supermen(question):
    llm = FakeLLM([extraction("pertanyaan_umum", "tentang_sistem")], replies=["Penjelasan dari fakta."])
    chat = Chat(llm, FakeSupermen(), include_notices=False)
    answer = Chat.answer(chat.send(question))
    assert chat.route == ["chat_intake", "general_answer"]
    assert answer.startswith("Penjelasan dari fakta.")
    system_prompt = llm.reply_inputs[0][0].content
    assert SYSTEM_FACTS in system_prompt
    assert "HANYA berdasarkan FAKTA SUPERMEN" in system_prompt
    assert "30%" in SYSTEM_FACTS and "60%" in SYSTEM_FACTS and "UCI" in SYSTEM_FACTS


def test_topik_kosong_dianggap_di_luar_cakupan():
    """Jika ragu (LLM tidak mengisi topik), pilih di luar cakupan."""
    unsure = PatientExtraction(
        jenis_pesan="pertanyaan_umum", topik_pertanyaan=None, **{name: None for name in FEATURES}
    )
    chat = Chat(FakeLLM([unsure]), FakeSupermen())
    chat.send("hmm")
    assert chat.route == ["chat_intake", "out_of_scope"]


def test_label_data_pasien_tanpa_nilai_ditolak():
    """LLM keliru melabeli "Makan apa hari ini" sebagai data_pasien tanpa nilai apa pun."""
    chat = Chat(FakeLLM([extraction("data_pasien", topic="di_luar_cakupan")]), FakeSupermen())
    chat.send("Makan apa hari ini")
    assert chat.route == ["chat_intake", "out_of_scope"]


def test_pesan_tanpa_nilai_saat_menunggu_imputasi_tetap_diproses():
    """Setelah ditanya 1-2 atribut, pesan tanpa nilai berarti 'silakan imputasi'."""
    supermen = FakeSupermen()
    chat = Chat(FakeLLM([extraction(**P001_PART1), extraction("data_pasien")]), supermen)
    chat.send("Pasien laki-laki 65 tahun ...")
    chat.send("Tidak ada datanya")
    assert chat.route == ["chat_intake", "run_supermen", "chat_response"]


def test_nama_superman_dari_llm_diperbaiki():
    llm = FakeLLM([extraction("pertanyaan_umum")], replies=["Superman menghitung risiko simulasi."])
    answer = Chat.answer(Chat(llm, FakeSupermen(), include_notices=False).send("Supermen itu apa?"))
    assert "Superman" not in answer and answer.startswith("Supermen menghitung")


# ---------- konfigurasi ----------

def test_tanpa_groq_api_key_pesan_error_jelas(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    g = build_chat_graph(nodes=FakeSupermen().nodes())
    with pytest.raises(RuntimeError, match="GROQ_API_KEY belum diatur"):
        g.invoke({"messages": [HumanMessage("Halo")]})


def test_model_dibaca_dari_groq_model(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_palsu_untuk_tes")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    assert chat_graph.make_llm().model_name == "openai/gpt-oss-20b"
    monkeypatch.delenv("GROQ_MODEL")
    assert chat_graph.make_llm().model_name == chat_graph.DEFAULT_GROQ_MODEL


def test_import_graph_6_agen_tidak_membuat_llm():
    from agents.graph import graph as agent_graph

    nodes = set(agent_graph.get_graph().nodes)
    assert nodes == {"__start__", "penerima", "data", "prediksi", "triase", "evaluasi", "laporan", "__end__"}
    mermaid = agent_graph.get_graph().draw_mermaid()
    assert "penerima -.-> __end__" in mermaid                  # pesan non-pasien dijawab Agen Penerima
    assert not hasattr(chat_graph, "graph")                    # graph supermen_chat sudah digabung


def test_langgraph_json_satu_graph_6_agen():
    config = json.loads((ROOT / "langgraph.json").read_text(encoding="utf-8"))
    assert config["graphs"] == {"supermen": "./agents/graph.py:graph"}


# ---------- graph lama tidak berubah ----------

EXPECTED_SUPERMEN_NODES = {
    "__start__", "intake", "cleaning", "classification",
    "triage", "recommendation", "report", "__end__",
}
EXPECTED_SUPERMEN_EDGES = {
    ("__start__", "intake", False),
    ("intake", "cleaning", True),
    ("intake", "recommendation", True),
    ("cleaning", "classification", False),
    ("classification", "triage", False),
    ("triage", "recommendation", False),
    ("recommendation", "report", False),
    ("report", "__end__", False),
}


def test_graph_supermen_lama_tidak_berubah():
    drawn = build_graph().get_graph()
    assert set(drawn.nodes) == EXPECTED_SUPERMEN_NODES
    assert {(e.source, e.target, e.conditional) for e in drawn.edges} == EXPECTED_SUPERMEN_EDGES


def test_graph_studio_adalah_versi_loop():
    def structure(g):
        drawn = g.get_graph()
        return set(drawn.nodes), {(e.source, e.target, e.conditional) for e in drawn.edges}

    nodes, edges = structure(graph_module.graph)
    assert (nodes, edges) == structure(build_graph(loops=True))
    assert {"evaluator", "simulation", "repair", "reviewer", "safe_report"} <= nodes
