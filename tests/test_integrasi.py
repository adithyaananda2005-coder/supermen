"""Uji integrasi Fase 7 (Adithya): semua node asli di graph loop.

Node Niken (evaluator, simulation) dan Devina (repair, reviewer, safe_report) sudah
asli. tests/stubs.py tetap dipakai untuk uji routing di test_loops.py.
"""
from pathlib import Path

import pytest
from langgraph.errors import GraphRecursionError

from chat_graph import SYSTEM_FACTS, PatientExtraction
from graph import build_graph, load_node
from main import LOOP_CASES, P001, main, run_case
from schema import MAX_SIM_ROUNDS, RECURSION_LIMIT
from tests.test_chat import Chat, FakeLLM, FakeSupermen, extraction

ROOT = Path(__file__).resolve().parents[1]
needs_model = pytest.mark.skipif(
    not (ROOT / "models" / "rf_bundle.joblib").exists(), reason="models/rf_bundle.joblib belum dibuat"
)


# ---------- chatbot: pertanyaan dasar gagal jantung ----------

def test_pertanyaan_dasar_gagal_jantung_dijawab_dari_fakta_sistem():
    llm = FakeLLM([extraction("pertanyaan_umum", "tentang_sistem")], replies=["Jawaban singkat."])
    chat = Chat(llm, FakeSupermen(), include_notices=False)
    chat.send("Apa itu gagal jantung?")
    assert chat.path == ["penerima"] and chat.route == ["chat_intake", "general_answer"]
    assert SYSTEM_FACTS in llm.reply_inputs[0][0].content
    # Fakta hanya pengertian umum: tanpa diagnosis dan tanpa saran obat.
    facts = " ".join(SYSTEM_FACTS.split())
    assert "tidak mampu memompa darah" in facts
    assert "tidak mendiagnosis gagal jantung" in facts


def test_klasifikasi_topik_memasukkan_pengertian_gagal_jantung():
    description = PatientExtraction.model_fields["topik_pertanyaan"].description
    assert "pengertian dasar gagal jantung" in description
    # Obat, dosis, dan diagnosis tetap di luar cakupan.
    for word in ("diagnosis", "obat", "dosis"):
        assert word in description.split("di_luar_cakupan:")[1]


# ---------- main.py dengan loop ----------

@needs_model
def test_main_loop_sama_dengan_docs_hasil_main_loop(tmp_path, capsys):
    out = tmp_path / "hasil_loop.txt"
    assert main(["--messages", "--save", str(out)]) == 0
    assert out.read_bytes() == (ROOT / "docs" / "hasil_main_loop_6agen.txt").read_bytes()
    # Dibanding graph 11 node lama: hanya baris Jalur dan transkrip pesan agen yang berbeda.
    def numbers(path):
        return [line for line in path.read_text(encoding="utf-8").splitlines()
                if not line.startswith(("Jalur", "[")) and line != "Percakapan agen:"]
    assert numbers(out) == numbers(ROOT / "docs" / "hasil_main_loop.txt")
    text = out.read_text(encoding="utf-8")
    for patient_id in ("P001", "P002-INVALID", *(case["patient_id"] for case in LOOP_CASES)):
        assert f"Pasien       : {patient_id}" in text
    assert "Percakapan agen:" in text and "EVALUASI KEYAKINAN" in text


@needs_model
@pytest.mark.parametrize("patient_id, category, confidence, rounds", [
    ("UJI-282", "HIGH", "RENDAH", 2),
    ("P001-IMPUTASI", "UNCERTAIN", "SEDANG", 1),
    ("P003-REPAIR", "HIGH", "TINGGI", 0),
    ("P004-KREATININ", "HIGH", "TINGGI", 0),
])
def test_pasien_loop_asli(patient_id, category, confidence, rounds):
    case = next(c for c in LOOP_CASES if c["patient_id"] == patient_id)
    final, visited = run_case(build_graph(loops=True), {**case, "raw_input": dict(case["raw_input"])})
    assert final["risk_category"] == category
    assert final["confidence"] == confidence
    assert final.get("simulation_round", 0) == rounds == visited.count("simulation")
    assert final["final_status"] == "SELESAI"
    if patient_id.startswith(("P003", "P004")):
        assert visited[:3] == ["intake", "repair", "intake"] and final["repair_log"]


# ---------- tidak ada loop tak berujung (node asli) ----------

def evaluator_serakah():
    """Evaluator asli Niken yang dipaksa selalu meminta simulasi lagi."""
    real = load_node("evaluator")

    def node(state):
        update = real(state)
        update["evaluation"] = {**update["evaluation"], "needs_simulation": True, "converged": False}
        return update

    return node


@needs_model
def test_evaluator_selalu_minta_simulasi_tetap_berhenti_dengan_node_asli():
    graph = build_graph({"evaluator": evaluator_serakah()}, loops=True)
    final, visited = run_case(graph, {**P001, "raw_input": dict(P001["raw_input"])})
    assert visited.count("simulation") == MAX_SIM_ROUNDS
    assert final["risk_category"] == "HIGH"                     # HIGH tidak pernah turun
    assert len(visited) < RECURSION_LIMIT
    assert visited[-1] == "reviewer"


@needs_model
def test_recursion_limit_kecil_menghentikan_graph_node_asli():
    graph = build_graph({"evaluator": evaluator_serakah()}, loops=True)
    with pytest.raises(GraphRecursionError):
        run_case(graph, {**P001, "raw_input": dict(P001["raw_input"])}, recursion_limit=6)
