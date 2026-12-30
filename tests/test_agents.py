"""Uji graph 6 agen (agents/graph.py): struktur, 3 loop, dan angka identik dengan graph 11 node lama."""
import uuid
from collections import Counter
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver

import world_trace
from agent_messages import AGENT_NAMES, AGENTS
from agents.graph import build_agent_graph
from agents.state import Reset, extend_or_reset
from graph import build_graph
from main import P001, P_INVALID, run_case
from tests.stubs import LOOP_STUB_NODES, STUB_NODES
from tests.test_chat import FakeLLM, extraction

ROOT = Path(__file__).resolve().parent.parent
needs_model = pytest.mark.skipif(
    not (ROOT / "models" / "rf_bundle.joblib").exists(), reason="Model belum dilatih (train_model.py)."
)
COMPARED = ("risk_category", "probability_rf", "confidence", "simulation_round", "repair_attempts",
            "review_round", "iteration_count", "final_status", "imputed_fields", "recommendation", "report",
            "simulation_results", "decision_history", "repair_log", "review_notes", "validation_notes")


@pytest.fixture(scope="module")
def graphs():
    return build_graph(loops=True), build_agent_graph()


def same_result(old_graph, new_graph, initial):
    old, old_path = run_case(old_graph, {**initial, "raw_input": dict(initial["raw_input"])})
    new, agents = run_case(new_graph, {**initial, "raw_input": dict(initial["raw_input"])})
    for field in COMPARED:
        assert new.get(field) == old.get(field), (initial["patient_id"], field)
    assert new["supermen_path"] == old_path               # fungsi lama dipanggil dengan urutan sama
    assert len(new["agent_messages"]) == len(agents)      # satu pesan per langkah agen
    return new, agents


# ---------- struktur ----------

def test_enam_agen_tiga_loop_dengan_conditional_edges():
    drawn = build_agent_graph().get_graph()
    assert set(drawn.nodes) == {"__start__", "__end__", *AGENT_NAMES}
    edges = {(e.source, e.target): e.conditional for e in drawn.edges}
    for loop in (("penerima", "penerima"), ("evaluasi", "triase"), ("laporan", "laporan")):
        assert edges[loop] is True, loop                  # loop asli LangGraph, bukan di dalam fungsi
    assert edges[("penerima", "__end__")] and edges[("laporan", "__end__")]
    assert ("triase", "laporan") not in edges             # dengan loop: Triase selalu ke Evaluasi


def test_tanpa_loop_lima_agen_linear():
    drawn = build_agent_graph(loops=False).get_graph()
    assert set(drawn.nodes) == {"__start__", "__end__", "penerima", "data", "prediksi", "triase", "laporan"}
    assert not any(e.source == e.target for e in drawn.edges)


def test_setiap_fungsi_lama_dipanggil_tepat_satu_agen():
    functions = [f for info in AGENTS.values() for f in info["functions"]]
    assert len(functions) == len(set(functions)) == 16


def test_reducer_bisa_dikosongkan_untuk_pasien_baru():
    assert extend_or_reset([1, 2], [3]) == [1, 2, 3]
    assert extend_or_reset([1, 2], Reset()) == []
    assert extend_or_reset(None, Reset([5])) == [5]


# ---------- angka identik dengan graph lama ----------

@needs_model
def test_pasien_contoh_identik_dengan_graph_lama(graphs):
    old, new = graphs
    results = {}
    for case in world_trace.example_cases().values():
        final, agents = same_result(old, new, {"patient_id": case["patient_id"], "raw_input": case["raw_input"]})
        results[case["patient_id"]] = (final, agents)
    p001, agents = results["P001"]
    assert (p001["risk_category"], f"{p001['probability_rf']:.2%}", p001["confidence"]) == ("HIGH", "85.72%", "TINGGI")
    assert agents == ["penerima", "data", "prediksi", "triase", "evaluasi", "laporan"]
    near, agents = results["UJI-282"]
    assert f"{near['probability_rf']:.2%}" == "61.07%" and near["simulation_round"] == 2
    assert near["confidence"] == "RENDAH" and agents.count("evaluasi") == 3
    imputed, _ = results["P001-IMPUTASI"]
    assert (f"{imputed['probability_rf']:.2%}", imputed["risk_category"]) == ("35.77%", "UNCERTAIN")
    assert results["P003-REPAIR"][1][:2] == ["penerima", "penerima"]
    assert results["P002-INVALID"][1] == ["penerima", "laporan"]


@needs_model
def test_populasi_60_identik_27_loop_dan_keyakinan(graphs):
    old, new = graphs
    looped, confidence = 0, Counter()
    for index, row in world_trace.test_split().iterrows():
        final, _ = same_result(old, new, {"patient_id": f"UJI-{index}", "raw_input": world_trace.row_to_raw(row)})
        looped += int(final.get("iteration_count") or 0) > 0
        confidence[final["confidence"]] += 1
    assert looped == 27
    assert confidence == {"TINGGI": 33, "SEDANG": 19, "RENDAH": 8}


def test_stub_identik_dengan_graph_stub_lama():
    stubs = {**STUB_NODES, **LOOP_STUB_NODES}
    old, new = build_graph(stubs, loops=True), build_agent_graph(stubs)
    for pid in ("stub_low", "stub_near", "stub_near_low", "stub_near_high"):
        same_result(old, new, {"patient_id": pid, "raw_input": dict(P001["raw_input"])})
    same_result(old, new, {**P_INVALID})


# ---------- dua pasien dalam satu thread chat ----------

@needs_model
def test_dua_pasien_satu_thread_tidak_mewarisi_hasil():
    near = world_trace.example_cases()["Pasien dekat ambang (data uji indeks 282)"]["raw_input"]
    llm = FakeLLM([extraction(**near), extraction(**P001["raw_input"])])
    graph = build_agent_graph(llm=llm, checkpointer=InMemorySaver(), include_notices=False)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    first = graph.invoke({"messages": [{"role": "user", "content": "pasien 1"}]}, config)
    assert first["patient_id"] == "CHAT-001" and first["simulation_round"] == 2
    second = graph.invoke({"messages": [{"role": "user", "content": "pasien 2"}]}, config)
    fresh, _ = run_case(build_graph(loops=True), {"patient_id": "CHAT-002", "raw_input": dict(P001["raw_input"])})
    assert second["patient_id"] == "CHAT-002"
    counters = ("simulation_round", "repair_attempts", "review_round", "iteration_count")
    for field in COMPARED:
        if field in counters:   # pasien baru di thread lama: penghitung dikosongkan ke 0
            assert (second.get(field) or 0) == (fresh.get(field) or 0), field
        else:                   # list kosong dari reset setara dengan field yang belum ada
            assert (second.get(field) or None) == (fresh.get(field) or None), field
    assert second["simulation_results"] == [] and len(second["decision_history"]) == 1
    assert [m["sender"] for m in second["agent_messages"]] == list(AGENT_NAMES)
