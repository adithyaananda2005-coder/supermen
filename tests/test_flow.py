"""Uji diagram alur 6 agen (flow_diagram.py) dan supermen_path di graph 6 agen."""
import re
from pathlib import Path

import pytest

import flow_diagram
from agent_messages import AGENTS
from agents.graph import build_agent_graph
from chat_graph import run_subgraph
from flow_diagram import END, NODE_INFO, START, build_dot, graph_structure
from graph import build_graph
from main import P001
from tests.test_chat import P001_PART1, P001_PART2, P001_RAW, Chat, FakeLLM, extraction

ROOT = Path(__file__).resolve().parent.parent
needs_model = pytest.mark.skipif(
    not (ROOT / "models" / "rf_bundle.joblib").exists(), reason="Model belum dilatih (train_model.py)."
)
SIX = ["intake", "cleaning", "classification", "triage", "recommendation", "report"]
AGENT_NAMES = ["penerima", "data", "prediksi", "triase", "evaluasi", "laporan"]
BACK = {("penerima", "penerima"): "perbaikan data", ("evaluasi", "triase"): "uji ulang simulasi",
        ("laporan", "laporan"): "revisi laporan"}
# Fungsi lama yang dipanggil agen untuk P001 dari chat (urutan sama dengan graph 11 node lama).
CHAT_P001_PATH = ["intake", "cleaning", "classification", "triage", "evaluator",
                  "recommendation", "report", "reviewer"]
CHAT_INVALID_PATH = ["intake", "recommendation", "report", "reviewer"]
# Field orkestrasi yang ditulis semua agen di samping field fungsi lama.
ORCHESTRATION = {"agent_messages", "supermen_path", "next_agent", "chat_mode", "reply_done",
                 "repair_pending"}


@pytest.fixture(scope="module")
def graph():
    """Graph yang sama dengan halaman Alur Sistem dan LangSmith Studio."""
    import webui

    return webui.structure_graph()


def node_fills(dot: str) -> dict[str, str]:
    """id node DOT -> fillcolor."""
    return dict(re.findall(r"^\s*(\w+) \[.*?fillcolor=\"(#[0-9A-Fa-f]{6})\"", dot, re.M))


# ---------- diagram dibangun dari graph asli ----------

def test_semua_agen_ada_di_dot(graph):
    dot = build_dot(graph)
    nodes, _ = graph_structure(graph)
    assert set(nodes) == {START, END, *AGENT_NAMES}
    for name in nodes:
        assert re.search(rf"^\s*{name} \[", dot, re.M), name
    for name in AGENT_NAMES:                     # kotak agen menyebut fungsi lama yang dipanggil
        assert ", ".join(AGENTS[name]["functions"]) in dot


def test_semua_edge_graph_asli_ada_di_dot_dengan_tiga_loop(graph):
    dot = build_dot(graph)
    _, edges = graph_structure(graph)
    assert {(a, b) for a, b, _ in edges} >= set(BACK)
    for src, dst, conditional in edges:
        line = re.search(rf"^\s*{src} -> {dst} \[(.*)\];$", dot, re.M)
        assert line, (src, dst)
        assert ("dashed" in line.group(1)) == (conditional or (src, dst) in BACK)
    for (src, dst), label in BACK.items():          # loop: oranye, putus-putus, berlabel
        line = re.search(rf"^\s*{src} -> {dst} \[(.*)\];$", dot, re.M).group(1)
        assert f'label=" {label} "' in line and 'style="dashed"' in line
        assert f'color="{flow_diagram.LOOP_COLOR}"' in line
    for label in ("data valid", "tidak valid (REVIEW)", "bukan data pasien / data kurang", "yakin"):
        assert f'label=" {label} "' in dot


def test_diagram_mengikuti_kode_bukan_gambar_manual():
    """Agen yang tidak ada di graph tidak digambar: struktur sepenuhnya dari get_graph()."""
    dot = build_dot(build_agent_graph(loops=False))
    assert "evaluasi" not in re.findall(r"^\s*(\w+) \[", dot, re.M)
    assert not any(f"{a} -> {b}" in dot for a, b in BACK)


def test_semua_agen_punya_tugas_fungsi_dan_pemilik(graph):
    rows = flow_diagram.node_rows(graph)
    assert [r["Node"] for r in rows] == AGENT_NAMES
    assert all(r["Tugas"] and r["Membaca"] and r["Menulis"] and r["Pemilik"] for r in rows)
    owners = {r["Node"]: r["Pemilik"] for r in rows}
    assert owners["penerima"] == "Devina + Adithya (bagian chat)"
    assert {owners[n] for n in ("data", "prediksi", "evaluasi")} == {"Niken"}
    assert owners["triase"] == "Adithya" and owners["laporan"].startswith("Devina")
    loops = {r["Node"]: r["Loop"] for r in rows}
    assert loops["penerima"] == "perbaikan data (maks 1x)"
    assert loops["evaluasi"] == "uji ulang simulasi (maks 2x)"
    assert loops["laporan"].startswith("revisi laporan (maks 2x") and loops["prediksi"] == "—"


def test_tabel_agen_baru_ke_fungsi_lama():
    rows = flow_diagram.function_rows()
    assert len(rows) == 16                                   # semua fungsi lama, tidak ada yang hilang
    by_function = {r["Fungsi lama"]: r for r in rows}
    assert by_function["repair"]["Agen baru"] == "Agen Penerima"
    assert by_function["simulation"]["Agen baru"] == "Agen Evaluasi"
    assert by_function["safe_report"]["Agen baru"] == "Agen Laporan"
    assert by_function["chat_response"]["Agen baru"] == "Agen Laporan"
    assert {by_function[f]["Pemilik fungsi"] for f in ("cleaning", "classification", "evaluator",
                                                       "simulation")} == {"Niken"}
    assert {by_function[f]["Pemilik fungsi"] for f in ("intake", "repair", "recommendation", "report",
                                                       "reviewer", "safe_report")} == {"Devina"}
    assert {by_function[f]["Pemilik fungsi"] for f in ("chat_intake", "triage", "chat_response")} == {"Adithya"}


def test_sorotan_jalur_review_menyamarkan_agen_yang_tidak_dilewati(graph):
    dot = build_dot(graph, highlight=["penerima", "laporan"])
    fills = node_fills(dot)
    faded = flow_diagram.FADED.fill
    assert fills["penerima"] != faded and fills["laporan"] != faded
    for name in ("data", "prediksi", "triase", "evaluasi"):
        assert fills[name] == faded, name
    assert re.search(r"penerima -> laporan \[[^\]]*penwidth=2.2", dot)
    assert not re.search(r"penerima -> data \[[^\]]*penwidth=2.2", dot)


def test_sorotan_edge_mengikuti_urutan_jalur_p001(graph):
    dot = build_dot(graph, highlight=AGENT_NAMES)
    on = set(re.findall(r"^\s*(\w+) -> (\w+) \[[^\]]*penwidth=2.2", dot, re.M))
    assert on == {("__start__", "penerima"), ("penerima", "data"), ("data", "prediksi"),
                  ("prediksi", "triase"), ("triase", "evaluasi"), ("evaluasi", "laporan"),
                  ("laporan", "__end__")}


def test_mode_langkah_menyorot_satu_agen(graph):
    dot = build_dot(graph, highlight=["penerima", "data", "prediksi"], active="prediksi")
    assert len(re.findall(r"penwidth=4.0", dot)) == 1
    assert re.search(r"^\s*prediksi \[.*penwidth=4.0", dot, re.M)


# ---------- supermen_path ----------

@needs_model
def test_supermen_path_p001_dari_chat():
    chat = Chat(FakeLLM([extraction(**P001_PART1), extraction(**P001_PART2)]))  # fungsi asli
    chat.send("Pasien laki-laki 65 tahun ...")
    state = chat.send("CPK 582, trombosit 265 ribu.")
    assert state["supermen_path"] == CHAT_P001_PATH
    assert chat.path == AGENT_NAMES
    assert state["risk_category"] == "HIGH"
    assert f"{state['probability_rf']:.2%}" == "85.72%"


def test_supermen_path_data_tidak_valid():
    invalid = {**P001_RAW, "ejection_fraction": 150}
    chat = Chat(FakeLLM([extraction(**invalid)]))
    state = chat.send("data dengan EF 150")
    assert state["risk_category"] == "REVIEW"
    assert state["supermen_path"] == CHAT_INVALID_PATH
    assert chat.path == ["penerima", "laporan"]


@needs_model
def test_stream_menghasilkan_state_akhir_sama_dengan_invoke():
    graph = build_graph()
    inputs = {"patient_id": "P001", "raw_input": dict(P001["raw_input"])}
    final, path = run_subgraph(graph, inputs)
    expected = graph.invoke({"patient_id": "P001", "raw_input": dict(P001["raw_input"])})
    assert final == expected
    assert path == SIX


@needs_model
@pytest.mark.parametrize("loops", [False, True], ids=["linear", "loop"])
@pytest.mark.parametrize("raw", [P001_RAW, {**P001_RAW, "ejection_fraction": 150},
                                 {**P001_RAW, "ejection_fraction": 0.2}, "near",
                                 {**P001_RAW, "ejection_fraction": None, "serum_creatinine": None}],
                         ids=["p001", "invalid", "repair", "dekat_ambang", "imputasi"])
def test_tabel_field_menulis_sesuai_update_agen_asli(raw, loops):
    """Kolom Menulis di tabel mencakup semua field yang benar-benar ditulis agen."""
    import world_trace

    if raw == "near":
        raw = world_trace.example_cases()["Pasien dekat ambang (data uji indeks 282)"]["raw_input"]
    stream = build_agent_graph(loops=loops).stream({"patient_id": "X", "raw_input": dict(raw)},
                                                   {"recursion_limit": 30}, stream_mode="updates")
    for update in stream:
        for name, written in update.items():
            assert set(written or {}) - ORCHESTRATION <= set(NODE_INFO[name]["writes"]), name
