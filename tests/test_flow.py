"""Uji diagram alur agen (flow_diagram.py) dan supermen_path di chat_graph."""
import re
from pathlib import Path

import pytest

import flow_diagram
from chat_graph import build_chat_graph, run_subgraph
from flow_diagram import CHAT, END, NODE_INFO, START, SUBGRAPH_NODE, SUP, build_dot, graph_structure
from graph import build_graph
from main import P001
from tests.test_chat import P001_PART1, P001_PART2, P001_RAW, Chat, FakeLLM, extraction

ROOT = Path(__file__).resolve().parent.parent
needs_model = pytest.mark.skipif(
    not (ROOT / "models" / "rf_bundle.joblib").exists(), reason="Model belum dilatih (train_model.py)."
)
SIX = ["intake", "cleaning", "classification", "triage", "recommendation", "report"]
INVALID_PATH = ["intake", "recommendation", "report"]
# Sub-graph chat memakai graph loop asli: P001 tegas (keyakinan TINGGI) tanpa simulasi,
# laporan langsung lolos reviewer.
CHAT_P001_PATH = ["intake", "cleaning", "classification", "triage", "evaluator",
                  "recommendation", "report", "reviewer"]
CHAT_INVALID_PATH = [*INVALID_PATH, "reviewer"]


@pytest.fixture(scope="module")
def graphs():
    return build_chat_graph(), build_graph(allow_missing=True)


def node_fills(dot: str) -> dict[str, str]:
    """id node DOT -> fillcolor."""
    return dict(re.findall(r"^\s*((?:chat|sup)_\w+) \[.*?fillcolor=\"(#[0-9A-Fa-f]{6})\"", dot, re.M))


def dot_id(layer, name):
    return flow_diagram.node_id(layer, name)



# ---------- diagram dibangun dari graph asli ----------

def test_semua_node_kedua_graph_ada_di_dot(graphs):
    chat_g, sup_g = graphs
    dot = build_dot(chat_g, sup_g)
    chat_nodes, _ = graph_structure(chat_g)
    sup_nodes, _ = graph_structure(sup_g)
    assert set(sup_nodes) == {START, END, *SIX}
    for name in sup_nodes:
        assert re.search(rf"^\s*{dot_id(SUP, name)} \[", dot, re.M), name
    for name in chat_nodes:
        if name == SUBGRAPH_NODE:
            assert f"subgraph cluster_{SUBGRAPH_NODE}" in dot  # kotak berisi graph supermen
        else:
            assert re.search(rf"^\s*{dot_id(CHAT, name)} \[", dot, re.M), name


def test_semua_edge_graph_asli_ada_di_dot_dengan_label_bersyarat(graphs):
    chat_g, sup_g = graphs
    dot = build_dot(chat_g, sup_g)
    _, sup_edges = graph_structure(sup_g)
    for src, dst, conditional in sup_edges:
        line = re.search(rf"^\s*{dot_id(SUP, src)} -> {dot_id(SUP, dst)} \[(.*)\];$", dot, re.M)
        assert line, (src, dst)
        assert ("dashed" in line.group(1)) == conditional
    assert re.search(r"sup_intake -> sup_cleaning \[label=\" valid \"", dot)
    assert re.search(r"sup_intake -> sup_recommendation \[label=\" tidak valid \"", dot)

    _, chat_edges = graph_structure(chat_g)
    for src, dst, _ in chat_edges:
        a = dot_id(SUP, START) if dst == SUBGRAPH_NODE else dot_id(CHAT, dst)
        b = dot_id(SUP, END) if src == SUBGRAPH_NODE else dot_id(CHAT, src)
        assert re.search(rf"^\s*{b} -> {a} \[", dot, re.M), (src, dst)
    for label in ("tentang sistem", "di luar cakupan", "data kurang", "data cukup"):
        assert f'label=" {label} "' in dot


def test_diagram_mengikuti_kode_bukan_gambar_manual(graphs):
    """Node yang tidak ada di graph tidak digambar: struktur sepenuhnya dari get_graph()."""
    chat_g, _ = graphs

    class Drawable:
        def __init__(self, nodes, edges):
            self.nodes, self.edges = nodes, edges

    class Edge:
        def __init__(self, source, target, conditional=False):
            self.source, self.target, self.conditional = source, target, conditional

    class Mini:  # graph supermen tanpa cleaning/classification/triage
        def get_graph(self):
            return Drawable(
                {n: None for n in (START, "intake", "recommendation", "report", END)},
                [Edge(START, "intake"), Edge("intake", "recommendation"),
                 Edge("recommendation", "report"), Edge("report", END)],
            )

    dot = build_dot(chat_g, Mini())
    assert "sup_intake" in dot and "sup_report" in dot
    assert "sup_cleaning" not in dot and "sup_classification" not in dot
    assert "graph supermen (3 node)" in dot


def test_semua_node_punya_peran_dan_penjelasan(graphs):
    rows = flow_diagram.node_rows(*graphs)
    assert [r["Node"] for r in rows] == [
        "chat_intake", "general_answer", "out_of_scope", "ask_missing", "run_supermen", "chat_response", *SIX
    ]
    assert {r["Agen"] for r in rows} == {role.name for role in flow_diagram.ROLES.values()}
    assert next(r for r in rows if r["Node"] == "classification")["Agen"] == "Agen Prediksi"
    assert all(r["Tugas"] and r["Membaca"] and r["Menulis"] for r in rows)


def test_sorotan_jalur_review_menyamarkan_node_yang_tidak_dilewati(graphs):
    dot = build_dot(*graphs, highlight=["chat_intake", "run_supermen", *INVALID_PATH, "chat_response"])
    fills = node_fills(dot)
    faded = flow_diagram.FADED.fill
    for name in INVALID_PATH:
        assert fills[dot_id(SUP, name)] != faded, name
    for name in ("cleaning", "classification", "triage"):
        assert fills[dot_id(SUP, name)] == faded, name
    for name in ("general_answer", "ask_missing"):
        assert fills[dot_id(CHAT, name)] == faded, name
    assert re.search(r"sup_intake -> sup_recommendation \[[^\]]*penwidth=2.2", dot)
    assert not re.search(r"sup_intake -> sup_cleaning \[[^\]]*penwidth=2.2", dot)


def test_sorotan_edge_mengikuti_urutan_jalur_p001(graphs):
    """P001 lewat intake > cleaning: edge "tidak valid" tidak ikut disorot."""
    dot = build_dot(*graphs, highlight=["chat_intake", "run_supermen", *SIX, "chat_response"])
    on = set(re.findall(r"^\s*(\w+) -> (\w+) \[[^\]]*penwidth=2.2", dot, re.M))
    assert on == {
        ("chat___start__", "chat_chat_intake"),
        ("chat_chat_intake", "sup___start__"),
        ("sup___start__", "sup_intake"),
        ("sup_intake", "sup_cleaning"),
        ("sup_cleaning", "sup_classification"),
        ("sup_classification", "sup_triage"),
        ("sup_triage", "sup_recommendation"),
        ("sup_recommendation", "sup_report"),
        ("sup_report", "sup___end__"),
        ("sup___end__", "chat_chat_response"),
        ("chat_chat_response", "chat___end__"),
    }


def test_mode_langkah_menyorot_satu_node(graphs):
    dot = build_dot(*graphs, highlight=["chat_intake", "intake", "classification"], active="classification")
    assert len(re.findall(r"penwidth=4.0", dot)) == 1
    assert re.search(r"^\s*sup_classification \[.*penwidth=4.0", dot, re.M)


# ---------- supermen_path ----------

@needs_model
def test_supermen_path_p001_enam_node_berurutan():
    chat = Chat(FakeLLM([extraction(**P001_PART1), extraction(**P001_PART2)]))  # sub-graph asli
    chat.send("Pasien laki-laki 65 tahun ...")
    state = chat.send("CPK 582, trombosit 265 ribu.")
    assert state["supermen_path"] == CHAT_P001_PATH
    assert state["risk_category"] == "HIGH"
    assert f"{state['probability_rf']:.2%}" == "85.72%"


def test_supermen_path_data_tidak_valid():
    invalid = {**P001_RAW, "ejection_fraction": 150}
    state = Chat(FakeLLM([extraction(**invalid)])).send("data dengan EF 150")  # sub-graph asli
    assert state["risk_category"] == "REVIEW"
    assert state["supermen_path"] == CHAT_INVALID_PATH


@needs_model
def test_stream_menghasilkan_state_akhir_sama_dengan_invoke():
    graph = build_graph()
    inputs = {"patient_id": "P001", "raw_input": dict(P001["raw_input"])}
    final, path = run_subgraph(graph, inputs)
    expected = graph.invoke({"patient_id": "P001", "raw_input": dict(P001["raw_input"])})
    assert final == expected
    assert path == SIX


@needs_model
@pytest.mark.parametrize("raw", [P001_RAW, {**P001_RAW, "ejection_fraction": 150}], ids=["p001", "invalid"])
def test_tabel_field_menulis_sesuai_update_node_asli(raw):
    """Kolom Menulis di tabel mencakup semua field yang benar-benar ditulis node."""
    for update in build_graph().stream({"patient_id": "X", "raw_input": dict(raw)}, stream_mode="updates"):
        for name, written in update.items():
            assert set(written or {}) <= set(NODE_INFO[name]["writes"]), name


def test_node_out_of_scope_ada_di_diagram(graphs):
    chat_g, sup_g = graphs
    chat_nodes, chat_edges = graph_structure(chat_g)
    assert "out_of_scope" in chat_nodes
    assert ("chat_intake", "out_of_scope", True) in chat_edges
    assert ("out_of_scope", END, False) in chat_edges
    dot = build_dot(chat_g, sup_g)
    assert re.search(r"^\s*chat_out_of_scope \[", dot, re.M)
    assert re.search(r'chat_chat_intake -> chat_out_of_scope \[label=" di luar cakupan ", style="dashed"', dot)
    assert re.search(r"^\s*chat_out_of_scope -> chat___end__ \[", dot, re.M)
    row = next(r for r in flow_diagram.node_rows(chat_g, sup_g) if r["Node"] == "out_of_scope")
    assert row["Agen"] == "Agen Penjaga Cakupan" and "tanpa LLM" in row["Tugas"]
    # Sorotan: pertanyaan di luar cakupan hanya melewati chat_intake > out_of_scope.
    fills = node_fills(build_dot(chat_g, sup_g, highlight=["chat_intake", "out_of_scope"]))
    assert fills["chat_out_of_scope"] != flow_diagram.FADED.fill
    assert fills["chat_general_answer"] == flow_diagram.FADED.fill
