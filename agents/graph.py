"""Graph produk Supermen fase 8: 6 agen, 3 loop. Dipakai CLI (main.py, chat_cli.py),
halaman web, dan LangSmith Studio (langgraph.json -> ./agents/graph.py:graph).

    START -> penerima
    penerima -> penerima   loop "perbaikan data"   (repair, maks MAX_REPAIR_ROUNDS)
    penerima -> data -> prediksi -> triase -> evaluasi
    evaluasi -> triase     loop "uji ulang simulasi" (maks MAX_SIM_ROUNDS)
    evaluasi -> laporan
    penerima -> laporan    (data tidak valid: REVIEW)
    laporan  -> laporan    loop "revisi laporan"   (maks MAX_REVIEW_ROUNDS, lalu laporan aman)
    penerima -> END        (pesan bukan data pasien / data kurang: dijawab Agen Penerima)
    laporan  -> END

Setiap agen adalah pembungkus yang MEMANGGIL fungsi node lama (nodes/*.py milik Niken
dan Devina, nodes/triage.py dan chat_graph.py milik Adithya) tanpa mengubahnya,
dalam urutan yang sama dengan graph 11 node lama (graph.build_graph, kini alat uji).
Penghitung putaran memakai pembungkus graph.py yang sama (count_repair, ...), dan
keputusan loop memakai router lama (route_after_intake_loop, route_after_evaluator,
route_after_reviewer), jadi angka dan batas putaran identik.

loops=False: Penerima -> Data -> Prediksi -> Triase -> Laporan tanpa loop, tanpa
Agen Evaluasi dan tanpa pemeriksaan laporan (keluaran sama dengan graph linear lama).
"""
from collections.abc import Mapping

from langgraph.graph import END, START, StateGraph

from agent_messages import AGENT_NAMES
from agents import data, evaluasi, laporan, penerima, prediksi, triase
from agents.base import route_next
from agents.state import SupermenState
from graph import (
    LOOP_NODE_NAMES, NODE_NAMES, Node, count_repair, count_review, count_revision,
    count_simulation, load_node,
)

# Edge yang diizinkan dari setiap agen (path map conditional edge).
EDGES: dict[str, tuple[str, ...]] = {
    "penerima": ("penerima", "data", "laporan", END),
    "data": ("prediksi",),
    "prediksi": ("triase",),
    "triase": ("evaluasi", "laporan"),
    "evaluasi": ("triase", "laporan"),
    "laporan": ("laporan", END),
}
# Loop: (dari, ke) -> nama loop.
LOOP_EDGES = {
    ("penerima", "penerima"): "perbaikan data",
    ("evaluasi", "triase"): "uji ulang simulasi",
    ("laporan", "laporan"): "revisi laporan",
}


def load_functions(nodes: Mapping[str, Node] | None = None, loops: bool = True) -> dict[str, Node]:
    """Fungsi node lama per nama. `nodes` mengganti sebagian (mis. STUB untuk tes)."""
    names = NODE_NAMES + LOOP_NODE_NAMES if loops else NODE_NAMES
    chosen = dict(nodes or {})
    unknown = set(chosen) - set(names)
    if unknown:
        raise ValueError("Nama fungsi tidak dikenal: " + ", ".join(sorted(unknown)))
    if loops and "triage" not in chosen:
        from nodes.triage import triage_loop_node

        chosen["triage"] = triage_loop_node
    for name in names:
        if name not in chosen:
            chosen[name] = load_node(name)
    if loops:
        chosen["repair"] = count_repair(chosen["repair"])
        chosen["simulation"] = count_simulation(chosen["simulation"])
        chosen["reviewer"] = count_review(chosen["reviewer"])
        chosen["report"] = count_revision(chosen["report"])
    return chosen


def build_agent_graph(nodes: Mapping[str, Node] | None = None, *, loops: bool = True,
                      llm=None, checkpointer=None, include_notices: bool = True,
                      messages: bool = True):
    """Rakit graph 6 agen.

    nodes: fungsi lama pengganti per nama lama (intake, cleaning, ...), untuk tes.
    llm: model chat untuk pesan chat; default ChatGroq dibuat saat pertama dipakai.
        Input dict (patient_id + raw_input) tidak memakai LLM sama sekali.
    checkpointer: untuk chat multi-pesan (CLI, web, tes). Studio punya sendiri.
    include_notices: False untuk halaman web (lihat chat_graph.make_chat_functions).
    messages: tulis agent_messages (satu pesan per langkah agen).
    """
    from chat_graph import make_chat_functions

    functions = load_functions(nodes, loops)
    chat = make_chat_functions(llm=llm, include_notices=include_notices)
    agents = {
        "penerima": penerima.make(functions, chat, loops=loops, messages=messages),
        "data": data.make(functions, messages=messages),
        "prediksi": prediksi.make(functions, messages=messages),
        "triase": triase.make(functions, loops=loops, messages=messages),
        "evaluasi": evaluasi.make(functions, messages=messages),
        "laporan": laporan.make(functions, chat, loops=loops, messages=messages),
    }
    names = AGENT_NAMES if loops else tuple(n for n in AGENT_NAMES if n != "evaluasi")
    builder = StateGraph(SupermenState)
    for name in names:
        builder.add_node(name, agents[name])
    builder.add_edge(START, "penerima")
    for name in names:
        targets = [t for t in EDGES[name] if t == END or t in names]
        if not loops:
            targets = [t for t in targets if (name, t) not in LOOP_EDGES]
        elif name == "triase":
            targets = ["evaluasi"]
        if len(targets) == 1:
            builder.add_edge(name, targets[0])
        else:
            builder.add_conditional_edges(name, route_next, {t: t for t in targets})
    return builder.compile(checkpointer=checkpointer)


# Objek yang dibaca LangSmith Studio (langgraph.json -> ./agents/graph.py:graph).
# Tidak membuat LLM dan tidak menjalankan pasien saat import.
graph = build_agent_graph()
