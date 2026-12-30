"""Graph 11 node lama (fase 7). Sejak fase 8 dipertahankan TANPA DIUBAH sebagai alat uji.

CLI (main.py, chat_cli.py), halaman web, dan LangSmith Studio memakai graph 6 agen di
agents/graph.py. Graph 6 agen memanggil fungsi node yang sama, penghitung putaran
(count_repair, ...), dan router di file ini (route_after_intake_loop, ...), sehingga
build_graph() di sini menjadi pembanding: tes milik Niken dan Devina
(test_evaluation, test_repair, test_reviewer) memeriksa urutan node lama lewat
build_graph(), dan tests/test_agents.py memastikan kedua graph memberi angka identik.

Orkestrasi lama: node LangGraph berbagi satu PatientState.

loops=False: enam node linear (perilaku lama, dijaga tes regresi).
loops=True : ditambah tiga loop umpan balik antar-agen:
  a. intake -> repair -> intake              (perbaikan data, maks MAX_REPAIR_ROUNDS)
  b. triage -> evaluator -> simulation -> triage (keyakinan, maks MAX_SIM_ROUNDS)
  c. report -> reviewer -> report            (kritik laporan, maks MAX_REVIEW_ROUNDS,
                                              lalu safe_report)
Agen memberi penilaian; router di file ini yang memutuskan dan menegakkan batas.
Penghitung putaran ditulis graph (pembungkus node), bukan oleh node anggota,
supaya node yang lupa menaikkan penghitung tidak bisa membuat loop tanpa akhir.
Pada graph loop, pembungkus terluar juga menulis satu pesan antaragen per langkah
(agent_messages) dari template agent_messages.py, tanpa LLM.
"""
import logging
from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from agent_messages import USER, build_message
from schema import MAX_REPAIR_ROUNDS, MAX_REVIEW_ROUNDS, MAX_SIM_ROUNDS
from state import PatientState

Node = Callable[[PatientState], PatientState]
NODE_NAMES = ("intake", "cleaning", "classification", "triage", "recommendation", "report")
# Node baru fase 7. Pemilik: repair, reviewer, safe_report = Devina;
# evaluator, simulation = Niken.
LOOP_NODE_NAMES = ("repair", "evaluator", "simulation", "reviewer", "safe_report")
# Node yang fungsinya tinggal di modul lain: safe_report_node ada di nodes/reviewer.py.
NODE_MODULES = {"safe_report": "reviewer"}

logger = logging.getLogger(__name__)


# ---------- router ----------

def route_after_intake(state: PatientState) -> Literal["cleaning", "recommendation"]:
    """Data valid lanjut ke cleaning; data tidak valid langsung ke recommendation."""
    valid = state.get("is_valid")
    if valid is True:
        return "cleaning"
    if valid is False:
        return "recommendation"
    raise ValueError("intake harus menghasilkan is_valid berupa bool.")


def route_after_intake_loop(state: PatientState) -> Literal["cleaning", "repair", "recommendation"]:
    """Seperti route_after_intake, ditambah satu kesempatan perbaikan data.

    Repair hanya dicoba jika intake memberi repair_hints dan batas belum tercapai.
    """
    target = route_after_intake(state)
    if (
        target == "recommendation"
        and state.get("repair_hints")
        and state.get("repair_attempts", 0) < MAX_REPAIR_ROUNDS
    ):
        return "repair"
    return target


def route_after_evaluator(state: PatientState) -> Literal["simulation", "recommendation"]:
    """Simulasi lagi hanya jika evaluator memintanya dan batas putaran belum tercapai."""
    evaluation = state.get("evaluation")
    if not isinstance(evaluation, dict) or not isinstance(evaluation.get("needs_simulation"), bool):
        raise ValueError("evaluator harus menghasilkan evaluation.needs_simulation berupa bool.")
    if evaluation["needs_simulation"] and state.get("simulation_round", 0) < MAX_SIM_ROUNDS:
        return "simulation"
    return "recommendation"


def route_after_reviewer(state: PatientState) -> Literal["__end__", "report", "safe_report"]:
    """Lolos -> selesai; gagal -> revisi selama batas belum lewat; lalu safe_report."""
    passed = state.get("review_passed")
    if not isinstance(passed, bool):
        raise ValueError("reviewer harus menghasilkan review_passed berupa bool.")
    if passed:
        return END
    if state.get("review_round", 0) <= MAX_REVIEW_ROUNDS:
        return "report"
    return "safe_report"


# ---------- penghitung putaran (dipegang orkestrator) ----------

def _next(state: PatientState, field: str) -> int:
    return int(state.get(field) or 0) + 1


def count_repair(node: Node) -> Node:
    """Setiap kali repair berjalan: repair_attempts +1 dan iteration_count +1."""
    def wrapped(state: PatientState) -> PatientState:
        update = dict(node(state) or {})
        update["repair_attempts"] = _next(state, "repair_attempts")
        update["iteration_count"] = _next(state, "iteration_count")
        return update

    wrapped.__name__ = getattr(node, "__name__", "repair")
    return wrapped


def count_simulation(node: Node) -> Node:
    """Setiap kali simulation berjalan: simulation_round +1 dan iteration_count +1."""
    def wrapped(state: PatientState) -> PatientState:
        update = dict(node(state) or {})
        update["simulation_round"] = _next(state, "simulation_round")
        update["iteration_count"] = _next(state, "iteration_count")
        return update

    wrapped.__name__ = getattr(node, "__name__", "simulation")
    return wrapped


def count_review(node: Node) -> Node:
    """Setiap kali reviewer menolak laporan: review_round +1 (permintaan revisi)."""
    def wrapped(state: PatientState) -> PatientState:
        update = dict(node(state) or {})
        if update.get("review_passed") is False:
            update["review_round"] = _next(state, "review_round")
        return update

    wrapped.__name__ = getattr(node, "__name__", "reviewer")
    return wrapped


def count_revision(node: Node) -> Node:
    """report yang berjalan setelah ditolak reviewer adalah revisi: iteration_count +1."""
    def wrapped(state: PatientState) -> PatientState:
        update = dict(node(state) or {})
        if state.get("review_passed") is False:
            update["iteration_count"] = _next(state, "iteration_count")
        return update

    wrapped.__name__ = getattr(node, "__name__", "report")
    return wrapped


# ---------- pesan antaragen ----------

# Penerima tetap untuk node dengan edge biasa (bukan bersyarat) di graph loop.
STATIC_NEXT = {
    "repair": "intake", "cleaning": "classification", "classification": "triage",
    "triage": "evaluator", "simulation": "triage", "recommendation": "report",
    "report": "reviewer", "safe_report": USER,
}
REDUCED_FIELDS = ("simulation_results", "decision_history", "agent_messages")


def merge_update(state: PatientState, update: PatientState) -> PatientState:
    """State setelah update diterapkan, termasuk penggabungan field ber-reducer add."""
    merged = {**state, **update}
    for field in REDUCED_FIELDS:
        if field in update:
            merged[field] = list(state.get(field) or []) + list(update[field] or [])
    return merged


def next_node(name: str, merged: PatientState) -> str:
    """Node yang akan dituju setelah `name`, memakai router yang sama dengan graph."""
    if name == "intake":
        return route_after_intake_loop(merged)
    if name == "evaluator":
        return route_after_evaluator(merged)
    if name == "reviewer":
        target = route_after_reviewer(merged)
        return USER if target == END else target
    return STATIC_NEXT[name]


def with_messages(name: str, node: Node) -> Callable[[PatientState, RunnableConfig], PatientState]:
    """Jalankan node, lalu tambahkan satu pesan dari node ini ke penerimanya."""
    def wrapped(state: PatientState, config: RunnableConfig) -> PatientState:
        update = dict(node(state) or {})
        merged = merge_update(state, update)
        # Router yang menolak State rusak akan gagal lagi di graph; biarkan errornya di sana.
        try:
            receiver = next_node(name, merged)
        except ValueError:
            return update
        step = int((config or {}).get("metadata", {}).get("langgraph_step") or 0)
        update["agent_messages"] = [build_message(name, state, merged, receiver, step)]
        return update

    wrapped.__name__ = getattr(node, "__name__", name)
    return wrapped


# ---------- memuat node ----------

def load_node(name: str) -> Node:
    """Ambil fungsi <name>_node dari nodes/<modul>.py sesuai kontrak integrasi."""
    module_name = f"nodes.{NODE_MODULES.get(name, name)}"
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            raise RuntimeError(
                f"{module_name} belum tersedia. Merge PR anggota yang memilikinya "
                "atau berikan node pengganti lewat build_graph(nodes=...)."
            ) from exc
        raise  # Dependensi di dalam modul rusak: tampilkan penyebab aslinya.
    node = getattr(module, f"{name}_node", None)
    if not callable(node):
        raise RuntimeError(f"{module_name} harus menyediakan fungsi {name}_node(state).")
    return node


def _unavailable_node(name: str, reason: str) -> Node:
    """Penanda node yang belum di-merge. Gagal keras, tidak memalsukan hasil."""
    def node(state: PatientState) -> PatientState:
        raise RuntimeError(f"Node '{name}' belum terintegrasi: {reason}")

    node.__name__ = f"{name}_belum_tersedia"
    return node


def build_graph(
    nodes: Mapping[str, Node] | None = None,
    *,
    allow_missing: bool = False,
    loops: bool = False,
):
    """Rakit dan compile graph.

    nodes: node pengganti per nama (misalnya stub untuk pengujian). Node yang
    tidak diberikan diambil dari folder nodes/. allow_missing=True hanya untuk
    menggambar diagram sebelum semua PR masuk: node yang hilang diganti penanda
    yang menimbulkan error saat dijalankan.
    loops: True untuk graph siklik fase 7 (11 node, 3 loop).
    """
    names = NODE_NAMES + LOOP_NODE_NAMES if loops else NODE_NAMES
    chosen = dict(nodes or {})
    unknown = set(chosen) - set(names)
    if unknown:
        raise ValueError("Nama node tidak dikenal: " + ", ".join(sorted(unknown)))

    if loops and "triage" not in chosen:
        # Triage versi loop: membaca simulation_results dan mencatat decision_history.
        from nodes.triage import triage_loop_node

        chosen["triage"] = triage_loop_node

    placeholders = []
    for name in names:
        if name in chosen:
            continue
        try:
            chosen[name] = load_node(name)
        except RuntimeError as exc:
            if not allow_missing:
                raise
            placeholders.append(name)
            chosen[name] = _unavailable_node(name, str(exc))
    if placeholders:
        logger.info("Node belum terintegrasi (penanda): %s", ", ".join(placeholders))

    if loops:
        chosen["repair"] = count_repair(chosen["repair"])
        chosen["simulation"] = count_simulation(chosen["simulation"])
        chosen["reviewer"] = count_review(chosen["reviewer"])
        chosen["report"] = count_revision(chosen["report"])
        # Paling luar: penerima pesan dihitung dari State yang sudah memuat penghitung.
        for name in names:
            chosen[name] = with_messages(name, chosen[name])

    builder = StateGraph(PatientState)
    for name in names:
        builder.add_node(name, chosen[name])

    builder.add_edge(START, "intake")
    builder.add_edge("cleaning", "classification")
    builder.add_edge("classification", "triage")
    builder.add_edge("recommendation", "report")

    if not loops:
        builder.add_conditional_edges(
            "intake",
            route_after_intake,
            {"cleaning": "cleaning", "recommendation": "recommendation"},
        )
        builder.add_edge("triage", "recommendation")
        builder.add_edge("report", END)
        return builder.compile()

    builder.add_conditional_edges(
        "intake",
        route_after_intake_loop,
        {"cleaning": "cleaning", "repair": "repair", "recommendation": "recommendation"},
    )
    builder.add_edge("repair", "intake")                 # loop a
    builder.add_edge("triage", "evaluator")
    builder.add_conditional_edges(
        "evaluator",
        route_after_evaluator,
        {"simulation": "simulation", "recommendation": "recommendation"},
    )
    builder.add_edge("simulation", "triage")             # loop b
    builder.add_edge("report", "reviewer")
    builder.add_conditional_edges(
        "reviewer",
        route_after_reviewer,
        {END: END, "report": "report", "safe_report": "safe_report"},  # loop c
    )
    builder.add_edge("safe_report", END)
    return builder.compile()


# Graph 11 node lama (versi loop) untuk tes dan pembanding. Studio memakai
# agents/graph.py (langgraph.json). Membuat graph tidak menjalankan pasien.
graph = build_graph(loops=True)
