"""Orkestrasi Supermen: enam node LangGraph berbagi satu PatientState."""
import logging
from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Literal

from langgraph.graph import END, START, StateGraph

from state import PatientState

Node = Callable[[PatientState], PatientState]
NODE_NAMES = ("intake", "cleaning", "classification", "triage", "recommendation", "report")

logger = logging.getLogger(__name__)


def route_after_intake(state: PatientState) -> Literal["cleaning", "recommendation"]:
    """Data valid lanjut ke cleaning; data tidak valid langsung ke recommendation."""
    valid = state.get("is_valid")
    if valid is True:
        return "cleaning"
    if valid is False:
        return "recommendation"
    raise ValueError("intake harus menghasilkan is_valid berupa bool.")


def load_node(name: str) -> Node:
    """Ambil fungsi <name>_node dari nodes/<name>.py sesuai kontrak integrasi."""
    module_name = f"nodes.{name}"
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


def build_graph(nodes: Mapping[str, Node] | None = None, *, allow_missing: bool = False):
    """Rakit dan compile graph.

    nodes: node pengganti per nama (misalnya stub untuk pengujian). Node yang
    tidak diberikan diambil dari folder nodes/. allow_missing=True hanya untuk
    menggambar diagram sebelum semua PR masuk: node yang hilang diganti penanda
    yang menimbulkan error saat dijalankan.
    """
    chosen = dict(nodes or {})
    unknown = set(chosen) - set(NODE_NAMES)
    if unknown:
        raise ValueError("Nama node tidak dikenal: " + ", ".join(sorted(unknown)))

    placeholders = []
    for name in NODE_NAMES:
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

    builder = StateGraph(PatientState)
    for name in NODE_NAMES:
        builder.add_node(name, chosen[name])

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"cleaning": "cleaning", "recommendation": "recommendation"},
    )
    builder.add_edge("cleaning", "classification")
    builder.add_edge("classification", "triage")
    builder.add_edge("triage", "recommendation")
    builder.add_edge("recommendation", "report")
    builder.add_edge("report", END)
    return builder.compile()


# Objek yang dibaca LangSmith Studio (langgraph.json -> ./graph.py:graph).
# Membuat graph tidak menjalankan pasien dan tidak memuat model.
graph = build_graph(allow_missing=True)
