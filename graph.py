"""Orkestrasi Adithya; implementasi node lain disuntikkan saat graph dibuat."""
from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Literal

from langgraph.graph import END, START, StateGraph

from nodes.triage import triage_node
from state import PatientState

Node = Callable[[PatientState], PatientState]
TEAM_NODES = ("intake", "cleaning", "classification", "recommendation", "report")


def route_after_intake(state: PatientState) -> Literal["cleaning", "recommendation"]:
    """Data invalid tidak boleh melewati preprocessing dan model."""
    valid = state.get("is_valid")
    if valid is True:
        return "cleaning"
    if valid is False:
        return "recommendation"
    raise ValueError("intake harus menghasilkan is_valid berupa bool.")


def build_graph(team_nodes: Mapping[str, Node]):
    """Bangun graph yang sama untuk node asli maupun stub pengujian."""
    missing = set(TEAM_NODES) - team_nodes.keys()
    if missing:
        raise ValueError("Node belum tersedia: " + ", ".join(sorted(missing)))

    builder = StateGraph(PatientState)
    for name in TEAM_NODES:
        builder.add_node(name, team_nodes[name])
    builder.add_node("triage", triage_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake", route_after_intake,
        {"cleaning": "cleaning", "recommendation": "recommendation"},
    )
    builder.add_edge("cleaning", "classification")
    builder.add_edge("classification", "triage")
    builder.add_edge("triage", "recommendation")
    builder.add_edge("recommendation", "report")
    builder.add_edge("report", END)
    return builder.compile()


def build_live_graph():
    """Muat node anggota. Jangan mengganti node yang belum ada dengan stub."""
    implementations: dict[str, Node] = {}
    for name in TEAM_NODES:
        module_name = f"nodes.{name}"
        try:
            module = import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name == module_name:
                raise RuntimeError(
                    f"{module_name} belum tersedia. Integrasikan pekerjaan Niken/Devina; "
                    "gunakan --demo hanya untuk uji routing."
                ) from exc
            raise
        node = getattr(module, f"{name}_node", None)
        if not callable(node):
            raise RuntimeError(f"{module_name} harus menyediakan {name}_node(state).")
        implementations[name] = node
    return build_graph(implementations)
