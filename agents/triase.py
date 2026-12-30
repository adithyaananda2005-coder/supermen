"""Agen Triase (pemilik: Adithya). Memanggil triage_node (graph tanpa loop) atau
triage_loop_node (graph loop: membaca hasil uji ulang simulasi)."""
from agents.base import Step

NAME = "triase"


def make(functions, loops: bool = True, messages: bool = True):
    def triase(state, config=None):
        step = Step(NAME, state)
        step.run("triage", functions["triage"])
        if loops:
            return step.finish("evaluasi", "evaluator", config, messages)
        return step.finish("laporan", "recommendation", config, messages)

    triase.__name__ = NAME
    return triase
