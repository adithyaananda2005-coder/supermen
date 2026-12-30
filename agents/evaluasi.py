"""Agen Evaluasi (pemilik fungsi: Niken). Memanggil evaluator_node, dan bila keyakinan
belum cukup juga simulation_node pada langkah yang sama, lalu kembali ke Agen Triase
(loop "uji ulang simulasi", maks MAX_SIM_ROUNDS putaran)."""
from agents.base import Step
from graph import route_after_evaluator

NAME = "evaluasi"


def make(functions, messages: bool = True):
    def evaluasi(state, config=None):
        step = Step(NAME, state)
        step.run("evaluator", functions["evaluator"])
        if route_after_evaluator(step.state) == "simulation":
            step.run("simulation", functions["simulation"])
            return step.finish("triase", "triage", config, messages)
        return step.finish("laporan", "recommendation", config, messages)

    evaluasi.__name__ = NAME
    return evaluasi
