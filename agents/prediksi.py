"""Agen Prediksi (pemilik fungsi: Niken). Memanggil classification_node (Random Forest)."""
from agents.base import Step

NAME = "prediksi"


def make(functions, messages: bool = True):
    def prediksi(state, config=None):
        step = Step(NAME, state)
        step.run("classification", functions["classification"])
        return step.finish("triase", "triage", config, messages)

    prediksi.__name__ = NAME
    return prediksi
