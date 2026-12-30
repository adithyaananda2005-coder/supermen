"""Agen Data (pemilik fungsi: Niken). Memanggil cleaning_node: imputasi dan penyiapan data."""
from agents.base import Step

NAME = "data"


def make(functions, messages: bool = True):
    def data(state, config=None):
        step = Step(NAME, state)
        step.run("cleaning", functions["cleaning"])
        return step.finish("prediksi", "classification", config, messages)

    data.__name__ = NAME
    return data
