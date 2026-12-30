"""Agen Penerima (pemilik fungsi: Devina untuk intake/repair, Adithya untuk bagian chat).

Memanggil fungsi lama tanpa mengubahnya:
- pesan chat: chat_intake, lalu general_answer / out_of_scope / ask_missing (selesai)
  atau patient_input + intake;
- data dict (raw_input, CLI/web/3D): intake langsung, tanpa LLM;
- kunjungan ulang (loop "perbaikan data"): repair lalu intake.
"""
from langchain_core.messages import HumanMessage

from agents.base import USER, Step
from agents.state import PATIENT_RESET, RESET_LISTS, Reset
from chat_graph import patient_input, route_after_chat_intake
from graph import route_after_intake_loop

NAME = "penerima"


def _new_chat_message(state) -> bool:
    messages = state.get("messages") or []
    return bool(messages) and isinstance(messages[-1], HumanMessage)


def _has_previous_patient(state) -> bool:
    return state.get("risk_category") is not None or bool(state.get("supermen_path"))


def _reset(step: Step) -> None:
    step.set(**PATIENT_RESET, **{field: Reset() for field in RESET_LISTS})


def target(state) -> str:
    """Ulang diri sendiri (perbaikan data), Data (valid), atau Laporan (tidak valid)."""
    if state.get("repair_pending"):
        return NAME
    valid = state.get("is_valid")
    if valid is True:
        return "data"
    if valid is False:
        return "laporan"
    raise ValueError("intake harus menghasilkan is_valid berupa bool.")


def make(functions, chat, loops: bool = True, messages: bool = True):
    def penerima(state, config=None):
        step = Step(NAME, state)
        if state.get("repair_pending"):
            step.set(repair_pending=False)
            step.run("repair", functions["repair"])
            step.run("intake", functions["intake"])
        elif _new_chat_message(state):
            step.set(chat_mode=True, reply_done=False)
            step.run("chat_intake", chat["chat_intake"])
            branch = route_after_chat_intake(step.state)
            if branch != "run_supermen":
                step.run(branch, chat[branch])
                step.set(reply_done=True)
                return step.finish(USER, USER, config, messages)
            if _has_previous_patient(state):
                _reset(step)
            step.set(**patient_input(step.state))
            step.run("intake", functions["intake"])
        else:
            if _has_previous_patient(state):
                _reset(step)
            step.set(chat_mode=False, reply_done=False)
            step.run("intake", functions["intake"])
        if loops and route_after_intake_loop(step.state) == "repair":
            step.set(repair_pending=True)
        receiver = target(step.state)
        first = {"penerima": "repair", "data": "cleaning", "laporan": "recommendation"}[receiver]
        return step.finish(receiver, first, config, messages)

    penerima.__name__ = NAME
    return penerima
