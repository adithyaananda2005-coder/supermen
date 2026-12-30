"""Agen Laporan (pemilik fungsi: Devina; chat_response: Adithya).

Kunjungan pertama: recommendation, report, reviewer. Jika reviewer menolak dan batas
belum lewat, Agen Laporan dikunjungi lagi (loop "revisi laporan", maks
MAX_REVIEW_ROUNDS): report lalu reviewer. Setelah batas: safe_report. Untuk pasien
dari chat, chat_response menyusun balasan sebelum graph selesai.
"""
from agents.base import USER, Step
from graph import route_after_reviewer

NAME = "laporan"


def make(functions, chat, loops: bool = True, messages: bool = True):
    def laporan(state, config=None):
        step = Step(NAME, state)
        if not (loops and state.get("review_passed") is False):
            step.run("recommendation", functions["recommendation"])
        step.run("report", functions["report"])
        if loops:
            step.run("reviewer", functions["reviewer"])
            target = route_after_reviewer(step.state)
            if target == "report":
                return step.finish(NAME, "report", config, messages)
            if target == "safe_report":
                step.run("safe_report", functions["safe_report"])
        if step.state.get("chat_mode") and chat is not None:
            step.run("chat_response", chat["chat_response"])
        return step.finish(USER, USER, config, messages)

    laporan.__name__ = NAME
    return laporan
