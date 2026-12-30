"""State bersama graph 6 agen: PatientState (state.py) + field percakapan (chat_graph.py).

state.py tidak diubah. Field ber-reducer di sini memakai extend_or_reset, bukan `add`:
Agen Penerima mengosongkan hasil pasien sebelumnya ketika pasien baru masuk pada thread
yang sama (chat dengan checkpointer), sehingga pasien kedua tidak mewarisi
simulation_results, decision_history, agent_messages, atau supermen_path pasien pertama.
"""
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from state import (
    AgentMessage, ConfidenceLevel, Decision, Evaluation, FinalStatus, RepairHint,
    RiskCategory, SimulationResult,
)


class Reset(list):
    """Nilai list yang MENGGANTI isi field (bukan ditambahkan)."""


def extend_or_reset(old: list | None, new: list | None) -> list:
    if isinstance(new, Reset):
        return list(new)
    return list(old or []) + list(new or [])


class SupermenState(TypedDict, total=False):
    # ---------- pasien (sama dengan state.PatientState) ----------
    patient_id: str
    raw_input: dict[str, object]
    is_valid: bool
    validation_notes: list[str]
    cleaned_input: dict[str, float]
    imputed_fields: list[str]
    probability_rf: float | None
    risk_category: RiskCategory
    recommendation: str
    report: str
    repair_hints: list[RepairHint]
    repair_log: list[str]
    repair_attempts: int
    evaluation: Evaluation
    confidence: ConfidenceLevel
    simulation_round: int
    simulation_results: Annotated[list[SimulationResult], extend_or_reset]
    decision_history: Annotated[list[Decision], extend_or_reset]
    review_notes: list[str]
    review_passed: bool
    review_round: int
    final_status: FinalStatus
    iteration_count: int
    agent_messages: Annotated[list[AgentMessage], extend_or_reset]

    # ---------- percakapan (sama dengan chat_graph.ChatState) ----------
    messages: Annotated[list[AnyMessage], add_messages]
    collected_input: dict[str, Any]
    message_kind: str
    question_topic: str | None
    missing_asked: bool
    patient_count: int

    # ---------- orkestrasi 6 agen ----------
    # Fungsi lama yang dijalankan untuk pasien ini, berurutan (intake, cleaning, ...).
    # Sama dengan jalur graph 11 node lama; dipakai kartu hasil, demo, dan tes.
    supermen_path: Annotated[list[str], extend_or_reset]
    chat_mode: bool          # pasien berasal dari pesan chat (Agen Laporan membalas)
    reply_done: bool         # Agen Penerima sudah membalas pesan non-pasien -> selesai
    repair_pending: bool     # Agen Penerima akan dikunjungi lagi untuk perbaikan data
    next_agent: str          # tujuan berikutnya yang diputuskan agen (dibaca route_next)


REDUCED_FIELDS = ("simulation_results", "decision_history", "agent_messages", "supermen_path", "messages")

# Nilai kosong hasil pasien, ditulis Agen Penerima saat pasien baru masuk pada thread
# yang sudah berisi pasien sebelumnya. Nilai dipilih agar setara dengan "tidak ada"
# bagi node lama (mis. imputed_fields [] sama dengan default .get(..., [])).
PATIENT_RESET: dict[str, Any] = {
    "is_valid": None, "validation_notes": [], "cleaned_input": None, "imputed_fields": [],
    "probability_rf": None, "risk_category": None, "recommendation": None, "report": None,
    "repair_hints": [], "repair_log": [], "repair_attempts": 0,
    "evaluation": None, "confidence": None, "simulation_round": 0,
    "review_notes": [], "review_passed": None, "review_round": 0, "final_status": None,
    "iteration_count": 0, "repair_pending": False,
}
RESET_LISTS = ("simulation_results", "decision_history", "agent_messages", "supermen_path")
