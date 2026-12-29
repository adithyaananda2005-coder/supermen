"""Kontrak data bersama. Perubahan field perlu disepakati ketiga anggota."""
from operator import add
from typing import Annotated, Literal, TypedDict

RiskCategory = Literal["LOW", "HIGH", "UNCERTAIN", "REVIEW"]
ConfidenceLevel = Literal["TINGGI", "SEDANG", "RENDAH"]
FinalStatus = Literal["SELESAI", "FALLBACK"]
MessageKind = Literal["request", "feedback", "decision", "info"]


# ---------- isi field loop (fase 7) ----------
# Semua angka di dalamnya dihitung kode atau model, tidak pernah oleh LLM.

class RepairHint(TypedDict):
    """Ditulis intake: satu nilai tidak valid yang mungkin bisa diperbaiki repair."""
    field: str        # nama atribut, salah satu schema.FEATURES
    value: object     # nilai asli dari raw_input
    reason: str       # mengapa tidak valid, mis. "di luar rentang 10-80"


class SecondOpinion(TypedDict):
    """Hanya informasi (putaran 2 simulasi); tidak ikut memutuskan kategori."""
    probability_lr: float
    category_lr: RiskCategory
    agrees: bool      # category_lr sama dengan kategori dari probability_rf


class SimulationResult(TypedDict):
    """Ditulis simulation: ringkasan satu putaran uji ketahanan prediksi."""
    round: int                        # 1 atau 2
    method: str                       # mis. "gangguan_50+imputasi", "gangguan_200"
    n_scenarios: int
    p_min: float
    p_max: float
    flip_rate: float                  # porsi skenario yang kategorinya beda dari kategori p
    category_counts: dict[str, int]   # {"LOW": n, "UNCERTAIN": n, "HIGH": n}
    seed: int                         # schema.SIM_SEED agar hasil bisa diulang
    second_opinion: SecondOpinion | None


class Evaluation(TypedDict):
    """Ditulis evaluator: penilaian keyakinan atas prediksi Random Forest."""
    margin: float                 # jarak probability_rf ke ambang terdekat (0.30/0.60)
    vote_fraction: float | None   # porsi pohon yang memilih kelas 1
    se: float | None              # galat baku rata-rata hutan
    imputed_key: list[str]        # anggota schema.KEY_FEATURES yang diimputasi
    needs_simulation: bool        # rekomendasi evaluator; batas putaran ditegakkan graph
    converged: bool
    reasons: list[str]            # alasan yang bisa dibaca manusia


class Decision(TypedDict):
    """Ditulis triage: satu keputusan kategori per putaran."""
    round: int                    # 0 = keputusan awal, 1-2 = setelah simulasi ke-n
    category: RiskCategory
    probability: float            # probability_rf (tidak pernah diubah loop)
    basis: str                    # dasar keputusan


class AgentMessage(TypedDict):
    """Pesan antaragen. Ditulis pembungkus di graph.py dari template agent_messages.py.

    Teks dibuat kode tanpa LLM; setiap angka di teks berasal dari `data`,
    dan `data` disalin dari State.
    """
    step: int                 # langkah graph (1..n), sama dengan posisi node di jalur
    round: int                # putaran loop agen pengirim; 0 = belum ada putaran
    sender: str               # nama node pengirim
    receiver: str             # node yang benar-benar dituju berikutnya, atau "pengguna"
    kind: MessageKind
    text: str
    data: dict[str, float | int | str | None]


class PatientState(TypedDict, total=False):
    # total=False: input awal belum memiliki semua hasil node.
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

    # ---------- loop perbaikan data (fase 7) ----------
    repair_hints: list[RepairHint]          # penulis: intake | pembaca: router, repair
    repair_log: list[str]                   # penulis: repair | pembaca: report, chat, web
    repair_attempts: int                    # penulis: graph (penghitung) | pembaca: router

    # ---------- loop keyakinan (fase 7) ----------
    evaluation: Evaluation                  # penulis: evaluator | pembaca: router, triage, report
    confidence: ConfidenceLevel             # penulis: evaluator | pembaca: recommendation, report, reviewer
    simulation_round: int                   # penulis: graph (penghitung) | pembaca: router, evaluator
    # Reducer add: setiap node menambahkan item baru, bukan menimpa seluruh list.
    simulation_results: Annotated[list[SimulationResult], add]   # penulis: simulation
    decision_history: Annotated[list[Decision], add]             # penulis: triage

    # ---------- loop kritik laporan (fase 7) ----------
    review_notes: list[str]                 # penulis: reviewer | pembaca: report (revisi), web
    review_passed: bool                     # penulis: reviewer | pembaca: router
    review_round: int                       # penulis: graph (penghitung) | pembaca: router
    final_status: FinalStatus               # penulis: reviewer / safe_report | pembaca: main, chat, web

    # ---------- semua loop ----------
    iteration_count: int                    # penulis: graph (penghitung) | pembaca: main, web, tes
    # Percakapan antaragen (reducer add). Penulis: graph (pembungkus), hanya pada graph loop.
    # Pembaca: main --messages, chat, denah rumah sakit di Konsultasi, tes.
    agent_messages: Annotated[list[AgentMessage], add]
