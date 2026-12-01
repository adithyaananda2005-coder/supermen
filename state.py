"""Kontrak data bersama. Perubahan field perlu disepakati ketiga anggota."""
from typing import Literal, TypedDict

RiskCategory = Literal["LOW", "HIGH", "UNCERTAIN", "REVIEW"]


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

