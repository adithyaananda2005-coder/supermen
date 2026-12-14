"""STUB pengujian orkestrasi. Bukan model AI, bukan validasi klinis, bukan saran medis.

Dipakai selama node Niken dan Devina belum di-merge ke branch ini.
Probabilitas di sini ditentukan manual agar setiap cabang graph bisa diuji.
"""
from schema import FEATURES, MAX_MISSING
from state import PatientState

STUB_PROBABILITIES = {
    "stub_low": 0.20,
    "stub_uncertain": 0.45,
    "stub_high": 0.80,
}
DEFAULT_STUB_PROBABILITY = 0.45


def _is_empty(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def intake_stub(state: PatientState) -> PatientState:
    """Hanya menghitung atribut kosong; tidak memeriksa rentang nilai klinis."""
    raw = state.get("raw_input") or {}
    missing = [name for name in FEATURES if _is_empty(raw.get(name))]
    if len(missing) > MAX_MISSING:
        return {
            "is_valid": False,
            "validation_notes": [f"STUB: {len(missing)} atribut kosong (maks {MAX_MISSING})."],
            "risk_category": "REVIEW",
            "probability_rf": None,
            "imputed_fields": [],
        }
    return {"is_valid": True, "validation_notes": ["STUB: lolos hitung atribut kosong."]}


def cleaning_stub(state: PatientState) -> PatientState:
    """Tidak meniru preprocessing Niken; hanya penanda node sudah dilewati."""
    return {"cleaned_input": {}, "imputed_fields": []}


def classification_stub(state: PatientState) -> PatientState:
    """Probabilitas buatan berdasarkan patient_id, BUKAN Random Forest."""
    pid = state.get("patient_id", "")
    return {"probability_rf": STUB_PROBABILITIES.get(pid, DEFAULT_STUB_PROBABILITY)}


def recommendation_stub(state: PatientState) -> PatientState:
    return {"recommendation": f"STUB: tujuan routing {state['risk_category']}."}


def report_stub(state: PatientState) -> PatientState:
    return {
        "report": f"STUB UJI ROUTING | {state.get('patient_id')} | "
        f"{state['risk_category']} | Bukan hasil model atau rekomendasi medis."
    }


STUB_NODES = {
    "intake": intake_stub,
    "cleaning": cleaning_stub,
    "classification": classification_stub,
    "recommendation": recommendation_stub,
    "report": report_stub,
}


def build_stub_graph():
    """Graph yang sama persis dengan graph asli, tetapi 5 node diganti STUB."""
    from graph import build_graph

    return build_graph(STUB_NODES)


def stub_raw_input() -> dict[str, object]:
    """Input lengkap 11 atribut (isi tidak penting untuk STUB)."""
    return {name: 1 for name in FEATURES}
