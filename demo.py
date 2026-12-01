"""STUB uji routing: tidak memvalidasi klinis, melatih model, atau memberi saran medis."""
from graph import build_graph
from state import PatientState

# Probabilitas sengaja ditentukan untuk menguji cabang, bukan hasil Random Forest.
DEMO_CASES = {
    "stub_low": (True, 0.20),
    "stub_high": (True, 0.80),
    "stub_uncertain": (True, 0.45),
    "stub_review": (False, None),
}


def build_demo_graph():
    def intake_stub(state: PatientState) -> PatientState:
        case = state.get("patient_id", "")
        if case not in DEMO_CASES:
            raise ValueError("Pilih patient_id dari DEMO_CASES untuk mode STUB.")
        valid, _ = DEMO_CASES[case]
        result: PatientState = {
            "is_valid": valid,
            "validation_notes": ["STUB: validitas ditetapkan oleh skenario pengujian."],
            "probability_rf": None,
            "imputed_fields": [],
        }
        if not valid:
            result["risk_category"] = "REVIEW"
        return result

    def cleaning_stub(state: PatientState) -> PatientState:
        # Tidak meniru preprocessing Niken; hanya penanda node sudah dilewati.
        return {"cleaned_input": {}, "imputed_fields": []}

    def classification_stub(state: PatientState) -> PatientState:
        return {"probability_rf": DEMO_CASES[state["patient_id"]][1]}

    def recommendation_stub(state: PatientState) -> PatientState:
        return {"recommendation": f"STUB: tujuan routing {state['risk_category']}."}

    def report_stub(state: PatientState) -> PatientState:
        return {
            "report": f"STUB UJI ROUTING | {state['patient_id']} | "
            f"{state['risk_category']} | Bukan hasil model atau rekomendasi medis."
        }

    return build_graph({
        "intake": intake_stub,
        "cleaning": cleaning_stub,
        "classification": classification_stub,
        "recommendation": recommendation_stub,
        "report": report_stub,
    })


# LangSmith Studio mengimpor objek ini; tidak menjalankan pasien saat import.
demo_graph = build_demo_graph()
