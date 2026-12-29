"""Uji loop kritik laporan (Devina): reviewer tanpa LLM, revisi report, safe_report."""
import pytest

from graph import build_graph
from main import P001, run_case
from nodes.cleaning import MODEL_PATH
from nodes.recommendation import LOW_CONFIDENCE_NOTE, recommendation_node
from nodes.report import report_node
from nodes.reviewer import review, reviewer_node, safe_report_node
from schema import MAX_REVIEW_ROUNDS
from tests.stubs import LOOP_STUB_NODES

needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="Model belum dilatih (train_model.py).")


def state_for(category="HIGH", probability=0.8572, **extra):
    state = {
        "patient_id": "SIM-TEST", "is_valid": category != "REVIEW", "validation_notes": ["ok"],
        "imputed_fields": [], "probability_rf": None if category == "REVIEW" else probability,
        "risk_category": category, **extra,
    }
    state.update(recommendation_node(state))
    state.update(report_node(state))
    return state


# ---------- reviewer ----------

@pytest.mark.parametrize("category", ["LOW", "UNCERTAIN", "HIGH", "REVIEW"])
def test_laporan_dari_report_node_selalu_lolos(category):
    state = state_for(category, {"LOW": 0.2, "UNCERTAIN": 0.45, "HIGH": 0.8572}.get(category))
    update = reviewer_node(state)
    assert update == {"review_passed": True, "review_notes": [], "final_status": "SELESAI"}


@pytest.mark.parametrize("change, expected", [
    (("Kategori Risiko    : HIGH", "Kategori Risiko    : LOW"), "kategori di laporan (LOW)"),
    (("85.72%", "58.72%"), "probabilitas di laporan (58.72%)"),
    (("SIM-TEST", "SIM-LAIN"), "ID pasien SIM-TEST"),
    (("bukan alat diagnosis", "alat bantu"), "penafian"),
    (("REKOMENDASI\n", "REKOMENDASI\nMinum obat 5 mg setiap pagi.\n"), "saran obat/dosis"),
])
def test_reviewer_menemukan_kesalahan(change, expected):
    state = state_for()
    state["report"] = state["report"].replace(*change)
    notes = review(state["report"], state)
    assert any(expected in note for note in notes), notes
    assert reviewer_node(state)["review_passed"] is False


def test_reviewer_memeriksa_keyakinan_dan_repair_log():
    state = state_for(confidence="RENDAH", evaluation={"margin": 0.01, "reasons": []},
                      simulation_results=[], repair_log=["ejection_fraction: 0.2 -> 20 (x)"])
    assert reviewer_node(state)["review_passed"] is True
    assert "Keyakinan          : RENDAH" in state["report"]
    assert LOW_CONFIDENCE_NOTE in state["report"]
    missing = {**state, "report": state["report"].replace("ejection_fraction: 0.2 -> 20 (x)", "")}
    assert any("perbaikan data" in n for n in review(missing["report"], missing))


def test_rekomendasi_keyakinan_rendah_hanya_di_graph_loop():
    linear = recommendation_node({"risk_category": "HIGH"})["recommendation"]
    assert LOW_CONFIDENCE_NOTE not in linear
    low = recommendation_node({"risk_category": "HIGH", "confidence": "RENDAH"})["recommendation"]
    assert low == linear + " " + LOW_CONFIDENCE_NOTE
    review_case = recommendation_node({"risk_category": "REVIEW", "confidence": "RENDAH"})
    assert LOW_CONFIDENCE_NOTE not in review_case["recommendation"]


def test_safe_report_dari_state_dan_fallback():
    state = state_for(review_notes=["kategori salah"])
    update = safe_report_node(state)
    assert update["final_status"] == "FALLBACK"
    assert "SIM-TEST" in update["report"] and "HIGH" in update["report"] and "85.72%" in update["report"]
    assert "- kategori salah" in update["report"]
    assert "bukan alat diagnosis" in update["report"]


def test_revisi_mencatat_catatan_reviewer():
    state = state_for(review_passed=False, review_round=1, review_notes=["kategori salah"])
    assert "REVISI LAPORAN KE-1\n- diperbaiki: kategori salah" in state["report"]


# ---------- skenario 7 dan 8 dengan reviewer asli ----------

def niken_stub_nodes():
    return {k: v for k, v in LOOP_STUB_NODES.items() if k in ("evaluator", "simulation")}


def faulty_report(wrong_times: int):
    """report_node asli, tetapi kategori ditulis salah pada `wrong_times` pemanggilan pertama."""
    calls = []

    def node(state):
        update = report_node(state)
        calls.append(state.get("review_notes"))
        if len(calls) <= wrong_times:
            update["report"] = update["report"].replace("Kategori Risiko    : HIGH", "Kategori Risiko    : LOW")
        return update

    return node, calls


@needs_model
def test_skenario7_laporan_terus_salah_berakhir_safe_report():
    report, calls = faulty_report(wrong_times=99)
    final, visited = run_case(build_graph({**niken_stub_nodes(), "report": report}, loops=True), dict(P001))
    assert visited.count("report") == MAX_REVIEW_ROUNDS + 1         # laporan awal + 2 revisi
    assert visited[-2:] == ["reviewer", "safe_report"]
    assert final["final_status"] == "FALLBACK"
    assert "LAPORAN AMAN" in final["report"] and "HIGH" in final["report"]
    assert any("kategori di laporan (LOW)" in n for n in final["review_notes"])
    assert calls[0] is None and calls[1]                            # revisi menerima review_notes


@needs_model
def test_skenario8_salah_sekali_lolos_di_revisi_pertama():
    report, calls = faulty_report(wrong_times=1)
    final, visited = run_case(build_graph({**niken_stub_nodes(), "report": report}, loops=True), dict(P001))
    assert visited[-4:] == ["report", "reviewer", "report", "reviewer"]
    assert final["review_round"] == 1 and final["review_passed"] is True
    assert final["final_status"] == "SELESAI"
    assert "REVISI LAPORAN KE-1" in final["report"]
    assert "Kategori Risiko    : HIGH" in final["report"]
