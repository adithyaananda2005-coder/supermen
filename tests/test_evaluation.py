"""Uji evaluator dan simulation (Niken) dengan Random Forest asli.

Node Devina (repair, reviewer, safe_report) memakai STUB dari tests/stubs.py,
jadi tes ini berdiri sendiri di branch Niken.
"""
from unittest.mock import patch

import pytest

import nodes.simulation as simulation
from graph import build_graph
from main import P001, run_case
from nodes.cleaning import MODEL_PATH
from nodes.evaluator import evaluator_node, margin_of
from schema import FLIP_STABLE, FLIP_UNSTABLE, MAX_SIM_ROUNDS, NEAR_BAND, SIM_SEED
from tests.stubs import LOOP_STUB_NODES

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="Model belum dilatih (train_model.py).")

# Pasien dekat ambang: data uji indeks 282 (probabilitas 0.6107, ambang 0.60).
UJI_282 = {
    "patient_id": "UJI-282",
    "raw_input": {
        "age": 42, "anaemia": 0, "creatinine_phosphokinase": 64, "diabetes": 0,
        "ejection_fraction": 30, "high_blood_pressure": 0, "platelets": 215000,
        "serum_creatinine": 3.8, "serum_sodium": 128, "sex": 1, "smoking": 1,
    },
}
P001_IMPUTED = {
    "patient_id": "P001-IMPUTASI",
    "raw_input": {**P001["raw_input"], "ejection_fraction": None, "serum_creatinine": None},
}


def niken_graph():
    """Graph loop: evaluator dan simulation asli, node Devina masih STUB."""
    others = {k: v for k, v in LOOP_STUB_NODES.items() if k not in ("evaluator", "simulation")}
    return build_graph(others, loops=True)


def run(case):
    return run_case(niken_graph(), {**case, "raw_input": dict(case["raw_input"])})


@pytest.fixture(scope="module")
def results():
    return {case["patient_id"]: run(case) for case in (P001, UJI_282, P001_IMPUTED)}


# ---------- evaluator ----------

def test_margin_ke_ambang_terdekat():
    assert margin_of(0.8572) == pytest.approx(0.2572)
    assert margin_of(0.31) == pytest.approx(0.01)
    assert margin_of(0.45) == pytest.approx(0.15)


def test_p001_yakin_tanpa_simulasi(results):
    final, visited = results["P001"]
    assert round(final["probability_rf"], 4) == 0.8572 and final["risk_category"] == "HIGH"
    assert "simulation" not in visited
    evaluation = final["evaluation"]
    assert evaluation["needs_simulation"] is False and evaluation["converged"] is True
    assert evaluation["vote_fraction"] == 0.915          # 183 dari 200 pohon memilih DEATH_EVENT=1
    assert evaluation["se"] is not None and evaluation["imputed_key"] == []
    assert final["confidence"] == "TINGGI"


def test_evaluator_tidak_mengubah_probabilitas_atau_kategori():
    update = evaluator_node({"probability_rf": 0.31, "cleaned_input": {}, "imputed_fields": []})
    assert set(update) == {"evaluation", "confidence"}
    assert update["evaluation"]["needs_simulation"] is True          # margin 0.01 < NEAR_BAND
    assert f"< {NEAR_BAND}" in update["evaluation"]["reasons"][0]


@pytest.mark.parametrize("flip, rounds, needs, converged, confidence", [
    (FLIP_STABLE - 0.01, 1, False, True, "SEDANG"),      # konvergen: stabil
    (FLIP_UNSTABLE, 1, False, True, "RENDAH"),           # konvergen: jelas tidak stabil
    (0.20, 1, True, False, "SEDANG"),                    # ambigu: minta putaran 2
    (0.20, MAX_SIM_ROUNDS, False, False, "RENDAH"),      # ambigu di batas: berhenti
])
def test_evaluator_setelah_simulasi(flip, rounds, needs, converged, confidence):
    update = evaluator_node({
        "probability_rf": 0.45, "cleaned_input": {}, "imputed_fields": [],
        "simulation_round": rounds, "simulation_results": [{"flip_rate": flip}],
    })
    evaluation = update["evaluation"]
    assert (evaluation["needs_simulation"], evaluation["converged"], update["confidence"]) == (
        needs, converged, confidence)


# ---------- skenario 3: pasien dekat ambang (data uji indeks 282) ----------

def test_skenario3_dekat_ambang_dua_putaran_high_tidak_turun(results):
    final, visited = results["UJI-282"]
    assert round(final["probability_rf"], 4) == 0.6107           # angka model tidak diubah loop
    assert visited.count("simulation") == final["simulation_round"] == 2
    assert [r["method"] for r in final["simulation_results"]] == ["gangguan_50", "gangguan_200"]
    assert [r["n_scenarios"] for r in final["simulation_results"]] == [50, 200]
    assert {d["category"] for d in final["decision_history"]} == {"HIGH"}   # HIGH tidak pernah turun
    assert final["risk_category"] == "HIGH" and final["confidence"] == "RENDAH"


def test_skenario3_alasan_awal_margin_dan_suara_pohon():
    seen = []

    def spy(state):
        update = evaluator_node(state)
        seen.append(update["evaluation"]["reasons"])
        return update

    others = {k: v for k, v in LOOP_STUB_NODES.items() if k not in ("evaluator", "simulation")}
    run_case(build_graph({**others, "evaluator": spy}, loops=True),
             {**UJI_282, "raw_input": dict(UJI_282["raw_input"])})
    assert "margin 0.011" in seen[0][0]
    assert "suara pohon terbelah" in seen[0][1]


def test_skenario3_logreg_hanya_putaran_dua(results):
    final, _ = results["UJI-282"]
    first, second = final["simulation_results"]
    assert first["second_opinion"] is None
    assert set(second["second_opinion"]) == {"probability_lr", "category_lr", "agrees"}


# ---------- skenario 4: P001 dengan EF dan kreatinin kosong ----------

def test_skenario4_imputasi_atribut_kunci_masuk_simulasi(results):
    final, visited = results["P001-IMPUTASI"]
    assert round(final["probability_rf"], 4) == 0.3577 and final["risk_category"] == "UNCERTAIN"
    assert final["imputed_fields"] == ["ejection_fraction", "serum_creatinine"]
    assert "simulation" in visited
    first = final["simulation_results"][0]
    assert first["method"] == "gangguan_50+imputasi"
    assert first["n_scenarios"] == 50 + 3 ** 2                  # Q1/median/Q3 untuk 2 atribut
    assert sum(first["category_counts"].values()) == first["n_scenarios"]
    assert first["p_min"] <= final["probability_rf"] <= first["p_max"]


def test_skenario_imputasi_memakai_kuartil_data_latih():
    stats = simulation.train_stats()
    frame = simulation.imputation_scenarios(
        {**{k: float(v) for k, v in P001["raw_input"].items()}, "ejection_fraction": float("nan")},
        ["ejection_fraction"])
    assert sorted(frame["ejection_fraction"]) == sorted(
        [stats["ejection_fraction"][q] for q in ("q1", "median", "q3")])


# ---------- batas putaran, seed, dan LogReg ----------

def test_batas_dua_putaran_walau_evaluator_selalu_minta():
    def greedy(state):
        update = evaluator_node(state)
        update["evaluation"]["needs_simulation"] = True
        return update

    others = {k: v for k, v in LOOP_STUB_NODES.items() if k not in ("evaluator", "simulation")}
    final, visited = run_case(build_graph({**others, "evaluator": greedy}, loops=True),
                              {**UJI_282, "raw_input": dict(UJI_282["raw_input"])})
    assert visited.count("simulation") == MAX_SIM_ROUNDS


def test_seed_deterministik_dan_putaran_berbeda():
    state = {"probability_rf": 0.6107, "raw_input": dict(UJI_282["raw_input"])}
    one = simulation.simulate(state, 1)
    assert one == simulation.simulate(state, 1)                 # diulang: hasil sama persis
    assert one["seed"] == SIM_SEED == 42
    assert simulation.simulate(state, 2)["category_counts"] != one["category_counts"]


def test_logreg_tidak_ikut_memutuskan():
    def opposite(row, base_category):
        return {"probability_lr": 0.01, "category_lr": "LOW", "agrees": False}

    normal, _ = run(UJI_282)
    with patch.object(simulation, "second_opinion", opposite):
        disagree, _ = run(UJI_282)
    assert disagree["simulation_results"][1]["second_opinion"]["agrees"] is False
    for field in ("risk_category", "confidence", "decision_history", "evaluation"):
        assert disagree[field] == normal[field], field
