"""Uji loop perbaikan data (Devina): intake menulis repair_hints, repair mengonversi satuan.

Node Niken (evaluator, simulation) memakai STUB dari tests/stubs.py, jadi tes ini
berdiri sendiri di branch Devina.
"""
import pytest

from graph import build_graph
from main import P001, P_INVALID, run_case
from nodes.cleaning import MODEL_PATH
from nodes.intake import intake_node
from nodes.repair import convert, repair_node
from tests.stubs import LOOP_STUB_NODES

needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="Model belum dilatih (train_model.py).")


def devina_graph():
    """Graph loop: node Devina asli, evaluator dan simulation masih STUB."""
    niken = {k: v for k, v in LOOP_STUB_NODES.items() if k in ("evaluator", "simulation")}
    return build_graph(niken, loops=True)


def case(patient_id, **raw):
    return {"patient_id": patient_id, "raw_input": {**P001["raw_input"], **raw}}


# ---------- intake: repair_hints ----------

def test_intake_valid_tanpa_petunjuk():
    # Graph linear: field repair_hints tidak ditulis sama sekali (kontrak lama tetap).
    assert "repair_hints" not in intake_node(case("P001"))
    # Setelah repair: petunjuk lama dikosongkan.
    after_repair = {**case("P001"), "repair_hints": [{"field": "ejection_fraction"}]}
    assert intake_node(after_repair)["repair_hints"] == []


@pytest.mark.parametrize("field, value", [("ejection_fraction", 0.20), ("serum_creatinine", 168)])
def test_intake_memberi_petunjuk_untuk_satuan_yang_jelas_salah(field, value):
    result = intake_node(case("X", **{field: value}))
    assert result["is_valid"] is False and result["risk_category"] == "REVIEW"
    assert [(h["field"], h["value"]) for h in result["repair_hints"]] == [(field, value)]
    assert "tampaknya" in result["repair_hints"][0]["reason"]


@pytest.mark.parametrize("raw", [
    {"ejection_fraction": 95},                               # bukan pecahan: tidak ada aturan
    {"serum_creatinine": 2000},                              # 2000/88.4 > 10: bukan umol/L wajar
    {"ejection_fraction": 0.20, "sex": 2},                   # ada error lain yang tidak bisa diperbaiki
    {"ejection_fraction": 0.20, "age": None, "platelets": None, "serum_sodium": None},  # 3 kosong
])
def test_intake_tanpa_petunjuk_jika_tidak_semua_error_bisa_diperbaiki(raw):
    result = intake_node(case("X", **raw))
    assert result["is_valid"] is False
    assert result.get("repair_hints", []) == []


# ---------- repair: hanya konversi eksplisit ----------

def test_konversi_eksplisit():
    assert convert("ejection_fraction", 0.2) == (20.0, "pecahan diubah ke persen, dikali 100")
    assert convert("serum_creatinine", 168)[0] == 1.9
    assert convert("ejection_fraction", 95) is None
    assert convert("platelets", 0.5) is None                 # atribut tanpa aturan tidak disentuh
    assert convert("ejection_fraction", None) is None        # nilai kosong tidak pernah diisi


def test_repair_mencatat_setiap_perubahan_dan_tidak_mengubah_input_asli():
    state = {**case("X", ejection_fraction=0.2, serum_creatinine=168)}
    state.update(intake_node(state))
    before = dict(state["raw_input"])
    update = repair_node(state)
    assert state["raw_input"] == before                      # State lama tidak dimutasi
    assert update["raw_input"]["ejection_fraction"] == 20.0
    assert update["raw_input"]["serum_creatinine"] == 1.9
    assert update["repair_log"] == [
        "ejection_fraction: 0.2 -> 20 (pecahan diubah ke persen, dikali 100)",
        "serum_creatinine: 168 -> 1.9 (umol/L diubah ke mg/dL, dibagi 88.4)",
    ]
    unchanged = {k: v for k, v in update["raw_input"].items() if k not in ("ejection_fraction", "serum_creatinine")}
    assert unchanged == {k: v for k, v in before.items() if k not in ("ejection_fraction", "serum_creatinine")}


# ---------- skenario 5: EF 0.20 dan kreatinin 168 umol/L diperbaiki ----------

@needs_model
@pytest.mark.parametrize("raw", [
    {"ejection_fraction": 0.20},
    {"serum_creatinine": 168},
    {"ejection_fraction": 0.20, "serum_creatinine": 168},
])
def test_skenario5_data_diperbaiki_lalu_sama_dengan_p001(raw):
    final, visited = run_case(devina_graph(), case("P003-REPAIR", **raw))
    assert visited[:3] == ["intake", "repair", "intake"]
    assert visited.count("repair") == 1 and final["repair_attempts"] == 1
    assert final["is_valid"] is True
    assert round(final["probability_rf"], 4) == 0.8572 and final["risk_category"] == "HIGH"
    assert len(final["repair_log"]) == len(raw)
    assert "PERBAIKAN DATA" in final["report"]
    for entry in final["repair_log"]:
        assert entry in final["report"]
    assert final["final_status"] == "SELESAI"


# ---------- skenario 6: tiga atribut kosong tidak diperbaiki ----------

def test_skenario6_tiga_atribut_kosong_tidak_diperbaiki():
    final, visited = run_case(devina_graph(), {**P_INVALID, "raw_input": dict(P_INVALID["raw_input"])})
    assert "repair" not in visited
    assert visited == ["intake", "recommendation", "report", "reviewer"]
    assert final["risk_category"] == "REVIEW" and final["probability_rf"] is None
    assert final.get("repair_log") is None
    assert final["final_status"] == "SELESAI"


def test_repair_tidak_berhasil_berhenti_setelah_satu_putaran():
    def repair_gagal(state):
        return {"raw_input": dict(state["raw_input"]), "repair_log": ["tidak diubah"]}

    niken = {k: v for k, v in LOOP_STUB_NODES.items() if k in ("evaluator", "simulation")}
    final, visited = run_case(build_graph({**niken, "repair": repair_gagal}, loops=True),
                              case("X", ejection_fraction=0.2))
    assert visited.count("repair") == 1
    assert final["risk_category"] == "REVIEW"
