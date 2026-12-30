"""Uji graph siklik fase 7 (loop repair, keyakinan, reviewer) memakai STUB.

Node loop milik Niken (evaluator, simulation) dan Devina (repair, reviewer,
safe_report) belum di-merge; di sini diganti STUB yang mengikuti kontrak
state.py dan schema.py. Bukan evaluasi kualitas model medis.
"""
from pathlib import Path
from unittest.mock import patch

import pytest
from langgraph.errors import GraphRecursionError

import main as main_module
from graph import (
    LOOP_NODE_NAMES, NODE_NAMES, build_graph, route_after_evaluator,
    route_after_intake_loop, route_after_reviewer,
)
from main import P001, P_INVALID, main, run_case
from nodes.triage import triage_loop_node
from schema import (
    MAX_REPAIR_ROUNDS, MAX_REVIEW_ROUNDS, MAX_SIM_ROUNDS, RECURSION_LIMIT,
)
from tests.stubs import LOOP_STUB_NODES, STUB_NODES, build_stub_graph, stub_raw_input

ROOT = Path(__file__).resolve().parent.parent
P001_LOOP_PATH = [
    "intake", "cleaning", "classification", "triage", "evaluator",
    "recommendation", "report", "reviewer",
]
WORST_CASE_STEPS = 21  # rancangan bagian 3: repair 1x, simulasi 2x, revisi 2x + safe_report


def stub_case(patient_id: str, **raw) -> dict:
    return {"patient_id": patient_id, "raw_input": {**stub_raw_input(), **raw}}


def loop_stub_graph(**overrides):
    return build_graph({**STUB_NODES, **LOOP_STUB_NODES, **overrides}, loops=True)


# ---------- router ----------

def test_router_intake_loop_valid_ke_cleaning():
    assert route_after_intake_loop({"is_valid": True, "repair_hints": [{"field": "x"}]}) == "cleaning"


def test_router_intake_loop_repair_hanya_jika_ada_petunjuk_dan_belum_batas():
    hints = [{"field": "ejection_fraction", "value": 0.2, "reason": "rentang"}]
    assert route_after_intake_loop({"is_valid": False, "repair_hints": hints}) == "repair"
    assert route_after_intake_loop({"is_valid": False, "repair_hints": []}) == "recommendation"
    assert route_after_intake_loop(
        {"is_valid": False, "repair_hints": hints, "repair_attempts": MAX_REPAIR_ROUNDS}
    ) == "recommendation"


@pytest.mark.parametrize("value", [None, "false", 0])
def test_router_intake_loop_menolak_is_valid_bukan_bool(value):
    with pytest.raises(ValueError):
        route_after_intake_loop({"is_valid": value})


def test_router_evaluator_menegakkan_batas_putaran():
    ask = {"evaluation": {"needs_simulation": True}}
    assert route_after_evaluator({**ask, "simulation_round": 0}) == "simulation"
    assert route_after_evaluator({**ask, "simulation_round": MAX_SIM_ROUNDS - 1}) == "simulation"
    assert route_after_evaluator({**ask, "simulation_round": MAX_SIM_ROUNDS}) == "recommendation"
    assert route_after_evaluator({"evaluation": {"needs_simulation": False}}) == "recommendation"


@pytest.mark.parametrize("state", [{}, {"evaluation": None}, {"evaluation": {"needs_simulation": "ya"}}])
def test_router_evaluator_menolak_evaluasi_rusak(state):
    with pytest.raises(ValueError):
        route_after_evaluator(state)


def test_router_reviewer():
    assert route_after_reviewer({"review_passed": True}) == "__end__"
    assert route_after_reviewer({"review_passed": False, "review_round": 1}) == "report"
    assert route_after_reviewer({"review_passed": False, "review_round": MAX_REVIEW_ROUNDS}) == "report"
    assert route_after_reviewer(
        {"review_passed": False, "review_round": MAX_REVIEW_ROUNDS + 1}
    ) == "safe_report"
    with pytest.raises(ValueError):
        route_after_reviewer({})


# ---------- triage versi loop ----------

def test_triage_loop_review_dari_intake_tidak_ditimpa():
    assert triage_loop_node({"risk_category": "REVIEW", "is_valid": False}) == {}


def test_triage_loop_review_lama_diabaikan_setelah_data_diperbaiki():
    result = triage_loop_node({"risk_category": "REVIEW", "is_valid": True, "probability_rf": 0.8})
    assert result["risk_category"] == "HIGH"
    assert result["decision_history"][0]["round"] == 0


def _sim(counts, round_no=1):
    return {"round": round_no, "category_counts": counts}


@pytest.mark.parametrize(
    ("probability", "counts", "expected"),
    [
        (0.28, {"LOW": 40, "UNCERTAIN": 10, "HIGH": 0}, "UNCERTAIN"),   # 20% bukan LOW -> naik
        (0.28, {"LOW": 41, "UNCERTAIN": 9, "HIGH": 0}, "LOW"),          # 18% -> tetap LOW
        (0.62, {"LOW": 50, "UNCERTAIN": 0, "HIGH": 0}, "HIGH"),         # HIGH tidak pernah turun
        (0.45, {"LOW": 50, "UNCERTAIN": 0, "HIGH": 0}, "UNCERTAIN"),    # UNCERTAIN tidak turun
        (0.45, {"LOW": 0, "UNCERTAIN": 0, "HIGH": 50}, "UNCERTAIN"),    # dan tidak naik ke HIGH
    ],
)
def test_triage_loop_hanya_low_ke_uncertain(probability, counts, expected):
    state = {"probability_rf": probability, "simulation_results": [_sim(counts)], "simulation_round": 1}
    result = triage_loop_node(state)
    assert result["risk_category"] == expected
    assert result["decision_history"][0]["probability"] == probability


def test_triage_loop_kenaikan_tidak_dibatalkan_putaran_berikutnya():
    state = {
        "probability_rf": 0.28,
        "simulation_round": 2,
        "simulation_results": [_sim({"LOW": 30, "UNCERTAIN": 20}), _sim({"LOW": 50}, 2)],
        "decision_history": [{"round": 0, "category": "LOW"}, {"round": 1, "category": "UNCERTAIN"}],
    }
    assert triage_loop_node(state)["risk_category"] == "UNCERTAIN"


def test_triage_loop_hasil_simulasi_rusak_tidak_mengubah_kategori():
    state = {"probability_rf": 0.28, "simulation_results": [{"category_counts": "rusak"}]}
    assert triage_loop_node(state)["risk_category"] == "LOW"


# ---------- perakitan graph loop ----------

def test_graph_loop_punya_sebelas_node_dan_tiga_back_edge():
    drawn = loop_stub_graph().get_graph()
    assert set(NODE_NAMES + LOOP_NODE_NAMES) <= set(drawn.nodes)
    edges = {(e.source, e.target) for e in drawn.edges}
    assert {("repair", "intake"), ("simulation", "triage"), ("reviewer", "report")} <= edges
    assert ("reviewer", "safe_report") in edges and ("safe_report", "__end__") in edges


def _module_hilang(module_name):
    raise ModuleNotFoundError(f"No module named {module_name!r}", name=module_name)


def test_graph_loop_ketat_menolak_node_anggota_yang_belum_ada():
    # Semua node sudah di-merge; modul yang hilang disimulasikan.
    with patch("graph.import_module", side_effect=_module_hilang):
        with pytest.raises(RuntimeError, match="belum tersedia"):
            build_graph(STUB_NODES, loops=True)


def test_graph_loop_untuk_diagram_memakai_penanda():
    with patch("graph.import_module", side_effect=_module_hilang):
        g = build_graph(STUB_NODES, allow_missing=True, loops=True)
    with pytest.raises(RuntimeError, match="belum terintegrasi"):
        g.invoke(stub_case("stub_low"))


def test_nama_node_loop_ditolak_di_graph_linear():
    with pytest.raises(ValueError, match="tidak dikenal"):
        build_graph({"evaluator": LOOP_STUB_NODES["evaluator"]})


def test_safe_report_dimuat_dari_modul_reviewer():
    with patch("graph.import_module", side_effect=ModuleNotFoundError("x", name="nodes.reviewer")):
        with pytest.raises(RuntimeError, match="nodes.reviewer belum tersedia"):
            build_graph({**STUB_NODES, **{k: v for k, v in LOOP_STUB_NODES.items()
                                          if k != "safe_report"}}, loops=True)


# ---------- skenario 1: P001 dengan node asli, tanpa simulasi ----------

def test_skenario1_p001_asli_tidak_masuk_loop():
    final, visited = run_case(build_graph(LOOP_STUB_NODES, loops=True), dict(P001))
    assert visited == P001_LOOP_PATH
    assert round(final["probability_rf"], 4) == 0.8572
    assert final["risk_category"] == "HIGH"
    assert final["confidence"] == "TINGGI"
    assert final["evaluation"]["needs_simulation"] is False
    assert final.get("simulation_round", 0) == 0
    assert final.get("iteration_count", 0) == 0
    assert final["simulation_results"] == []
    assert [d["category"] for d in final["decision_history"]] == ["HIGH"]
    assert final["review_passed"] is True and final["final_status"] == "SELESAI"


# ---------- skenario 2: --no-loop identik dengan docs/hasil_main.txt ----------

def test_skenario2_no_loop_identik_byte_demi_byte(tmp_path, capsys):
    out = tmp_path / "hasil.txt"
    assert main(["--no-loop", "--save", str(out)]) == 0
    assert out.read_bytes() == (ROOT / "docs" / "hasil_main_6agen.txt").read_bytes()
    # Dibanding graph linear lama (docs/hasil_main.txt): hanya baris "Jalur" yang berbeda.
    new = out.read_text(encoding="utf-8").splitlines()
    old = (ROOT / "docs" / "hasil_main.txt").read_text(encoding="utf-8").splitlines()
    assert len(new) == len(old)
    diff = [(a, b) for a, b in zip(old, new) if a != b]
    assert diff == [
        ("Jalur        : intake -> cleaning -> classification -> triage -> recommendation -> report",
         "Jalur        : penerima -> data -> prediksi -> triase -> laporan"),
        ("Jalur        : intake -> recommendation -> report", "Jalur        : penerima -> laporan"),
    ]


# ---------- skenario 3: pasien dekat ambang ----------

def test_skenario3_dekat_ambang_simulasi_lalu_konvergen():
    final, visited = run_case(build_stub_graph(loops=True), stub_case("stub_near"))
    assert visited.count("simulation") == final["simulation_round"] == 2
    assert len(final["decision_history"]) == final["simulation_round"] + 1
    assert [r["round"] for r in final["simulation_results"]] == [1, 2]
    assert final["evaluation"]["converged"] is True
    assert final["risk_category"] == "UNCERTAIN"
    assert final["simulation_results"][1]["second_opinion"] is not None   # LogReg hanya putaran 2
    assert final["simulation_results"][0]["second_opinion"] is None


def test_skenario3_alasan_awal_dicatat_evaluator():
    seen = []

    def spy(state):
        update = LOOP_STUB_NODES["evaluator"](state)
        seen.append(update["evaluation"]["reasons"])
        return update

    run_case(loop_stub_graph(evaluator=spy), stub_case("stub_near"))
    assert "margin" in seen[0][0]


def test_skenario3_low_tidak_stabil_naik_ke_uncertain():
    final, visited = run_case(build_stub_graph(loops=True), stub_case("stub_near_low"))
    assert visited.count("simulation") == 1
    assert [d["category"] for d in final["decision_history"]] == ["LOW", "UNCERTAIN"]
    assert final["risk_category"] == "UNCERTAIN"
    assert final["probability_rf"] == 0.28        # angka model tidak diubah loop
    assert final["confidence"] == "RENDAH"


def test_skenario3_high_ambigu_berhenti_di_batas_dan_tidak_turun():
    final, visited = run_case(build_stub_graph(loops=True), stub_case("stub_near_high"))
    assert visited.count("simulation") == MAX_SIM_ROUNDS
    assert {d["category"] for d in final["decision_history"]} == {"HIGH"}
    assert final["confidence"] == "RENDAH"
    assert final["evaluation"]["converged"] is False


def test_pasien_jauh_dari_ambang_tidak_masuk_loop_keyakinan():
    for pid in ("stub_low", "stub_uncertain", "stub_high"):
        final, visited = run_case(build_stub_graph(loops=True), stub_case(pid))
        assert "simulation" not in visited
        assert final["confidence"] == "TINGGI"


# ---------- loop perbaikan data ----------

def test_repair_memperbaiki_data_lalu_intake_ulang():
    final, visited = run_case(build_stub_graph(loops=True), stub_case("P003", ejection_fraction=0.2))
    assert visited[:4] == ["intake", "repair", "intake", "cleaning"]
    assert final["is_valid"] is True
    assert final["raw_input"]["ejection_fraction"] == 20.0
    assert final["repair_attempts"] == 1 and final["iteration_count"] == 1
    assert final["repair_log"] and "0.2 -> 20.0" in final["repair_log"][0]
    assert final["risk_category"] != "REVIEW"


def test_repair_gagal_berhenti_setelah_satu_putaran_lalu_review():
    def repair_tanpa_hasil(state):
        return {"repair_log": ["tidak ada aturan yang cocok"], "repair_attempts": 0}  # 0 diabaikan

    g = loop_stub_graph(repair=repair_tanpa_hasil)
    final, visited = run_case(g, stub_case("P004", ejection_fraction=0.2))
    assert visited == ["intake", "repair", "intake", "recommendation", "report", "reviewer"]
    assert final["repair_attempts"] == MAX_REPAIR_ROUNDS     # penghitung dipegang graph
    assert final["risk_category"] == "REVIEW"


def test_data_tidak_valid_tanpa_petunjuk_tidak_masuk_repair():
    final, visited = run_case(build_stub_graph(loops=True), dict(P_INVALID))
    assert visited == ["intake", "recommendation", "report", "reviewer"]
    assert final["risk_category"] == "REVIEW"


# ---------- skenario 7 dan 8: reviewer ----------

def test_skenario7_laporan_selalu_salah_berakhir_safe_report():
    calls = []

    def report_salah(state):
        calls.append(state.get("review_notes"))
        return {"report": f"{state.get('patient_id')} | kategori SALAH"}

    final, visited = run_case(loop_stub_graph(report=report_salah), stub_case("stub_high"))
    assert visited.count("report") == MAX_REVIEW_ROUNDS + 1
    assert visited.count("reviewer") == MAX_REVIEW_ROUNDS + 1
    assert visited[-1] == "safe_report"
    assert final["final_status"] == "FALLBACK"
    assert "perlu tinjauan tenaga kesehatan" in final["report"]
    assert final["review_round"] == MAX_REVIEW_ROUNDS + 1
    assert final["iteration_count"] == MAX_REVIEW_ROUNDS       # dua revisi
    assert calls[0] is None and calls[1]                       # revisi menerima review_notes


def test_skenario8_laporan_salah_sekali_lalu_benar():
    def report_belajar(state):
        if state.get("review_notes"):
            return {"report": f"{state['patient_id']} | {state['risk_category']} | revisi"}
        return {"report": f"{state['patient_id']} | belum lengkap"}

    final, visited = run_case(loop_stub_graph(report=report_belajar), stub_case("stub_high"))
    assert visited[-4:] == ["report", "reviewer", "report", "reviewer"]
    assert final["review_round"] == 1
    assert final["review_passed"] is True and final["final_status"] == "SELESAI"
    assert "revisi" in final["report"]


# ---------- skenario 9: batas iterasi dan recursion_limit ----------

def selalu_minta_simulasi(state):
    update = LOOP_STUB_NODES["evaluator"](state)
    update["evaluation"] = {**update["evaluation"], "needs_simulation": True, "converged": False}
    return update


def test_skenario9_evaluator_selalu_minta_simulasi_tetap_berhenti():
    final, visited = run_case(loop_stub_graph(evaluator=selalu_minta_simulasi), stub_case("stub_high"))
    assert visited.count("simulation") == MAX_SIM_ROUNDS
    assert final["simulation_round"] == MAX_SIM_ROUNDS
    assert visited[-1] == "reviewer"


def test_skenario9_kasus_terburuk_semua_loop_di_bawah_recursion_limit():
    def report_salah(state):
        return {"report": "kosong"}

    g = loop_stub_graph(evaluator=selalu_minta_simulasi, report=report_salah)
    final, visited = run_case(g, stub_case("P005", ejection_fraction=0.2))
    assert len(visited) == WORST_CASE_STEPS < RECURSION_LIMIT
    assert final["repair_attempts"] == 1
    assert final["simulation_round"] == MAX_SIM_ROUNDS
    assert final["final_status"] == "FALLBACK"
    assert final["iteration_count"] == 1 + MAX_SIM_ROUNDS + MAX_REVIEW_ROUNDS


def test_skenario9_recursion_limit_kecil_menghentikan_graph():
    with pytest.raises(GraphRecursionError):
        run_case(build_stub_graph(loops=True), stub_case("stub_near_high"), recursion_limit=5)


def test_skenario9_main_menangkap_recursion_error_dengan_pesan_ramah(tmp_path, capsys):
    out = tmp_path / "hasil.txt"
    with patch.object(main_module, "RECURSION_LIMIT", 5):
        assert main(["--demo", "--save", str(out)]) == 1
    text = out.read_text(encoding="utf-8")
    assert "batas 5 langkah" in text and "perlu tinjauan tenaga kesehatan" in text


# ---------- main.py ----------

def test_main_demo_loop_mencetak_putaran(tmp_path, capsys):
    out = tmp_path / "hasil.txt"
    assert main(["--demo", "--save", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    for expected in ("stub_near_low", "simulasi 2x", "perbaikan data 1x", "Keyakinan    : RENDAH",
                     "Perbaikan    : STUB: ejection_fraction 0.2 -> 20.0"):
        assert expected in text


def test_main_tanpa_node_loop_memberi_petunjuk(tmp_path, capsys):
    out = tmp_path / "hasil.txt"
    def missing(module_name):
        raise ModuleNotFoundError(f"No module named {module_name!r}", name=module_name)

    with patch("graph.import_module", side_effect=missing):
        assert main(["--save", str(out)]) == 1
    assert "gunakan --no-loop atau --demo" in out.read_text(encoding="utf-8")
