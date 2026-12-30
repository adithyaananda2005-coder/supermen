"""Uji orkestrasi graph. Tidak mengevaluasi kualitas model medis."""
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

import graph as graph_module
from graph import NODE_NAMES, build_graph, route_after_intake
from main import DEFAULT_CASES, P001, P_INVALID, main, run_case
from schema import FEATURES, MAX_MISSING
from tests.stubs import STUB_NODES, build_stub_graph, stub_raw_input

ROOT = Path(__file__).resolve().parent.parent
VALID_PATH = ["intake", "cleaning", "classification", "triage", "recommendation", "report"]
INVALID_PATH = ["intake", "recommendation", "report"]


# ---------- routing setelah intake ----------

def test_route_valid_ke_cleaning():
    assert route_after_intake({"is_valid": True}) == "cleaning"


def test_route_tidak_valid_ke_recommendation():
    assert route_after_intake({"is_valid": False}) == "recommendation"


@pytest.mark.parametrize("value", [None, "false", "true", 0, 1])
def test_route_menolak_is_valid_bukan_bool(value):
    with pytest.raises(ValueError):
        route_after_intake({"is_valid": value})


# ---------- data tidak valid ----------

def test_data_tidak_valid_tidak_memanggil_cleaning_maupun_classification():
    cleaning = Mock(side_effect=AssertionError("cleaning tidak boleh dipanggil"))
    classification = Mock(side_effect=AssertionError("classification tidak boleh dipanggil"))
    g = build_graph({**STUB_NODES, "cleaning": cleaning, "classification": classification})

    final, visited = run_case(g, P_INVALID)

    assert visited == INVALID_PATH
    assert final["risk_category"] == "REVIEW"
    assert final["probability_rf"] is None
    assert final["report"]
    cleaning.assert_not_called()
    classification.assert_not_called()


# ---------- data valid sampai report ----------

@pytest.mark.parametrize(
    ("patient_id", "expected"),
    [("stub_low", "LOW"), ("stub_uncertain", "UNCERTAIN"), ("stub_high", "HIGH")],
)
def test_alur_valid_sampai_report(patient_id, expected):
    final, visited = run_case(
        build_stub_graph(), {"patient_id": patient_id, "raw_input": stub_raw_input()}
    )
    assert visited == VALID_PATH
    assert final["risk_category"] == expected
    assert "STUB" in final["report"]


def test_p001_melewati_enam_node_dengan_stub():
    final, visited = run_case(build_stub_graph(), P001)
    assert visited == VALID_PATH
    assert final["report"]


def test_state_tidak_bocor_antar_pasien():
    g = build_stub_graph()
    high, _ = run_case(g, {"patient_id": "stub_high", "raw_input": stub_raw_input()})
    review, _ = run_case(g, P_INVALID)
    assert high["probability_rf"] == 0.8
    assert review["probability_rf"] is None
    assert review["risk_category"] == "REVIEW"


# ---------- perakitan graph ----------

def test_nama_node_tidak_dikenal_ditolak():
    with pytest.raises(ValueError, match="tidak dikenal"):
        build_graph({"second_opinion": lambda s: {}})


def _module_missing(module_name):
    raise ModuleNotFoundError(f"No module named {module_name!r}", name=module_name)


def test_node_asli_hilang_ditolak_secara_ketat():
    with patch("graph.import_module", side_effect=_module_missing):
        with pytest.raises(RuntimeError, match="belum tersedia"):
            build_graph()


def test_dependensi_rusak_di_dalam_node_tidak_disembunyikan():
    error = ModuleNotFoundError("No module named 'joblib'", name="joblib")
    with patch("graph.import_module", side_effect=error):
        with pytest.raises(ModuleNotFoundError, match="joblib"):
            build_graph(allow_missing=True)


def test_node_hilang_untuk_studio_gagal_keras_saat_dijalankan():
    with patch("graph.import_module", side_effect=_module_missing):
        g = build_graph(allow_missing=True)
    with pytest.raises(RuntimeError, match="belum terintegrasi"):
        g.invoke(P001)


def test_graph_studio_punya_enam_node_dan_cabang():
    nodes = set(graph_module.graph.get_graph().nodes)
    assert set(NODE_NAMES) <= nodes
    mermaid = graph_module.graph.get_graph().draw_mermaid()
    assert "intake -.-> cleaning" in mermaid
    assert "intake -.-> recommendation" in mermaid


def test_langgraph_json_menunjuk_graph_6_agen():
    config = json.loads((ROOT / "langgraph.json").read_text(encoding="utf-8"))
    # Fase 8: satu graph (chat sudah digabung ke Agen Penerima dan Agen Laporan).
    assert config["graphs"] == {"supermen": "./agents/graph.py:graph"}


# ---------- pasien contoh di main.py ----------

def test_p001_lengkap_sebelas_atribut():
    assert tuple(P001["raw_input"]) == FEATURES
    assert all(v is not None for v in P001["raw_input"].values())


def test_pasien_invalid_punya_lebih_dari_dua_atribut_kosong():
    raw = P_INVALID["raw_input"]
    empty = [k for k in FEATURES if raw.get(k) is None or raw.get(k) == ""]
    assert len(empty) > MAX_MISSING


def test_main_demo_berjalan(tmp_path, capsys):
    out = tmp_path / "hasil.txt"
    assert main(["--demo", "--save", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "P001" in text and "P002-INVALID" in text
    assert "REVIEW" in text
    assert len(DEFAULT_CASES) == 2
