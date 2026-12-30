"""Tahap C6: tab Populasi di web (GET /api/population).

Angka berasal dari fungsi evaluasi yang sudah ada (world_trace.run_population,
population_metrics, live_summary): jalur yang sama dengan tab Populasi Streamlit
(app_pages/konsultasi.py: population_patients(60) + population_run), dan dicocokkan
dengan models/population_eval.json. Browser tidak menghitung ulang apa pun.
"""
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import world_trace
from tests.web_fakes import TableLLM
from web.server import create_app

ROOT = Path(__file__).resolve().parents[1]
UJI_282_PROBABILITY = 0.6107346472099084


@pytest.fixture(scope="module")
def web():
    app = create_app(llm=TableLLM())
    with TestClient(app) as client:
        yield SimpleNamespace(client=client, core=app.state.supermen)


@pytest.fixture(scope="module")
def population(web):
    response = web.client.get("/api/population")
    assert response.status_code == 200
    return response.json()


@pytest.fixture(scope="module")
def streamlit():
    """Persis seperti Streamlit: 60 pasien data uji lewat graph populasi."""
    patients = world_trace.run_population(world_trace.build_population_graph(), world_trace.test_split())
    return SimpleNamespace(patients=patients, metrics=world_trace.population_metrics(patients),
                           summary=world_trace.live_summary(patients))


def test_metrik_sama_persis_dengan_streamlit(population, streamlit):
    metrics = population["metrics"]
    assert population["n"] == streamlit.metrics["n"] == 60
    for key in ("accuracy", "precision", "recall", "confusion", "looped", "low_confidence", "prevalence"):
        assert metrics[key] == streamlit.metrics[key], key
    # teks tampilan sama dengan st.metric Streamlit (4 desimal, ambang 0.5)
    for key in ("accuracy", "precision", "recall"):
        assert population["metric_texts"][key] == f"{streamlit.metrics[key]:.4f}", key
    assert population["threshold"] == 0.5
    (tn, fp), (fn, tp) = metrics["confusion"]
    assert tn + fp + fn + tp == 60


def test_kalibrasi_per_kategori_sama_dengan_streamlit(population, streamlit):
    rows = population["categories"]
    assert [r["category"] for r in rows] == [c["kategori"] for c in streamlit.metrics["calibration"]]
    for row, ref in zip(rows, streamlit.metrics["calibration"]):
        assert row["count"] == ref["jumlah"]
        assert row["mean_probability"] == ref["rata_rata_probabilitas"]
        assert row["death_rate"] == ref["death_event_aktual"]
        mean = ref["rata_rata_probabilitas"]
        assert row["mean_probability_text"] == ("-" if mean is None else f"{mean:.2%}")
        assert row["death_rate_text"] == f"{ref['death_event_aktual']:.2%}"
    assert sum(r["count"] for r in rows) == 60
    assert {r["category"]: r["count"] for r in rows} == dict(Counter(p["category"] for p in streamlit.patients))


def test_loop_dan_keyakinan_sama_dengan_population_eval_json(population, streamlit):
    official = json.loads((ROOT / "models" / "population_eval.json").read_text(encoding="utf-8"))["loop_keyakinan"]
    summary = population["summary"]
    assert summary == json.loads(json.dumps(streamlit.summary))
    assert summary["patients"] == official["patients"] == 60
    assert summary["entered_simulation"] == official["entered_simulation"] == 27
    assert summary["looped"] == 27
    assert summary["simulation_rounds"] == official["simulation_rounds"] == {"0": 33, "1": 24, "2": 3}
    assert summary["confidence"] == official["confidence"] == {"TINGGI": 33, "SEDANG": 19, "RENDAH": 8}
    assert population["official"] == official
    assert population["matches_official"] is True


def test_tabel_pasien_sama_dengan_streamlit_dan_nama_samaran(population, streamlit):
    rows = population["patients"]
    assert len(rows) == 60
    for row, ref in zip(rows, streamlit.patients):
        index = int(ref["id"].split("-")[1])
        assert row["id"] == ref["id"] == f"UJI-{index}"
        assert row["row"] == index
        assert row["example_id"] == f"populasi:{index}"
        assert (row["category"], row["probability"], row["truth"]) == (ref["category"], ref["probability"], ref["truth"])
        assert (row["looped"], row["confidence"], row["simulation_rounds"]) == \
            (ref["looped"], ref["confidence"], ref["simulation_rounds"])
        assert row["probability_text"] == ("-" if ref["probability"] is None else f"{ref['probability']:.2%}")
        prediction = None if ref["probability"] is None else int(ref["probability"] >= 0.5)
        assert row["prediction"] == prediction
        assert row["correct"] == (None if prediction is None else prediction == ref["truth"])
        assert row["name"] == f"{row['pseudonym']} (nama samaran, fiktif)"
    assert sum(1 for r in rows if r["correct"]) == population["summary"]["correct"]


def test_pasien_tabel_bisa_diputar_dengan_hasil_yang_sama(web, population):
    row = next(r for r in population["patients"] if r["id"] == "UJI-282")
    assert (row["category"], row["probability"], row["confidence"], row["simulation_rounds"]) == \
        ("HIGH", UJI_282_PROBABILITY, "RENDAH", 2)
    sid = web.client.post("/api/session", json={"no_llm": True}).json()["session_id"]
    response = web.client.post("/api/answer", json={"session_id": sid, "example_id": row["example_id"]})
    assert response.status_code == 200
    events = [block.split("\n") for block in response.text.split("\n\n") if block.strip()]
    results = [json.loads(lines[1][len("data: "):]) for lines in events if lines[0] == "event: result"]
    assert len(results) == 1 and "event: error" not in response.text
    result = results[0]
    assert (result["patient_id"], result["category"], result["probability"]) == ("UJI-282", "HIGH", UJI_282_PROBABILITY)
    assert result["confidence"] == "RENDAH"
    assert result["name"] == row["name"]


def test_populasi_dihitung_sekali_per_server(web, population, monkeypatch):
    calls = []
    monkeypatch.setattr(world_trace, "run_population", lambda *args: calls.append(args) or [])
    again = web.client.get("/api/population").json()
    assert again == population
    assert calls == []
