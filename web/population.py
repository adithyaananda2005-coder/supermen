"""Tab Populasi (C6): validasi 60 pasien data uji terhadap DEATH_EVENT asli.

Tidak ada rumus baru di sini. Pasien dijalankan dengan world_trace.run_population (graph 6 agen
yang sama dengan tab Populasi Streamlit), metrik dari world_trace.population_metrics, loop dan
keyakinan dari world_trace.live_summary, lalu dicocokkan dengan models/population_eval.json.
Modul ini hanya menambah teks tampilan (format sama dengan Streamlit: metrik 4 desimal,
persen 2 desimal) dan nama samaran (fiktif), supaya browser tidak menghitung apa pun.
"""
import json
from pathlib import Path
from typing import Any

import world_trace
from web import content

OFFICIAL_PATH = Path(__file__).resolve().parents[1] / "models" / "population_eval.json"
THRESHOLD = 0.5            # ambang metrik evaluasi model (Streamlit, docs/evaluasi_terbaru.md)
OFFICIAL_KEYS = ("patients", "entered_simulation", "simulation_rounds", "confidence")
NOTE = ("Ambang 0.5 untuk metrik evaluasi model (sama dengan docs/evaluasi_terbaru.md); kategori "
        "triase memakai ambang 30% dan 60%.")


def percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.2%}"


def load_official() -> dict[str, Any] | None:
    if not OFFICIAL_PATH.exists():
        return None
    return json.loads(OFFICIAL_PATH.read_text(encoding="utf-8")).get("loop_keyakinan")


def patient_row(patient: dict[str, Any], sex: Any) -> dict[str, Any]:
    index = int(patient["id"].split("-")[1])
    probability = patient["probability"]
    prediction = None if probability is None else int(probability >= THRESHOLD)
    return {
        "row": index, "id": patient["id"], "example_id": f"populasi:{index}",
        "name": content.pseudonym_label(index, sex), "pseudonym": content.pseudonym(index, sex),
        "category": patient["category"], "category_label": content.CATEGORY_LABELS.get(patient["category"], ""),
        "probability": probability, "probability_text": percent(probability),
        "truth": patient["truth"], "prediction": prediction,
        "correct": None if prediction is None else prediction == patient["truth"],
        "looped": patient["looped"], "confidence": patient["confidence"],
        "simulation_rounds": patient["simulation_rounds"],
    }


def population_view(graph=None) -> dict[str, Any]:
    """Isi /api/population. `graph`: graph 6 agen server (sama dengan build_population_graph)."""
    cases = world_trace.test_split(world_trace.load_dataset())
    patients = world_trace.run_population(graph or world_trace.build_population_graph(), cases)
    metrics = world_trace.population_metrics(patients, threshold=THRESHOLD)
    summary = json.loads(json.dumps(world_trace.live_summary(patients)))
    official = load_official()
    sexes = [world_trace.row_to_raw(row)["sex"] for _, row in cases.iterrows()]
    categories = [{
        "category": row["kategori"], "label": content.CATEGORY_LABELS.get(row["kategori"], ""),
        "count": row["jumlah"],
        "mean_probability": row["rata_rata_probabilitas"], "mean_probability_text": percent(row["rata_rata_probabilitas"]),
        "death_rate": row["death_event_aktual"], "death_rate_text": percent(row["death_event_aktual"]),
    } for row in metrics["calibration"]]
    return {
        "title": f"Validasi {metrics['n']} pasien data uji terhadap DEATH_EVENT asli",
        "source": "Graph 6 agen dengan 3 loop, model Random Forest asli; data uji sama dengan train_model.py "
                  "(stratified 80:20, random_state 42).",
        "note": NOTE,
        "n": metrics["n"],
        "threshold": THRESHOLD,
        "metrics": metrics,
        "metric_texts": {key: "-" if metrics[key] is None else f"{metrics[key]:.4f}"
                         for key in ("accuracy", "precision", "recall")},
        "categories": categories,
        "summary": summary,
        "official": official,
        "matches_official": official is not None and all(summary[k] == official.get(k) for k in OFFICIAL_KEYS),
        "patients": [patient_row(patient, sex) for patient, sex in zip(patients, sexes)],
    }
