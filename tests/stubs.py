"""STUB pengujian orkestrasi. Bukan model AI, bukan validasi klinis, bukan saran medis.

Dipakai selama node Niken dan Devina belum di-merge ke branch ini.
Probabilitas di sini ditentukan manual agar setiap cabang graph bisa diuji.
Stub loop (repair, evaluator, simulation, reviewer, safe_report) meniru KONTRAK
state.py dan schema.py, bukan algoritma asli Niken atau Devina.
"""
from schema import (
    FEATURES, FLIP_STABLE, FLIP_UNSTABLE, KEY_FEATURES, LOW_UPGRADE_SHARE,
    MAX_MISSING, MAX_SIM_ROUNDS, NEAR_BAND, SIM_SEED,
)
from state import PatientState

STUB_PROBABILITIES = {
    "stub_low": 0.20,
    "stub_uncertain": 0.45,
    "stub_high": 0.80,
    "stub_near": 0.31,        # dekat ambang 0.30 -> simulasi 2 putaran, lalu stabil
    "stub_near_low": 0.28,    # dekat ambang 0.30 -> simulasi tidak stabil, LOW naik
    "stub_near_high": 0.62,   # dekat ambang 0.60 -> simulasi ambigu sampai batas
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
    ef = raw.get("ejection_fraction")
    if isinstance(ef, (int, float)) and not isinstance(ef, bool) and 0 < ef < 1:
        # Contoh data yang bisa diperbaiki: EF ditulis sebagai pecahan (0.20 = 20%).
        return {
            "is_valid": False,
            "validation_notes": ["STUB: ejection_fraction di luar rentang 10-80."],
            "risk_category": "REVIEW",
            "probability_rf": None,
            "imputed_fields": [],
            "repair_hints": [{
                "field": "ejection_fraction", "value": ef, "reason": "di luar rentang 10-80",
            }],
        }
    return {
        "is_valid": True,
        "validation_notes": ["STUB: lolos hitung atribut kosong."],
        "repair_hints": [],
    }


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


# ---------- STUB node loop (fase 7) ----------

def _stub_category(probability: float) -> str:
    if probability < 0.30:
        return "LOW"
    if probability > 0.60:
        return "HIGH"
    return "UNCERTAIN"


def repair_stub(state: PatientState) -> PatientState:
    """Hanya memperbaiki EF pecahan (x100) dan mencatat setiap konversi di repair_log."""
    raw = dict(state.get("raw_input") or {})
    log = list(state.get("repair_log") or [])
    for hint in state.get("repair_hints") or []:
        value = hint.get("value")
        if hint.get("field") == "ejection_fraction" and isinstance(value, (int, float)) and 0 < value < 1:
            fixed = round(value * 100, 2)
            raw["ejection_fraction"] = fixed
            log.append(f"STUB: ejection_fraction {value} -> {fixed} (pecahan diubah ke persen)")
    return {"raw_input": raw, "repair_log": log}


def evaluator_stub(state: PatientState) -> PatientState:
    """Meniru aturan kontrak: margin < NEAR_BAND atau atribut kunci diimputasi -> simulasi.

    Tidak menghitung suara pohon RF (vote_fraction dan se = None).
    """
    probability = state["probability_rf"]
    margin = min(abs(probability - 0.30), abs(probability - 0.60))
    imputed_key = [f for f in state.get("imputed_fields") or [] if f in KEY_FEATURES]
    results = state.get("simulation_results") or []

    if not results:
        reasons = []
        if margin < NEAR_BAND:
            reasons.append(f"STUB: margin {margin:.3f} < {NEAR_BAND} (dekat ambang)")
        if imputed_key:
            reasons.append("STUB: atribut kunci diimputasi: " + ", ".join(imputed_key))
        needs = bool(reasons)
        converged = not needs
        confidence = "SEDANG" if needs else "TINGGI"
        if not reasons:
            reasons.append(f"STUB: margin {margin:.3f} cukup jauh dari ambang")
    else:
        flip = results[-1]["flip_rate"]
        if flip < FLIP_STABLE:
            needs, converged, confidence = False, True, "SEDANG"
            reasons = [f"STUB: flip_rate {flip:.2f} < {FLIP_STABLE} (stabil)"]
        elif flip >= FLIP_UNSTABLE:
            needs, converged, confidence = False, True, "RENDAH"
            reasons = [f"STUB: flip_rate {flip:.2f} >= {FLIP_UNSTABLE} (jelas tidak stabil)"]
        elif int(state.get("simulation_round") or 0) >= MAX_SIM_ROUNDS:
            # Kontrak: batas putaran tercapai tanpa konvergen -> keyakinan RENDAH.
            needs, converged, confidence = False, False, "RENDAH"
            reasons = [f"STUB: flip_rate {flip:.2f} masih ambigu setelah {MAX_SIM_ROUNDS} putaran"]
        else:
            needs, converged = True, False
            confidence = "RENDAH" if flip >= LOW_UPGRADE_SHARE else "SEDANG"
            reasons = [f"STUB: flip_rate {flip:.2f} ambigu, perlu putaran berikutnya"]
    return {
        "evaluation": {
            "margin": round(margin, 4),
            "vote_fraction": None,
            "se": None,
            "imputed_key": imputed_key,
            "needs_simulation": needs,
            "converged": converged,
            "reasons": reasons,
        },
        "confidence": confidence,
    }


# Sebaran kategori skenario per putaran, ditentukan manual per patient_id.
STUB_SIMULATION = {
    "stub_near": [
        {"LOW": 10, "UNCERTAIN": 40, "HIGH": 0},     # flip 0.20 -> ambigu
        {"LOW": 10, "UNCERTAIN": 190, "HIGH": 0},    # flip 0.05 -> stabil
    ],
    "stub_near_low": [
        {"LOW": 30, "UNCERTAIN": 15, "HIGH": 5},     # flip 0.40 -> tidak stabil
    ],
    "stub_near_high": [
        {"LOW": 0, "UNCERTAIN": 8, "HIGH": 42},      # flip 0.16 -> ambigu
        {"LOW": 0, "UNCERTAIN": 30, "HIGH": 170},    # flip 0.15 -> masih ambigu (batas)
    ],
}


def simulation_stub(state: PatientState) -> PatientState:
    """Hasil simulasi buatan; putaran ke-n membaca STUB_SIMULATION[patient_id][n-1]."""
    probability = state["probability_rf"]
    base = _stub_category(probability)
    round_no = int(state.get("simulation_round") or 0) + 1
    table = STUB_SIMULATION.get(state.get("patient_id", ""), [])
    counts = dict(table[min(round_no, len(table)) - 1]) if table else {base: 50}
    for name in ("LOW", "UNCERTAIN", "HIGH"):
        counts.setdefault(name, 0)
    total = sum(counts.values())
    second = None
    if round_no >= 2:  # LogReg hanya di putaran 2, sebagai informasi.
        second = {"probability_lr": probability, "category_lr": base, "agrees": True}
    return {"simulation_results": [{
        "round": round_no,
        "method": f"STUB_gangguan_{total}",
        "n_scenarios": total,
        "p_min": probability,
        "p_max": probability,
        "flip_rate": round(1 - counts[base] / total, 4),
        "category_counts": counts,
        "seed": SIM_SEED,
        "second_opinion": second,
    }]}


def reviewer_stub(state: PatientState) -> PatientState:
    """Aturan sederhana: laporan harus memuat patient_id dan kategori di State."""
    report = state.get("report") or ""
    notes = []
    if str(state.get("patient_id")) not in report:
        notes.append("STUB: patient_id tidak ada di laporan")
    if str(state.get("risk_category")) not in report:
        notes.append(f"STUB: kategori {state.get('risk_category')} tidak ada di laporan")
    passed = not notes
    update: PatientState = {"review_passed": passed, "review_notes": notes}
    if passed:
        update["final_status"] = "SELESAI"
    return update


def safe_report_stub(state: PatientState) -> PatientState:
    probability = state.get("probability_rf")
    prob_text = "tidak dihitung" if probability is None else f"{probability:.2%}"
    return {
        "report": f"STUB LAPORAN AMAN | {state.get('patient_id')} | {state.get('risk_category')} | "
        f"{prob_text} | perlu tinjauan tenaga kesehatan.",
        "final_status": "FALLBACK",
    }


LOOP_STUB_NODES = {
    "repair": repair_stub,
    "evaluator": evaluator_stub,
    "simulation": simulation_stub,
    "reviewer": reviewer_stub,
    "safe_report": safe_report_stub,
}


def build_stub_graph(loops: bool = False):
    """Graph yang sama persis dengan graph asli, tetapi node anggota diganti STUB.

    loops=True: graph siklik; triage memakai triage_loop_node asli.
    """
    from graph import build_graph

    nodes = {**STUB_NODES, **LOOP_STUB_NODES} if loops else STUB_NODES
    return build_graph(nodes, loops=loops)


def stub_raw_input() -> dict[str, object]:
    """Input lengkap 11 atribut (isi tidak penting untuk STUB)."""
    return {name: 1 for name in FEATURES}


def intake_with_stub_hints(intake):
    """Intake ASLI ditambah repair_hints STUB (EF pecahan), sampai PR Devina masuk.

    Hasil validasi tetap dari intake asli; hanya petunjuk perbaikan yang ditambahkan.
    """
    def node(state: PatientState) -> PatientState:
        update = dict(intake(state) or {})
        if update.get("is_valid") is False:
            hints = intake_stub(state).get("repair_hints")
            if hints:
                update["repair_hints"] = hints
        else:
            update.setdefault("repair_hints", [])
        return update

    node.__name__ = getattr(intake, "__name__", "intake")
    return node
