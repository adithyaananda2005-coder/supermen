"""Demo otomatis halaman Konsultasi (Adithya): satu pasien, satu masalah, bergantian.

Urutan kasus:
1-5. Pasien contoh, masing-masing satu masalah (data kurang, dekat ambang, imputasi,
     salah satuan, tidak valid). Pesannya diketik otomatis lalu dikirim ke supermen_chat asli.
6.   Penutup: satu pertanyaan umum dan satu pertanyaan di luar cakupan.
7+.  Tanpa batas: pasien dataset UCI (299 pasien, urutan acak seed 42; setelah habis
     diacak ulang). Dengan saklar "Tanpa LLM" datanya dikirim langsung ke graph supermen.

Logika murni di atas mapping seperti st.session_state, agar bisa diuji tanpa browser.
Halaman menerima dua aba-aba dari browser lewat SIGNAL_KEY:

- ("sent", step_id): pengetik demo selesai mengetik pesan langkah ini, kirim ke graph.
- ("done", turn_key): denah selesai memutar balasan itu (pasien sudah keluar lewat
  Pintu Keluar, ditambah jeda baca). Baru setelah itu langkah/pasien berikutnya mulai.

Aba-aba yang tidak cocok dengan langkah saat ini diabaikan, jadi rerun ganda atau
aba-aba lama tidak membuat demo melompat atau menghitung pasien dua kali.
"""
from __future__ import annotations

import random
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from typing import Any

AUTO_KEY = "konsul_auto"
SIGNAL_KEY = "konsul_auto_signal"
EPOCH_KEY = "konsul_auto_epoch"

DATASET_SEED = 42
MIN_GAP_S = 9.0          # jeda minimal antarpanggilan chat (Groq paket gratis)
RATE_WAIT_S = 60.0       # kena batas pemakaian (429) atau error jaringan: tunggu lalu coba lagi
MAX_RATE_WAITS = 5       # setelah itu kasus dilewati (demo tidak pernah macet)
EXIT_KEEP = 10           # pasien terakhir yang tetap berdiri di Pintu Keluar
SPEEDS = (1, 2, 4)
READ_MS = 2500           # jeda baca ringkasan sebelum pasien berikutnya mulai diketik
EXAMPLE_COUNT = 5

FEATURE_ORDER = ("age", "anaemia", "creatinine_phosphokinase", "diabetes", "ejection_fraction",
                 "high_blood_pressure", "platelets", "serum_creatinine", "serum_sodium", "sex", "smoking")


@dataclass(frozen=True)
class Step:
    text: str
    expect: str                         # node chat yang diharapkan di jalur balasan
    direct: bool = False                # kirim langsung ke graph supermen (tanpa chatbot)
    raw: dict | None = None             # data 11 atribut untuk langkah langsung


@dataclass(frozen=True)
class Case:
    key: str
    title: str                          # "Pasien 2 dari 5", "Pasien ke-7"
    problem: str                        # masalah yang diperagakan (contoh) atau asal data
    steps: tuple[Step, ...]
    label: str = ""                     # label di Pintu Keluar
    patient: bool = True                # False: pertanyaan penutup (tidak ada pasien)
    dataset_index: int | None = None
    truth: int | None = None            # DEATH_EVENT asli (pasien dataset)
    expected: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Send:
    step: Step
    case: Case
    new_patient: bool


P001_TEXT_9 = ("Pasien laki-laki 65 tahun, anemia, fraksi ejeksi 20%, kreatinin 1,9, natrium 130, "
               "hipertensi, tidak diabetes, tidak merokok.")
P001_REST = "CPK 582, trombosit 265 ribu."

EXAMPLES: tuple[Case, ...] = (
    Case("p1", "Pasien 1 dari 5", "data belum lengkap, lalu dilengkapi", (
        Step(P001_TEXT_9, "ask_missing"),
        Step(P001_REST, "run_supermen"),
    ), label="P1", expected={"category": "HIGH", "probability": 85.72, "confidence": "TINGGI", "rounds": 0}),
    # Data uji indeks 282 (UJI-282): 11 atribut dalam satu kalimat.
    Case("p2", "Pasien 2 dari 5", "prediksi dekat ambang 60%", (
        Step("Pasien laki-laki 42 tahun, tidak anemia, CPK 64, tidak diabetes, fraksi ejeksi 30%, "
             "tidak hipertensi, trombosit 215 ribu, kreatinin 3,8, natrium 128, merokok.", "run_supermen"),
    ), label="P2", expected={"category": "HIGH", "confidence": "RENDAH", "rounds": 2}),
    # P001 tanpa fraksi ejeksi dan kreatinin: ditanya sekali, lalu diimputasi.
    Case("p3", "Pasien 3 dari 5", "dua data kosong (fraksi ejeksi dan kreatinin): diimputasi", (
        Step("Pasien laki-laki 65 tahun, anemia, natrium 130, hipertensi, tidak diabetes, tidak merokok, "
             "CPK 582, trombosit 265 ribu.", "ask_missing"),
        Step("Fraksi ejeksi dan kreatinin tidak tersedia.", "run_supermen"),
    ), label="P3", expected={"category": "UNCERTAIN", "rounds": 1}),
    Case("p4", "Pasien 4 dari 5", "salah satuan: fraksi ejeksi ditulis 0,2", (
        Step("Pasien laki-laki 65 tahun, anemia, fraksi ejeksi 0,2, kreatinin 1,9, natrium 130, "
             "hipertensi, tidak diabetes, tidak merokok, CPK 582, trombosit 265 ribu.", "run_supermen"),
    ), label="P4", expected={"category": "HIGH", "repair": True}),
    Case("p5", "Pasien 5 dari 5", "data tidak valid: fraksi ejeksi 150", (
        Step("Pasien laki-laki 65 tahun, anemia, fraksi ejeksi 150%, kreatinin 1,9, natrium 130, "
             "hipertensi, tidak diabetes, tidak merokok, CPK 582, trombosit 265 ribu.", "run_supermen"),
    ), label="P5", expected={"category": "REVIEW"}),
)
CLOSING = Case("penutup", "Penutup", "pertanyaan umum dijawab Meja Informasi; pertanyaan lain ditolak", (
    Step("Apa itu gagal jantung?", "general_answer"),
    Step("Siapa presiden Indonesia", "out_of_scope"),
), patient=False)
FIXED: tuple[Case, ...] = (*EXAMPLES, CLOSING)


# ---------- pasien dataset ----------

def dataset_order(size: int, pass_no: int) -> list[int]:
    """Urutan posisi baris untuk satu putaran dataset (putaran 0 = seed 42, lalu 43, ...)."""
    order = list(range(size))
    random.Random(DATASET_SEED + pass_no).shuffle(order)
    return order


def _num(value: float) -> str:
    value = float(value)
    if value.is_integer():
        return str(int(value))
    return f"{value:g}".replace(".", ",")


def _platelets(value: float) -> str:
    value = float(value)
    if value % 1000 == 0:
        return f"{int(value // 1000)} ribu"
    return f"{value:.0f}"


def patient_sentence(raw: Mapping[str, Any], variant: int = 0) -> str:
    """11 atribut sebagai kalimat sehari-hari (tiga variasi template)."""
    sex = "laki-laki" if raw["sex"] else "perempuan"
    yes_no = {
        "anaemia": ("anemia", "tidak anemia"),
        "high_blood_pressure": ("hipertensi", "tidak hipertensi"),
        "diabetes": ("diabetes", "tidak diabetes"),
        "smoking": ("merokok", "tidak merokok"),
    }
    flag = {k: (yes if raw[k] else no) for k, (yes, no) in yes_no.items()}
    age, ef = _num(raw["age"]), _num(raw["ejection_fraction"])
    cr, na = _num(raw["serum_creatinine"]), _num(raw["serum_sodium"])
    cpk, plt = _num(raw["creatinine_phosphokinase"]), _platelets(raw["platelets"])
    variant %= 3
    if variant == 0:
        return (f"Pasien {sex} {age} tahun, {flag['anaemia']}, fraksi ejeksi {ef}%, kreatinin {cr}, "
                f"natrium {na}, {flag['high_blood_pressure']}, {flag['diabetes']}, {flag['smoking']}, "
                f"CPK {cpk}, trombosit {plt}.")
    if variant == 1:
        return (f"Ada pasien {sex} usia {age} tahun dengan fraksi ejeksi {ef}% dan kreatinin {cr}. "
                f"Natrium {na}, CPK {cpk}, trombosit {plt}. Pasien {flag['anaemia']}, "
                f"{flag['high_blood_pressure']}, {flag['diabetes']}, dan {flag['smoking']}.")
    return (f"Data pasien: {sex}, umur {age} tahun, CPK {cpk}, trombosit {plt}, fraksi ejeksi {ef}%, "
            f"kreatinin serum {cr}, natrium serum {na}; {flag['anaemia']}, {flag['diabetes']}, "
            f"{flag['high_blood_pressure']}, {flag['smoking']}.")


def attribute_summary(raw: Mapping[str, Any]) -> str:
    """Ringkasan 11 atribut untuk gelembung "dikirim langsung ke sistem"."""
    return ", ".join(f"{name}={_num(raw[name]) if raw[name] is not None else '-'}" for name in FEATURE_ORDER)


def dataset_case(number: int, rows: Sequence[Mapping[str, Any]], no_llm: bool) -> Case:
    """Pasien dataset ke-`number` (0, 1, ...) sejak kasus contoh selesai."""
    size = len(rows)
    pass_no, pos = divmod(number, size)
    index = dataset_order(size, pass_no)[pos]
    row = rows[index]
    raw = {name: row[name] for name in FEATURE_ORDER}
    patient_no = EXAMPLE_COUNT + number + 1
    if no_llm:
        step = Step(attribute_summary(raw), "run_supermen", direct=True, raw=raw)
    else:
        step = Step(patient_sentence(raw, number), "run_supermen")
    return Case(f"data-{number}", f"Pasien ke-{patient_no}", f"dari dataset (indeks {row['index']})", (step,),
                label=f"P{patient_no}", dataset_index=int(row["index"]), truth=int(row["DEATH_EVENT"]))


def case_at(auto: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> Case:
    number = auto["case"]
    if number < len(FIXED):
        return FIXED[number]
    return dataset_case(number - len(FIXED), rows, auto["no_llm"])


# ---------- status ----------

def current(state: Mapping[str, Any]) -> dict | None:
    return state.get(AUTO_KEY)


def running(state: Mapping[str, Any]) -> bool:
    auto = current(state)
    return bool(auto and auto["running"])


active = running   # demo tanpa batas: aktif selama berjalan (sampai Kembali ke awal)


def epoch(state: Mapping[str, Any]) -> int:
    return int(state.get(EPOCH_KEY) or 0)


def step_id(auto: Mapping[str, Any]) -> str:
    return f"{auto['epoch']}-{auto['case']}-{auto['step']}-{auto['attempt']}"


def empty_stats() -> dict:
    return {"processed": 0, "looped": 0, "categories": {}, "confidence": {}, "scored": 0, "correct": 0}


def start(state: MutableMapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict:
    state[EPOCH_KEY] = epoch(state) + 1
    auto = {
        "running": True, "paused": False, "epoch": state[EPOCH_KEY], "case": 0, "step": 0,
        "phase": "typing", "await": None, "attempt": 0, "rate_waits": 0, "hold_s": 0.0,
        "notice": None, "skipped": [], "exited": [], "stats": empty_stats(), "last_summary": None,
        "outcome": None, "no_llm": False, "speed": 1, "last_call": None,
    }
    auto["current"] = case_at(auto, rows)
    state[AUTO_KEY] = auto
    state.pop(SIGNAL_KEY, None)
    return auto


def stop(state: MutableMapping[str, Any]) -> None:
    state[AUTO_KEY] = None
    state[EPOCH_KEY] = epoch(state) + 1
    state.pop(SIGNAL_KEY, None)


def toggle_pause(state: MutableMapping[str, Any]) -> None:
    auto = current(state)
    if auto and auto["running"]:
        auto["paused"] = not auto["paused"]


def set_speed(state: MutableMapping[str, Any], speed: Any) -> None:
    auto = current(state)
    if auto:
        auto["speed"] = int(speed) if int(speed or 1) in SPEEDS else 1


def set_no_llm(state: MutableMapping[str, Any], on: bool, rows: Sequence[Mapping[str, Any]]) -> None:
    """Saklar "Tanpa LLM": hanya berlaku untuk pasien dataset (kasus contoh selalu lewat chatbot)."""
    auto = current(state)
    if not auto:
        return
    auto["no_llm"] = bool(on)
    if auto["case"] >= len(FIXED) and auto["step"] == 0 and auto["phase"] == "typing":
        auto["current"] = case_at(auto, rows)     # pasien yang belum dikirim ikut berganti cara


def in_dataset(auto: Mapping[str, Any]) -> bool:
    return auto["case"] >= len(FIXED)


def current_step(auto: Mapping[str, Any]) -> Step:
    steps = auto["current"].steps
    return steps[min(auto["step"], len(steps) - 1)]


def next_case(state: MutableMapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> None:
    auto = current(state)
    auto.update({"case": auto["case"] + 1, "step": 0, "phase": "typing", "await": None,
                 "attempt": 0, "rate_waits": 0, "hold_s": 0.0, "outcome": None})
    auto["current"] = case_at(auto, rows)


def handle_signal(state: MutableMapping[str, Any], kind: str, value: Any,
                  rows: Sequence[Mapping[str, Any]]) -> Send | None:
    """Terapkan aba-aba browser. Mengembalikan pesan yang harus dikirim ke graph (atau None)."""
    auto = current(state)
    if not auto or not auto["running"] or auto["paused"]:
        return None
    if kind == "sent" and auto["phase"] == "typing" and value == step_id(auto):
        auto["phase"] = "waiting"
        auto["hold_s"] = 0.0
        return Send(current_step(auto), auto["current"], new_patient=auto["step"] == 0)
    if kind == "done" and auto["phase"] == "animating" and value and value == auto["await"]:
        finish_step(state, rows)
    return None


def waiting(state: Mapping[str, Any]) -> bool:
    auto = current(state)
    return bool(auto and auto["running"] and auto["phase"] == "waiting")


def finish_step(state: MutableMapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> None:
    """Animasi langkah ini selesai. Langkah terakhir: pasien sudah keluar, catat lalu ganti pasien."""
    auto = current(state)
    case = auto["current"]
    if auto["step"] < len(case.steps) - 1:
        auto.update({"step": auto["step"] + 1, "phase": "typing", "await": None, "attempt": 0, "hold_s": 0.0})
        return
    outcome = auto.get("outcome")
    if case.patient and outcome:
        auto["exited"] = [*auto["exited"], {"label": case.label, "category": outcome["category"]}][-EXIT_KEEP:]
        count(auto["stats"], outcome)
        auto["last_summary"] = {"title": case.title, "label": case.label, **outcome}
    next_case(state, rows)


def count(stats: dict, outcome: Mapping[str, Any]) -> None:
    stats["processed"] += 1
    stats["looped"] += int(bool(outcome["looped"]))
    category = outcome["category"] or "-"
    stats["categories"][category] = stats["categories"].get(category, 0) + 1
    confidence = outcome.get("confidence") or "-"
    stats["confidence"][confidence] = stats["confidence"].get(confidence, 0) + 1
    if outcome.get("correct") is not None:
        stats["scored"] += 1
        stats["correct"] += int(outcome["correct"])


def outcome_of(case: Case, patient: Mapping[str, Any] | None, supermen_path: Sequence[str],
               imputed: Sequence[str] = ()) -> dict:
    """Ringkasan satu pasien dari hasil graph (kategori, probabilitas, keyakinan, putaran)."""
    patient = patient or {}
    path = list(supermen_path or [])
    rounds = path.count("simulation")
    repair = path.count("repair")
    probability = patient.get("probability")
    correct = None
    if case.truth is not None and probability is not None:
        correct = (probability >= 0.5) == bool(case.truth)
    return {
        "category": patient.get("category"), "probability": probability,
        "confidence": patient.get("confidence"), "rounds": rounds, "repairs": repair,
        "imputed": len(imputed or []), "looped": bool(rounds or repair or path.count("report") > 1),
        "correct": correct,
    }


def problem_of(outcome: Mapping[str, Any]) -> str:
    """Masalah yang terdeteksi setelah diproses (untuk pasien dataset)."""
    if outcome["category"] == "REVIEW":
        return "tidak valid (REVIEW)"
    if outcome["repairs"]:
        return "perlu repair"
    if outcome["imputed"]:
        return "diimputasi"
    if outcome["rounds"]:
        return "dekat ambang (diuji ulang lewat simulasi)"
    return "lengkap dan yakin"


def is_retry_later(entry: Mapping[str, Any]) -> bool:
    return bool(entry.get("retry_later"))


def record_turn(state: MutableMapping[str, Any], entry: Mapping[str, Any],
                rows: Sequence[Mapping[str, Any]], outcome: Mapping[str, Any] | None = None,
                now: float | None = None) -> str | None:
    """Setelah balasan langkah ini. Mengembalikan "retry_later" jika halaman harus membuang
    gelembung gagal (pasien yang sama dikirim ulang setelah menunggu, tidak dihitung dua kali)."""
    auto = current(state)
    if not auto or auto["phase"] != "waiting":
        return None
    case = auto["current"]
    if not current_step(auto).direct:
        auto["last_call"] = now
    if is_retry_later(entry):
        auto["rate_waits"] += 1
        if auto["rate_waits"] <= MAX_RATE_WAITS:
            auto.update(phase="typing", attempt=auto["attempt"] + 1, hold_s=RATE_WAIT_S,
                        notice=f"Menunggu batas Groq... {case.title} dicoba lagi dalam {RATE_WAIT_S:.0f} detik.")
            return "retry_later"
        entry = {**entry, "retry_later": False, "error": entry.get("error") or "batas Groq"}
    if entry.get("error") or not entry.get("path"):
        auto["skipped"].append(case.key)
        auto["notice"] = f"{case.title} dilewati: balasan gagal setelah dicoba ulang. Lanjut ke kasus berikutnya."
        next_case(state, rows)
        return "skipped"
    auto.update({"await": entry["id"], "phase": "animating", "notice": None, "rate_waits": 0})
    if outcome:
        auto["outcome"] = dict(outcome)
    return None


def map_overlay(state: Mapping[str, Any]) -> dict:
    """Bagian "demo" payload denah: aba-aba done, jeda, kecepatan, barisan Pintu Keluar."""
    auto = current(state) or {}
    case = auto.get("current")
    last = bool(case) and auto.get("step", 0) >= len(case.steps) - 1
    return {
        "wait": auto.get("await") if auto.get("phase") == "animating" else None,
        "paused": bool(auto.get("paused")),
        "speed": auto.get("speed", 1),
        "leave": bool(case and case.patient and last),
        "exited": list(auto.get("exited") or []),
    }


def typer_data(state: Mapping[str, Any], now: float | None = None) -> dict:
    """Data untuk komponen pengetik di kolom kiri."""
    auto = current(state) or {}
    if not auto:
        return {"step_id": "", "text": "", "phase": "selesai", "paused": False, "label": ""}
    case = auto["current"]
    step = current_step(auto)
    speed = auto.get("speed", 1)
    hold_ms = auto.get("hold_s", 0.0) * 1000
    if not step.direct and auto.get("last_call") is not None and now is not None:
        hold_ms = max(hold_ms, (auto["last_call"] + MIN_GAP_S - now) * 1000)
    if auto["step"] == 0:
        label = f"{case.title}: {case.problem}"
    else:
        label = f"{case.title} · pesan {auto['step'] + 1}/{len(case.steps)}"
    return {
        "step_id": step_id(auto),
        "text": step.text,
        "direct": step.direct,
        "phase": auto["phase"],
        "paused": bool(auto["paused"]),
        "label": label,
        "delay_ms": round((READ_MS if auto["step"] == 0 else 1200) / speed),
        "char_ms": round(38 / speed),
        "send_ms": round(700 / speed),
        "hold_ms": max(0, round(hold_ms)),
        "hold_label": "Menunggu batas Groq..." if auto.get("hold_s") else "Menjaga jeda antarpanggilan Groq...",
    }
