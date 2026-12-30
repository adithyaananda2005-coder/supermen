"""Demo otomatis halaman Konsultasi (Adithya): satu pasien, satu masalah, bergantian, tanpa batas.

Urutan kasus:
1-5. Pasien contoh, masing-masing satu masalah (data kurang, dekat ambang, imputasi,
     salah satuan, tidak valid). Pesannya diketik otomatis lalu dikirim ke graph 6 agen asli.
6.   Penutup: satu pertanyaan umum dan satu pertanyaan di luar cakupan.
7+.  Tanpa batas: pasien dataset UCI (299 pasien, urutan acak seed 42; setelah habis
     diacak ulang). Setiap pasien diberi skenario masalah data deterministik (pola per 6
     pasien) agar semua loop muncul bergantian. Dengan saklar "Tanpa LLM" datanya dikirim
     langsung ke graph supermen. Demo hanya berhenti saat tombol Stop ditekan.

"Kondisi menonjol" dihitung dari 11 atribut pasien itu sendiri (ambang tetap di
HIGHLIGHT_RULES), bukan dikarang: tidak ada gejala di luar dataset.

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
SUMMARY_KEEP = 20        # baris ringkasan pasien sebelumnya di chat
SPEEDS = (1, 2, 4)
READ_MS = 2500           # jeda baca ringkasan sebelum pasien berikutnya mulai diketik
EXAMPLE_COUNT = 5
LOOP_TYPES = ("repair", "simulasi", "revisi laporan")

FEATURE_ORDER = ("age", "anaemia", "creatinine_phosphokinase", "diabetes", "ejection_fraction",
                 "high_blood_pressure", "platelets", "serum_creatinine", "serum_sodium", "sex", "smoking")
NAMES = {
    "age": "usia", "anaemia": "riwayat anemia", "creatinine_phosphokinase": "CPK",
    "diabetes": "riwayat diabetes", "ejection_fraction": "fraksi ejeksi",
    "high_blood_pressure": "riwayat hipertensi", "platelets": "trombosit",
    "serum_creatinine": "kreatinin", "serum_sodium": "natrium", "sex": "jenis kelamin",
    "smoking": "kebiasaan merokok",
}
# Atribut yang boleh "tidak disebut" di pesan pertama (usia dan jenis kelamin selalu disebut).
OMITTABLE = ("creatinine_phosphokinase", "platelets", "serum_sodium", "serum_creatinine",
             "ejection_fraction", "anaemia", "diabetes", "high_blood_pressure", "smoking")
IMPUTABLE = ("creatinine_phosphokinase", "platelets", "serum_sodium", "serum_creatinine", "ejection_fraction")

# Pola skenario masalah data per 6 pasien dataset (deterministik).
SCENARIO_CYCLE = ("lengkap", "kurang_dilengkapi", "lengkap", "salah_satuan", "kurang_imputasi", "mustahil")


@dataclass(frozen=True)
class Step:
    text: str
    expect: str                         # cabang chat yang diharapkan (route_after_chat_intake)
    direct: bool = False                # kirim langsung ke graph 6 agen (tanpa chatbot)
    raw: dict | None = None             # atribut yang disebut pesan ini (langsung: 11 atribut)


@dataclass(frozen=True)
class Case:
    key: str
    title: str                          # "Pasien ke-7" / "Penutup"
    problem: str                        # masalah data (contoh) atau label skenario uji
    steps: tuple[Step, ...]
    label: str = ""                     # label di Pintu Keluar
    patient: bool = True                # False: pertanyaan penutup (tidak ada pasien)
    number: int = 0                     # nomor pasien sejak demo dimulai (1, 2, ...)
    highlights: str = ""                # kondisi menonjol dari nilai pasien
    scenario: str = ""                  # lengkap / kurang_dilengkapi / ... ("" untuk contoh)
    dataset_index: int | None = None
    truth: int | None = None            # DEATH_EVENT asli (pasien dataset)
    expected: dict = field(default_factory=dict)

    @property
    def header(self) -> str:
        if not self.patient:
            return f"{self.title} · {self.problem}"
        return f"{self.title} · {self.highlights} · {self.problem}"

    @property
    def scored(self) -> bool:
        """Ikut akurasi berjalan: pasien dataset tanpa skenario uji."""
        return self.dataset_index is not None and self.scenario == "lengkap"


@dataclass(frozen=True)
class Send:
    step: Step
    case: Case
    new_patient: bool


# ---------- angka dan kalimat ----------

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


# Kondisi menonjol: (atribut, syarat, teks, keparahan). Hanya 11 atribut dataset.
# Nilai lab di luar batas (keparahan 1 + simpangan relatif) selalu di atas riwayat ya/tidak.
HIGHLIGHT_RULES = (
    ("ejection_fraction", lambda v: v < 30, lambda v: f"fraksi ejeksi rendah ({_num(v)}%)", lambda v: 1 + (30 - v) / 30),
    ("serum_creatinine", lambda v: v > 1.5, lambda v: f"kreatinin tinggi ({_num(v)})", lambda v: 1 + (v - 1.5) / 1.5),
    ("serum_sodium", lambda v: v < 135, lambda v: f"natrium rendah ({_num(v)})", lambda v: 1 + (135 - v) / 10),
    ("creatinine_phosphokinase", lambda v: v > 1000, lambda v: f"CPK tinggi ({_num(v)})", lambda v: 1 + (v - 1000) / 1000),
    ("platelets", lambda v: v < 150000, lambda v: f"trombosit rendah ({_platelets(v)})", lambda v: 1 + (150000 - v) / 150000),
    ("age", lambda v: v > 75, lambda v: f"usia lanjut ({_num(v)} tahun)", lambda v: 1 + (v - 75) / 15),
    ("anaemia", lambda v: v == 1, lambda v: "anemia", lambda v: 0.05),
    ("high_blood_pressure", lambda v: v == 1, lambda v: "hipertensi", lambda v: 0.04),
    ("diabetes", lambda v: v == 1, lambda v: "diabetes", lambda v: 0.03),
    ("smoking", lambda v: v == 1, lambda v: "merokok", lambda v: 0.02),
)


def highlights(raw: Mapping[str, Any], exclude: Sequence[str] = (), limit: int = 3) -> str:
    """1-3 kondisi paling menonjol dari nilai pasien, atau "tidak ada nilai menonjol".

    `exclude`: atribut yang tidak diterima sistem dalam satuan benar (tidak disebut,
    salah satuan, atau mustahil), agar header tidak menyebut nilai yang bukan milik pesan.
    """
    found = []
    for order, (name, test, text, severity) in enumerate(HIGHLIGHT_RULES):
        value = raw.get(name)
        if name in exclude or value is None:
            continue
        value = float(value)
        if test(value):
            found.append((-severity(value), order, text(value)))
    found.sort()
    return ", ".join(t for _, _, t in found[:limit]) or "tidak ada nilai menonjol"


def _flag(name: str, value: Any) -> str:
    yes, no = {
        "anaemia": ("anemia", "tidak anemia"), "high_blood_pressure": ("hipertensi", "tidak hipertensi"),
        "diabetes": ("diabetes", "tidak diabetes"), "smoking": ("merokok", "tidak merokok"),
    }[name]
    return yes if value else no


def _lab(name: str, value: Any, unit: str = "") -> str:
    if name == "ejection_fraction":
        return f"fraksi ejeksi {_num(value)}" + ("" if unit == "pecahan" else "%")
    if name == "serum_creatinine":
        return f"kreatinin {_num(value)}" + (" µmol/L" if unit == "umol" else "")
    if name == "serum_sodium":
        return f"natrium {_num(value)}"
    if name == "creatinine_phosphokinase":
        return f"CPK {_num(value)}"
    if name == "platelets":
        return f"trombosit {_platelets(value)}"
    raise KeyError(name)


LAB_ORDER = ("ejection_fraction", "serum_creatinine", "serum_sodium", "creatinine_phosphokinase", "platelets")
FLAG_ORDER = ("anaemia", "high_blood_pressure", "diabetes", "smoking")


def clauses(raw: Mapping[str, Any], names: Sequence[str], units: Mapping[str, str] | None = None) -> list[str]:
    units = units or {}
    out = []
    for name in names:
        if raw.get(name) is None:
            continue
        out.append(_lab(name, raw[name], units.get(name, "")) if name in LAB_ORDER else _flag(name, raw[name]))
    return out


def patient_sentence(raw: Mapping[str, Any], variant: int = 0, units: Mapping[str, str] | None = None) -> str:
    """Atribut yang disebut (nilai None = tidak disebut) sebagai kalimat sehari-hari (4 template)."""
    sex = "laki-laki" if raw["sex"] else "perempuan"
    age = _num(raw["age"])
    labs = clauses(raw, LAB_ORDER, units)
    flags = clauses(raw, FLAG_ORDER, units)
    variant %= 4
    if variant == 0:
        body = ", ".join([*flags[:1], *labs, *flags[1:]])
        return f"Pasien {sex} {age} tahun, {body}."
    if variant == 1:
        lab = ", ".join(labs) or "hasil lab belum ada"
        flag = ", ".join(flags)
        return f"Ada pasien {sex} usia {age} tahun. Hasil lab: {lab}." + (f" Riwayat: {flag}." if flag else "")
    if variant == 2:
        return f"Data pasien: {sex}, umur {age} tahun; " + "; ".join([*labs, *flags]) + "."
    lab = " dan ".join([", ".join(labs[:-1]), labs[-1]]) if len(labs) > 1 else (labs[0] if labs else "")
    flag = ", ".join(flags)
    text = f"Tolong cek pasien {sex} berumur {age} tahun"
    text += f" dengan {lab}" if lab else ""
    return text + (f"; pasien {flag}." if flag else ".")


def attribute_summary(raw: Mapping[str, Any]) -> str:
    """Ringkasan 11 atribut untuk gelembung "dikirim langsung ke sistem"."""
    return ", ".join(f"{name}={_num(raw[name]) if raw[name] is not None else '-'}" for name in FEATURE_ORDER)


# ---------- kasus contoh dan penutup ----------

P001_RAW = {"age": 65, "anaemia": 1, "creatinine_phosphokinase": 582, "diabetes": 0, "ejection_fraction": 20,
            "high_blood_pressure": 1, "platelets": 265000, "serum_creatinine": 1.9, "serum_sodium": 130,
            "sex": 1, "smoking": 0}
UJI_282_RAW = {"age": 42, "anaemia": 0, "creatinine_phosphokinase": 64, "diabetes": 0, "ejection_fraction": 30,
               "high_blood_pressure": 0, "platelets": 215000, "serum_creatinine": 3.8, "serum_sodium": 128,
               "sex": 1, "smoking": 1}
P001_TEXT_9 = ("Pasien laki-laki 65 tahun, anemia, fraksi ejeksi 20%, kreatinin 1,9, natrium 130, "
               "hipertensi, tidak diabetes, tidak merokok.")
P001_REST = "CPK 582, trombosit 265 ribu."


def _only(raw: Mapping[str, Any], names: Sequence[str]) -> dict:
    return {k: (raw[k] if k in names else None) for k in FEATURE_ORDER}


def _without(raw: Mapping[str, Any], names: Sequence[str]) -> dict:
    return {k: (None if k in names else raw[k]) for k in FEATURE_ORDER}


def _example(n: int, key: str, problem: str, steps, raw, exclude=(), **kw) -> Case:
    return Case(key, f"Pasien ke-{n}", f"contoh: {problem}", tuple(steps), label=f"P{n}", number=n,
                highlights=highlights(raw, exclude), **kw)


_P001_PART2 = ("creatinine_phosphokinase", "platelets")
EXAMPLES: tuple[Case, ...] = (
    _example(1, "p1", "data belum lengkap, lalu dilengkapi", (
        Step(P001_TEXT_9, "ask_missing", raw=_without(P001_RAW, _P001_PART2)),
        Step(P001_REST, "run_supermen", raw=_only(P001_RAW, _P001_PART2)),
    ), P001_RAW, expected={"category": "HIGH", "probability": 85.72, "confidence": "TINGGI", "rounds": 0}),
    # Data uji indeks 282 (UJI-282): 11 atribut dalam satu kalimat.
    _example(2, "p2", "prediksi dekat ambang 60%", (
        Step("Pasien laki-laki 42 tahun, tidak anemia, CPK 64, tidak diabetes, fraksi ejeksi 30%, "
             "tidak hipertensi, trombosit 215 ribu, kreatinin 3,8, natrium 128, merokok.", "run_supermen",
             raw=dict(UJI_282_RAW)),
    ), UJI_282_RAW, expected={"category": "HIGH", "confidence": "RENDAH", "rounds": 2}),
    # P001 tanpa fraksi ejeksi dan kreatinin: ditanya sekali, lalu diimputasi.
    _example(3, "p3", "dua data kosong (fraksi ejeksi dan kreatinin): diimputasi", (
        Step("Pasien laki-laki 65 tahun, anemia, natrium 130, hipertensi, tidak diabetes, tidak merokok, "
             "CPK 582, trombosit 265 ribu.", "ask_missing",
             raw=_without(P001_RAW, ("ejection_fraction", "serum_creatinine"))),
        Step("Fraksi ejeksi dan kreatinin tidak tersedia.", "run_supermen", raw={}),
    ), P001_RAW, exclude=("ejection_fraction", "serum_creatinine"), expected={"category": "UNCERTAIN", "rounds": 1}),
    _example(4, "p4", "salah satuan: fraksi ejeksi ditulis 0,2", (
        Step("Pasien laki-laki 65 tahun, anemia, fraksi ejeksi 0,2, kreatinin 1,9, natrium 130, "
             "hipertensi, tidak diabetes, tidak merokok, CPK 582, trombosit 265 ribu.", "run_supermen",
             raw={**P001_RAW, "ejection_fraction": 0.2}),
    ), P001_RAW, exclude=("ejection_fraction",), expected={"category": "HIGH", "repair": True}),
    _example(5, "p5", "data tidak valid: fraksi ejeksi 150", (
        Step("Pasien laki-laki 65 tahun, anemia, fraksi ejeksi 150%, kreatinin 1,9, natrium 130, "
             "hipertensi, tidak diabetes, tidak merokok, CPK 582, trombosit 265 ribu.", "run_supermen",
             raw={**P001_RAW, "ejection_fraction": 150}),
    ), P001_RAW, exclude=("ejection_fraction",), expected={"category": "REVIEW"}),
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


def scenario_of(number: int) -> str:
    return SCENARIO_CYCLE[number % len(SCENARIO_CYCLE)]


def _names(names: Sequence[str]) -> str:
    words = [NAMES[n] for n in names]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " dan " + words[-1]


def dataset_case(number: int, rows: Sequence[Mapping[str, Any]], no_llm: bool) -> Case:
    """Pasien dataset ke-`number` (0, 1, ...) sejak kasus contoh selesai, dengan skenarionya."""
    size = len(rows)
    pass_no, pos = divmod(number, size)
    index = dataset_order(size, pass_no)[pos]
    row = rows[index]
    raw = {name: row[name] for name in FEATURE_ORDER}
    rng = random.Random(f"{DATASET_SEED}-{number}")
    scenario = scenario_of(number)
    if no_llm and scenario == "kurang_dilengkapi":
        scenario = "kurang_imputasi"          # tanpa chatbot tidak ada yang bertanya balik
    variant = number
    exclude: tuple[str, ...] = ()
    units: dict[str, str] = {}
    sent = dict(raw)                          # nilai yang diterima sistem
    if scenario == "lengkap":
        problem = "data lengkap"
        steps = [Step(patient_sentence(raw, variant), "run_supermen", raw=dict(raw))]
    elif scenario == "kurang_dilengkapi":
        missing = tuple(sorted(rng.sample(OMITTABLE, rng.choice((1, 2))), key=FEATURE_ORDER.index))
        first = _without(raw, missing)
        problem = f"skenario uji: {_names(missing)} tidak disebut, lalu dilengkapi"
        steps = [Step(patient_sentence(first, variant), "ask_missing", raw=first),
                 Step("Tambahan data: " + ", ".join(clauses(raw, missing)) + ".", "run_supermen",
                      raw=_only(raw, missing))]
    elif scenario == "kurang_imputasi":
        missing = tuple(sorted(rng.sample(IMPUTABLE, rng.choice((1, 2))), key=FEATURE_ORDER.index))
        first = sent = _without(raw, missing)
        exclude = missing
        problem = f"skenario uji: {_names(missing)} tidak tersedia (diimputasi)"
        steps = [Step(patient_sentence(first, variant), "ask_missing", raw=first),
                 Step(f"Data {_names(missing)} tidak tersedia.", "run_supermen", raw={})]
    elif scenario == "salah_satuan":
        if rng.random() < 0.5:
            sent = {**raw, "ejection_fraction": round(float(raw["ejection_fraction"]) / 100, 2)}
            units, exclude = {"ejection_fraction": "pecahan"}, ("ejection_fraction",)
            problem = "skenario uji: salah satuan (fraksi ejeksi ditulis pecahan)"
        else:
            sent = {**raw, "serum_creatinine": round(float(raw["serum_creatinine"]) * 88.4)}
            units, exclude = {"serum_creatinine": "umol"}, ("serum_creatinine",)
            problem = "skenario uji: salah satuan (kreatinin dalam µmol/L)"
        steps = [Step(patient_sentence(sent, variant, units), "run_supermen", raw=dict(sent))]
    else:  # mustahil
        value = rng.choice((120, 150, 180))
        sent = {**raw, "ejection_fraction": value}
        exclude = ("ejection_fraction",)
        problem = f"skenario uji: nilai mustahil (fraksi ejeksi {value}%)"
        steps = [Step(patient_sentence(sent, variant), "run_supermen", raw=dict(sent))]
    if no_llm:
        steps = [Step(attribute_summary(sent), "run_supermen", direct=True, raw=dict(sent))]
    patient_no = EXAMPLE_COUNT + number + 1
    return Case(f"data-{number}", f"Pasien ke-{patient_no}", problem, tuple(steps), label=f"P{patient_no}",
                number=patient_no, highlights=highlights(raw, exclude), scenario=scenario,
                dataset_index=int(row["index"]), truth=int(row["DEATH_EVENT"]))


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


active = running   # demo tanpa batas: aktif sampai tombol Stop


def epoch(state: Mapping[str, Any]) -> int:
    return int(state.get(EPOCH_KEY) or 0)


def step_id(auto: Mapping[str, Any]) -> str:
    return f"{auto['epoch']}-{auto['case']}-{auto['step']}-{auto['attempt']}"


def empty_stats() -> dict:
    return {"processed": 0, "looped": 0, "loops": {name: 0 for name in LOOP_TYPES},
            "categories": {}, "confidence": {}, "scored": 0, "correct": 0}


def start(state: MutableMapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict:
    state[EPOCH_KEY] = epoch(state) + 1
    auto = {
        "running": True, "paused": False, "epoch": state[EPOCH_KEY], "case": 0, "step": 0,
        "phase": "typing", "await": None, "attempt": 0, "rate_waits": 0, "hold_s": 0.0,
        "notice": None, "skipped": [], "exited": [], "summaries": [], "stats": empty_stats(),
        "last_summary": None, "outcome": None, "no_llm": False, "speed": 1, "last_call": None,
    }
    auto["current"] = case_at(auto, rows)
    state[AUTO_KEY] = auto
    state.pop(SIGNAL_KEY, None)
    return auto


def stop(state: MutableMapping[str, Any]) -> None:
    """Tombol Stop: satu-satunya cara demo berhenti."""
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
        summary = {"title": case.title, "label": case.label, "number": case.number,
                   "highlights": case.highlights, "problem": case.problem, **outcome}
        auto["last_summary"] = summary
        auto["summaries"] = [*auto["summaries"], summary][-SUMMARY_KEEP:]
    next_case(state, rows)


def count(stats: dict, outcome: Mapping[str, Any]) -> None:
    stats["processed"] += 1
    stats["looped"] += int(bool(outcome["looped"]))
    for name in LOOP_TYPES:
        stats["loops"][name] += int(bool(outcome["loops"].get(name)))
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
    revisions = max(0, path.count("report") - 1)
    probability = patient.get("probability")
    correct = None
    if case.scored and probability is not None:
        correct = (probability >= 0.5) == bool(case.truth)
    loops = {"repair": repair, "simulasi": rounds, "revisi laporan": revisions}
    return {
        "category": patient.get("category"), "probability": probability,
        "confidence": patient.get("confidence"), "rounds": rounds, "repairs": repair,
        "revisions": revisions, "imputed": len(imputed or []), "loops": loops,
        "looped": bool(rounds or repair or revisions), "correct": correct,
    }


def problem_of(outcome: Mapping[str, Any]) -> str:
    """Masalah yang terdeteksi setelah diproses."""
    if outcome["category"] == "REVIEW":
        return "tidak valid (REVIEW)"
    if outcome["repairs"]:
        return "perlu repair"
    if outcome["imputed"]:
        return "diimputasi"
    if outcome["rounds"]:
        return "dekat ambang (diuji ulang lewat simulasi)"
    return "lengkap dan yakin"


def summary_line(summary: Mapping[str, Any]) -> str:
    """Satu baris ringkasan pasien sebelumnya (nomor, kondisi, kategori, probabilitas, keyakinan, putaran)."""
    prob = "" if summary.get("probability") is None else f" {summary['probability']:.2%}"
    conf = f"keyakinan {summary['confidence']}" if summary.get("confidence") else "tanpa keyakinan"
    return (f"{summary['label']} · {summary['highlights']} · {summary['category'] or '-'}{prob} · "
            f"{conf} · {summary['rounds']} putaran")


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
