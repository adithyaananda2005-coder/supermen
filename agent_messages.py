"""Pesan antaragen Supermen: template kalimat per fungsi, tanpa LLM.

Fase 8: graph produk punya 6 agen (AGENTS). Setiap langkah agen menghasilkan satu
pesan dari agen itu ke agen berikutnya (build_agent_message): kalimatnya gabungan
kalimat fungsi lama yang dipanggil agen pada langkah itu (build_message per fungsi).
graph.build_graph() lama (alat uji) masih memakai build_message per node.
Teks dibuat dari TEMPLATES; setiap angka di teks berasal dari `data`, dan
`data` disalin dari State (sebelum/sesudah fungsi berjalan).

Cara mengedit kalimat (PR kecil per pemilik agen):
- Ubah teks di TEMPLATES["<agen>"] saja. Nama placeholder {seperti_ini} jangan
  diganti, karena diisi kode. Jangan menulis angka langsung di kalimat.
- Pemilik: intake, repair, recommendation, report, reviewer, safe_report = Devina;
  cleaning, classification, evaluator, simulation = Niken; triage dan agen chat
  (chat_intake, ask_missing, general_answer, out_of_scope, chat_response) = Adithya.
"""
from collections.abc import Mapping
from typing import Any

from schema import FEATURES, MAX_REVIEW_ROUNDS, NEAR_BAND, SPLIT_VOTE_RANGE
from state import AgentMessage, MessageKind

USER = "pengguna"  # penerima untuk pesan terakhir sebelum graph selesai

# ---------- 6 agen (fase 8) ----------
# nama node -> label, fungsi lama yang dipanggil (urutan), pemilik fungsi lama.
AGENTS: dict[str, dict[str, Any]] = {
    "penerima": {
        "label": "Agen Penerima",
        "functions": ("chat_intake", "general_answer", "out_of_scope", "ask_missing", "intake", "repair"),
        "owner": "Devina (intake, repair) + Adithya (bagian chat)",
        "task": "Membaca pesan, menjawab pertanyaan/menolak di luar cakupan, menanyakan data kurang, "
                "memvalidasi 11 atribut, dan memperbaiki satuan yang jelas salah.",
    },
    "data": {
        "label": "Agen Data", "functions": ("cleaning",), "owner": "Niken",
        "task": "Menyiapkan data untuk model dan mengimputasi atribut kosong (median data latih).",
    },
    "prediksi": {
        "label": "Agen Prediksi", "functions": ("classification",), "owner": "Niken",
        "task": "Menghitung probabilitas DEATH_EVENT dengan Random Forest.",
    },
    "triase": {
        "label": "Agen Triase", "functions": ("triage",), "owner": "Adithya",
        "task": "Menentukan kategori LOW/UNCERTAIN/HIGH dari ambang 30% dan 60%, "
                "dan menimbang hasil uji ulang simulasi.",
    },
    "evaluasi": {
        "label": "Agen Evaluasi", "functions": ("evaluator", "simulation"), "owner": "Niken",
        "task": "Menilai keyakinan (TINGGI/SEDANG/RENDAH) dan menjalankan uji ulang simulasi "
                "untuk pasien dekat ambang.",
    },
    "laporan": {
        "label": "Agen Laporan",
        "functions": ("recommendation", "report", "reviewer", "safe_report", "chat_response"),
        "owner": "Devina (+ Adithya: chat_response)",
        "task": "Menyusun rekomendasi dan laporan, memeriksa laporan sendiri (revisi), "
                "laporan aman, dan balasan ke pengguna.",
    },
}
AGENT_NAMES = tuple(AGENTS)
AGENT_LABELS = {name: info["label"] for name, info in AGENTS.items()}
FUNCTION_AGENT = {fn: name for name, info in AGENTS.items() for fn in info["functions"]}
# Putaran loop milik agen pengirim (field penghitung di State).
AGENT_ROUND_FIELD = {"penerima": "repair_attempts", "triase": "simulation_round",
                     "evaluasi": "simulation_round", "laporan": "review_round"}

# (kunci template) -> kalimat. Placeholder diisi format_value() dari `data`.
TEMPLATES: dict[str, dict[str, str]] = {
    # Fungsi percakapan (dipanggil Agen Penerima dan Agen Laporan).
    "chat_intake": {
        "lanjut": "Data cukup: {filled} dari {total} atribut terkumpul. Saya periksa validitasnya.",
        "kurang": "Pesan pengguna dibaca: {filled} dari {total} atribut terkumpul.",
        "pertanyaan": "Pesan berisi pertanyaan tentang sistem, dijawab di meja informasi.",
        "luar_cakupan": "Pesan di luar cakupan prioritisasi risiko gagal jantung.",
    },
    "ask_missing": {
        "tanya": "Mohon lengkapi {missing_fields}.",
    },
    "general_answer": {
        "jawab": "Pertanyaan tentang sistem dijawab singkat. Ini simulasi akademik, bukan diagnosis.",
    },
    "out_of_scope": {
        "tolak": "Maaf, di luar cakupan. Saya hanya membantu prioritisasi risiko gagal jantung.",
    },
    "chat_response": {
        "kirim": "Hasil dikirim ke pengguna: kategori {category}, probabilitas {probability}.",
        "kirim_review": "Data perlu diperiksa ulang (REVIEW). Catatan validasi dikirim ke pengguna.",
    },
    "intake": {
        "valid_lengkap": "Data lolos validasi dan lengkap. Silakan diproses.",
        "valid_kosong": "Data lolos validasi; {missing} atribut kosong perlu diimputasi: {missing_fields}.",
        "minta_perbaikan": "{field} = {value} tidak valid ({reason}). Mohon periksa satuannya.",
        "tidak_valid": "Data tidak valid ({notes} catatan). Prediksi tidak dijalankan: REVIEW.",
    },
    "repair": {
        "diperbaiki": "Saya ubah {changes}. Mohon validasi ulang.",
        "tidak_berubah": "Tidak ada aturan perbaikan yang cocok. Mohon validasi ulang.",
    },
    "cleaning": {
        "lengkap": "Data siap untuk model, tanpa imputasi.",
        "imputasi": "Data siap untuk model. Diimputasi: {imputed_fields}.",
    },
    "classification": {
        "probabilitas": "Probabilitas DEATH_EVENT dari model klasifikasi: {probability}.",
    },
    "triage": {
        "awal": "Putaran {round}: kategori {category} dari probabilitas {probability}.",
        "naik": "Putaran {round}: naik ke {category}; {share_not_low} skenario simulasi bukan LOW.",
        "tetap": "Putaran {round}: kategori {category} dipertahankan setelah simulasi.",
    },
    "evaluator": {
        "minta_simulasi": "Keyakinan belum cukup ({reasons}). Mohon uji ketahanan putaran {next_round}.",
        "yakin": "Keyakinan {confidence}: margin {margin} dari ambang terdekat.",
        "selesai_simulasi": "Keyakinan {confidence} setelah {rounds} putaran simulasi ({flip_rate} berganti kategori).",
    },
    "simulation": {
        "hasil": "Putaran {round}: {n_scenarios} skenario, {flip_rate} berganti kategori, "
                 "probabilitas {p_min} sampai {p_max}.",
        "hasil_lr": "Putaran {round}: {n_scenarios} skenario, {flip_rate} berganti kategori, "
                    "probabilitas {p_min} sampai {p_max}. LogReg {probability_lr} "
                    "(hanya informasi, tidak ikut memutuskan).",
    },
    "recommendation": {
        "siap": "Rekomendasi untuk kategori {category} sudah disusun.",
    },
    "report": {
        "siap": "Laporan siap diperiksa.",
        "revisi": "Laporan revisi ke-{revision} siap diperiksa.",
        "selesai": "Laporan selesai disusun.",
    },
    "reviewer": {
        "lolos": "Laporan lolos pemeriksaan dan sesuai data.",
        "minta_revisi": "Mohon revisi: {notes}.",
        "batas": "Batas {max_rounds} revisi tercapai. Gunakan laporan aman.",
    },
    "safe_report": {
        "kirim": "Laporan aman dikirim; perlu tinjauan tenaga kesehatan.",
    },
}

# Jenis pesan per (agen, kunci template).
KINDS: dict[tuple[str, str], MessageKind] = {
    ("chat_intake", "lanjut"): "request",
    ("chat_intake", "kurang"): "info",
    ("chat_intake", "pertanyaan"): "info",
    ("chat_intake", "luar_cakupan"): "info",
    ("ask_missing", "tanya"): "request",
    ("general_answer", "jawab"): "info",
    ("out_of_scope", "tolak"): "decision",
    ("chat_response", "kirim"): "decision",
    ("chat_response", "kirim_review"): "decision",
    ("intake", "valid_lengkap"): "info",
    ("intake", "valid_kosong"): "info",
    ("intake", "minta_perbaikan"): "request",
    ("intake", "tidak_valid"): "decision",
    ("repair", "diperbaiki"): "feedback",
    ("repair", "tidak_berubah"): "feedback",
    ("cleaning", "lengkap"): "info",
    ("cleaning", "imputasi"): "info",
    ("classification", "probabilitas"): "info",
    ("triage", "awal"): "decision",
    ("triage", "naik"): "decision",
    ("triage", "tetap"): "decision",
    ("evaluator", "minta_simulasi"): "request",
    ("evaluator", "yakin"): "decision",
    ("evaluator", "selesai_simulasi"): "decision",
    ("simulation", "hasil"): "feedback",
    ("simulation", "hasil_lr"): "feedback",
    ("recommendation", "siap"): "info",
    ("report", "siap"): "info",
    ("report", "revisi"): "feedback",
    ("report", "selesai"): "info",
    ("reviewer", "lolos"): "decision",
    ("reviewer", "minta_revisi"): "feedback",
    ("reviewer", "batas"): "decision",
    ("safe_report", "kirim"): "info",
}

# Placeholder yang ditulis sebagai persen; sisanya angka biasa.
PERCENT_KEYS = {"probability": 2, "probability_lr": 2, "p_min": 2, "p_max": 2,
                "flip_rate": 0, "share_not_low": 0}
DECIMAL_KEYS = {"margin": 3, "vote_fraction": 2}


def format_value(key: str, value: Any) -> str:
    """Format satu nilai `data` untuk kalimat. Dipakai juga oleh tes angka."""
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "ya" if value else "tidak"
    if isinstance(value, float) and key in PERCENT_KEYS:
        return f"{value:.{PERCENT_KEYS[key]}%}"
    if isinstance(value, float) and key in DECIMAL_KEYS:
        return f"{value:.{DECIMAL_KEYS[key]}f}"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def render(sender: str, template: str, data: Mapping[str, Any]) -> str:
    return TEMPLATES[sender][template].format(
        **{key: format_value(key, value) for key, value in data.items()}
    )


def _is_empty(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _share_not_low(results: list) -> float | None:
    counts = results[-1].get("category_counts") if results and isinstance(results[-1], dict) else None
    if not isinstance(counts, dict):
        return None
    total = sum(int(counts.get(k, 0)) for k in ("LOW", "UNCERTAIN", "HIGH"))
    if total <= 0:
        return None
    return (int(counts.get("UNCERTAIN", 0)) + int(counts.get("HIGH", 0))) / total


# ---------- pemilihan template per agen ----------
# Setiap fungsi menerima State sebelum node (before), State sesudah (after) dan
# penerima, lalu mengembalikan (kunci template, data).

def _intake(before, after, receiver):
    if receiver == "repair":
        hint = (after.get("repair_hints") or [{}])[0]
        return "minta_perbaikan", {
            "field": hint.get("field"), "value": hint.get("value"), "reason": hint.get("reason"),
        }
    if receiver == "cleaning":
        raw = after.get("raw_input") or {}
        missing = [name for name in FEATURES if _is_empty(raw.get(name))]
        if not missing:
            return "valid_lengkap", {}
        return "valid_kosong", {"missing": len(missing), "missing_fields": ", ".join(missing)}
    return "tidak_valid", {"notes": len(after.get("validation_notes") or [])}


def _repair(before, after, receiver):
    old = before.get("raw_input") or {}
    new = after.get("raw_input") or {}
    changes = [
        f"{name}: {old.get(name)} -> {new.get(name)}"
        for name in FEATURES if old.get(name) != new.get(name)
    ]
    if not changes:
        return "tidak_berubah", {}
    return "diperbaiki", {"changes": "; ".join(changes)}


def _cleaning(before, after, receiver):
    fields = after.get("imputed_fields") or []
    if not fields:
        return "lengkap", {}
    return "imputasi", {"imputed_fields": ", ".join(fields)}


def _classification(before, after, receiver):
    return "probabilitas", {"probability": after.get("probability_rf")}


def _triage(before, after, receiver):
    data = {
        "round": int(after.get("simulation_round") or 0),
        "category": after.get("risk_category"),
        "probability": after.get("probability_rf"),
    }
    if data["round"] == 0:
        return "awal", data
    previous = (before.get("decision_history") or [{}])[-1].get("category")
    if previous == "LOW" and data["category"] == "UNCERTAIN":
        return "naik", {**data, "share_not_low": _share_not_low(after.get("simulation_results") or [])}
    return "tetap", data


def _evaluator(before, after, receiver):
    evaluation = after.get("evaluation") or {}
    rounds = int(after.get("simulation_round") or 0)
    results = after.get("simulation_results") or []
    if receiver == "simulation":
        reasons, data = [], {"next_round": rounds + 1}
        margin = evaluation.get("margin")
        vote = evaluation.get("vote_fraction")
        if rounds == 0:
            if isinstance(margin, (int, float)) and margin < NEAR_BAND:
                reasons.append("margin {margin} dari ambang")
                data["margin"] = float(margin)
            low, high = SPLIT_VOTE_RANGE
            if isinstance(vote, (int, float)) and low <= vote <= high:
                reasons.append("suara pohon terbelah {vote_fraction}")
                data["vote_fraction"] = float(vote)
            if evaluation.get("imputed_key"):
                reasons.append("atribut kunci diimputasi: {imputed_key}")
                data["imputed_key"] = ", ".join(evaluation["imputed_key"])
        elif results:
            reasons.append("hasil putaran sebelumnya {flip_rate} berganti kategori")
            data["flip_rate"] = float(results[-1].get("flip_rate"))
        if not reasons:
            reasons.append("diminta evaluator")
        data["reasons"] = "; ".join(reasons).format(
            **{k: format_value(k, v) for k, v in data.items()}
        )
        return "minta_simulasi", data
    if rounds == 0:
        return "yakin", {"confidence": after.get("confidence"), "margin": evaluation.get("margin")}
    flip = results[-1].get("flip_rate") if results else None
    return "selesai_simulasi", {
        "confidence": after.get("confidence"), "rounds": rounds,
        "flip_rate": None if flip is None else float(flip),
    }


def _simulation(before, after, receiver):
    result = (after.get("simulation_results") or [{}])[-1]
    data = {
        "round": result.get("round"),
        "n_scenarios": result.get("n_scenarios"),
        "flip_rate": result.get("flip_rate"),
        "p_min": result.get("p_min"),
        "p_max": result.get("p_max"),
    }
    second = result.get("second_opinion")
    if isinstance(second, dict):
        return "hasil_lr", {**data, "probability_lr": second.get("probability_lr")}
    return "hasil", data


def _recommendation(before, after, receiver):
    return "siap", {"category": after.get("risk_category")}


def _report(before, after, receiver):
    if receiver != "reviewer":  # graph linear: laporan langsung keluar
        return "selesai", {}
    if before.get("review_passed") is False:
        return "revisi", {"revision": int(before.get("review_round") or 0)}
    return "siap", {}


def _reviewer(before, after, receiver):
    if receiver == "report":
        return "minta_revisi", {"notes": "; ".join(after.get("review_notes") or []) or "-"}
    if receiver == "safe_report":
        return "batas", {"max_rounds": MAX_REVIEW_ROUNDS}
    return "lolos", {}


def _safe_report(before, after, receiver):
    return "kirim", {}


def _filled(state) -> list[str]:
    collected = state.get("collected_input") or {}
    return [name for name in FEATURES if collected.get(name) is not None]


# Nama atribut yang mudah dibaca di gelembung permintaan data.
READABLE = {
    "age": "umur", "sex": "jenis kelamin", "ejection_fraction": "fraksi ejeksi",
    "serum_creatinine": "kreatinin", "serum_sodium": "natrium", "creatinine_phosphokinase": "CPK",
    "platelets": "trombosit", "anaemia": "anemia", "diabetes": "diabetes",
    "high_blood_pressure": "hipertensi", "smoking": "merokok",
}


def readable_list(names: list[str]) -> str:
    words = [READABLE.get(n, n) for n in names]
    if len(words) <= 1:
        return "".join(words) or "-"
    return ", ".join(words[:-1]) + " dan " + words[-1]


def _chat_intake(before, after, receiver):
    if receiver == "general_answer":
        return "pertanyaan", {}
    if receiver == "out_of_scope":
        return "luar_cakupan", {}
    data = {"filled": len(_filled(after)), "total": len(FEATURES)}
    return ("kurang" if receiver == "ask_missing" else "lanjut"), data


def _ask_missing(before, after, receiver):
    filled = set(_filled(after))
    return "tanya", {"missing_fields": readable_list([n for n in FEATURES if n not in filled])}


def _general_answer(before, after, receiver):
    return "jawab", {}


def _out_of_scope(before, after, receiver):
    return "tolak", {}


def _chat_response(before, after, receiver):
    if after.get("risk_category") == "REVIEW":
        return "kirim_review", {}
    return "kirim", {"category": after.get("risk_category"), "probability": after.get("probability_rf")}


CHOOSERS = {
    "chat_intake": _chat_intake, "ask_missing": _ask_missing, "chat_response": _chat_response,
    "general_answer": _general_answer, "out_of_scope": _out_of_scope,
    "intake": _intake, "repair": _repair, "cleaning": _cleaning,
    "classification": _classification, "triage": _triage, "evaluator": _evaluator,
    "simulation": _simulation, "recommendation": _recommendation, "report": _report,
    "reviewer": _reviewer, "safe_report": _safe_report,
}

# Pesan masuk putaran loop milik pengirimnya.
ROUND_FIELD = {
    "intake": "repair_attempts", "repair": "repair_attempts",
    "triage": "simulation_round", "evaluator": "simulation_round", "simulation": "simulation_round",
    "report": "review_round", "reviewer": "review_round", "safe_report": "review_round",
}


def build_message(
    sender: str, before: Mapping[str, Any], after: Mapping[str, Any], receiver: str, step: int
) -> AgentMessage:
    """Satu pesan dari `sender` ke `receiver` untuk langkah graph `step`."""
    template, data = CHOOSERS[sender](before, after, receiver)
    field = ROUND_FIELD.get(sender)
    return {
        "step": int(step),
        "round": int(after.get(field) or 0) if field else 0,
        "sender": sender,
        "receiver": receiver,
        "kind": KINDS[(sender, template)],
        "text": render(sender, template, data),
        "data": dict(data),
    }


def format_transcript(messages: list[Mapping[str, Any]]) -> list[str]:
    """Transkrip satu baris per pesan, untuk main.py --messages dan halaman web."""
    return [
        f"[{m['step']:>2}] {m['sender']} -> {m['receiver']} ({m['kind']}, putaran {m['round']}): {m['text']}"
        for m in messages
    ]


def build_agent_message(
    agent: str, calls: list[tuple[str, Mapping[str, Any], Mapping[str, Any], str]],
    after: Mapping[str, Any], receiver: str, step: int,
) -> AgentMessage:
    """Satu pesan dari `agent` ke `receiver` untuk langkah graph `step`.

    calls: (fungsi lama, State sebelum, State sesudah, penerima fungsi) per fungsi yang
    dipanggil agen pada langkah ini. Kalimatnya digabung; `parts` menyimpan rinciannya.
    """
    parts = []
    for function, before, state, inner_receiver in calls:
        part = build_message(function, before, state, inner_receiver, step)
        parts.append({"function": function, "receiver": inner_receiver, "kind": part["kind"],
                      "text": part["text"], "data": part["data"]})
    data: dict[str, Any] = {}
    for part in parts:
        data.update(part["data"])
    field = AGENT_ROUND_FIELD.get(agent)
    return {
        "step": int(step),
        "round": int(after.get(field) or 0) if field else 0,
        "sender": agent,
        "receiver": receiver,
        "kind": parts[-1]["kind"] if parts else "info",
        "text": " ".join(part["text"] for part in parts),
        "data": data,
        "parts": parts,
    }
