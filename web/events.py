"""Stream graph 6 agen -> event SSE untuk browser.

Sumber: graph.stream(stream_mode=["tasks", "updates", "values"]). Event task-mulai datang
sebelum agen berjalan, update membawa pesan agen, task-selesai memberi durasi, dan values
membawa State lengkap untuk Monitor Pasien. Urutan per agen yang dikirim:
    agent_start -> agent_message -> card_update -> agent_end
Akhir giliran: ask (data kurang) atau result, lalu reply, lalu done.

Angka dan kategori dibaca dari State graph; tidak ada yang dihitung ulang di sini.
"""
import json
import logging
import time
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.graph import END

import auto_demo
from agent_messages import AGENT_LABELS, AGENT_NAMES, AGENT_ROUND_FIELD, USER
from chat_graph import format_probability, friendly, missing_fields, patient_input
from schema import FEATURES, MAX_MISSING
from web.content import ASSISTANT, CATEGORY_LABELS, SHORT_LABELS, THRESHOLDS, feature_meta, value_text
from web.sessions import Session
from world_trace import BACK_EDGES, LOOP_NAMES, room_of

log = logging.getLogger("supermen.web")

EMPTY = "-"
ROWS = ("data_pasien", "validasi", "prediksi_rf", "kategori", "keyakinan", "simulasi", "rekomendasi",
        "laporan")
FINAL_CATEGORIES = ("LOW", "UNCERTAIN", "HIGH")
STAY_FUNCTIONS = {"chat_intake", "general_answer", "out_of_scope"}   # balasan tanpa memindahkan pasien
REPORT_MARK = "\n\nLaporan lengkap:"   # laporan lengkap dibuka dari kartu hasil, bukan di gelembung
RETRY_ERRORS = ("RateLimitError", "APIConnectionError", "APITimeoutError", "ConnectError",
                "ConnectTimeout", "ReadTimeout", "ConnectionError", "TimeoutError")
NO_LLM_TEXT = ("Mode tanpa LLM aktif, jadi kalimat bebas tidak dibaca. Gunakan tombol Isi formulir "
               "untuk mengirim 11 data pasien, atau pilih pasien contoh.")
USER_LABEL = "Pengguna"


# ---------- format ----------

def _default(value: Any) -> Any:
    if hasattr(value, "item"):          # skalar numpy
        return value.item()
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


def plain(value: Any) -> Any:
    """Salinan yang aman untuk JSON (skalar numpy menjadi angka Python)."""
    return json.loads(json.dumps(value, ensure_ascii=False, default=_default))


def sse(kind: str, payload: Mapping[str, Any]) -> str:
    return f"event: {kind}\ndata: {json.dumps(payload, ensure_ascii=False, default=_default)}\n\n"


class Emitter:
    """Nomor urut (seq) per sesi dan nomor giliran (turn) di setiap event."""

    def __init__(self, session: Session):
        session.turn += 1
        self.session = session
        self.turn = session.turn

    def __call__(self, kind: str, payload: Mapping[str, Any]) -> str:
        self.session.seq += 1
        return sse(kind, {"seq": self.session.seq, "turn": self.turn, **payload})


def label_of(node: str) -> str:
    return USER_LABEL if node == USER else AGENT_LABELS.get(node, node)


def message_view(message: Mapping[str, Any]) -> dict[str, Any]:
    sender, receiver = message["sender"], message["receiver"]
    field = AGENT_ROUND_FIELD.get(sender)
    return {
        "step": int(message.get("step") or 0),
        "sender": sender, "sender_label": label_of(sender),
        "receiver": receiver, "receiver_label": label_of(receiver),
        "kind": message.get("kind"), "text": message.get("text", ""),
        "round": int(message.get("round") or 0),
        "loop": LOOP_NAMES.get(field) if field and int(message.get("round") or 0) else None,
        "parts": [{"function": p["function"], "receiver": p.get("receiver"), "kind": p.get("kind"),
                   "text": p.get("text", "")} for p in message.get("parts") or []],
    }


# ---------- Monitor Pasien (baris status) ----------

def _row(value: str, detail: str = "") -> dict[str, str]:
    return {"value": value, "detail": detail}


def data_row(state: Mapping[str, Any]) -> dict[str, str]:
    source = state.get("collected_input") or state.get("raw_input") or {}
    filled = sum(1 for name in FEATURES if source.get(name) is not None)
    imputed = list(state.get("imputed_fields") or [])
    detail = f"{len(imputed)} diimputasi: " + ", ".join(SHORT_LABELS[n] for n in imputed) if imputed else ""
    return _row(f"{filled} dari {len(FEATURES)}", detail)


def validation_row(state: Mapping[str, Any]) -> dict[str, str]:
    valid = state.get("is_valid")
    if valid is None:
        return _row(EMPTY)
    if valid:
        repairs = [friendly(str(entry)) for entry in state.get("repair_log") or []]
        return _row("lolos", "diperbaiki: " + "; ".join(repairs) if repairs else "")
    notes = [friendly(str(note)) for note in state.get("validation_notes") or []]
    return _row("tidak valid", "; ".join(notes))


def result_rows(state: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    probability = state.get("probability_rf")
    category = state.get("risk_category")
    if category == "REVIEW" and state.get("is_valid"):
        # REVIEW dari intake sebelum repair: basi setelah data lolos validasi (Triase belum jalan).
        category = None
    confidence = state.get("confidence")
    rounds = int(state.get("simulation_round") or 0)
    if confidence is None and not rounds:
        simulation = _row(EMPTY)
    else:
        simulation = _row(f"{rounds} putaran uji ulang" if rounds else "tidak perlu")
    if state.get("report"):
        review_round = int(state.get("review_round") or 0)
        if state.get("final_status") == "FALLBACK":
            value = "laporan aman"
        else:
            value = "lolos tinjauan" if state.get("review_passed") else "disusun"
        report = _row(value, f"{review_round} kali revisi" if review_round else "")
    else:
        report = _row(EMPTY)
    return {
        "prediksi_rf": _row(format_probability(probability) if probability is not None else EMPTY),
        "kategori": _row(category or EMPTY, CATEGORY_LABELS.get(category, "") if category else ""),
        "keyakinan": _row(confidence or EMPTY),
        "simulasi": simulation,
        "rekomendasi": _row(state.get("recommendation") or EMPTY),
        "laporan": report,
    }


def vitals_of(state: Mapping[str, Any], live: bool) -> dict[str, dict[str, Any]]:
    """11 nilai pasien untuk Monitor Pasien: dari input yang dibaca Agen Penerima (raw_input
    setelah intake, atau data yang terkumpul di chat); atribut kosong yang diimputasi Agen Data
    ditandai "diimputasi" (nilainya tidak ditampilkan)."""
    source = (state.get("raw_input") if live else None) or state.get("collected_input") or {}
    imputed = set(state.get("imputed_fields") or []) if live else set()
    out = {}
    for name in FEATURES:
        value = plain(source.get(name))
        if isinstance(value, str) and not value.strip():
            value = None
        if value is not None:
            unit = "" if feature_meta(name)["type"] != "number" else feature_meta(name)["unit"]
            out[name] = {"value": value, "text": value_text(name, value), "unit": unit, "imputed": False}
        else:
            out[name] = {"value": None, "text": "diimputasi" if name in imputed else EMPTY, "unit": "",
                         "imputed": name in imputed}
    return out


def vitals_update(session: Session, vitals: Mapping[str, Mapping[str, Any]], agent: str) -> dict[str, Any]:
    """Nilai yang berubah dibanding Monitor Pasien di browser, ditandai agen yang mengubahnya."""
    changed = {}
    for name, entry in vitals.items():
        old = session.vitals.get(name)
        if old is not None and {k: old[k] for k in entry} == dict(entry):
            continue
        filled = entry["value"] is not None or entry["imputed"]
        new = {**entry, "agent": agent if filled else None, "agent_label": AGENT_LABELS[agent] if filled else None}
        session.vitals[name] = new
        changed[name] = new
    return changed


def card_rows(state: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    return {"data_pasien": data_row(state), "validasi": validation_row(state), **result_rows(state)}


def card_update(session: Session, rows: Mapping[str, Mapping[str, str]], agent: str,
                patient_id: str | None) -> dict[str, Any] | None:
    """Baris yang berubah dibanding tampilan browser, ditandai agen yang mengubahnya."""
    changed = {}
    for key in ROWS:
        if key not in rows:
            continue
        row = rows[key]
        old = session.card.get(key)
        if old is not None and (old["value"], old["detail"]) == (row["value"], row["detail"]):
            continue
        filled = row["value"] != EMPTY
        entry = {"value": row["value"], "detail": row["detail"],
                 "agent": agent if filled else None, "agent_label": AGENT_LABELS[agent] if filled else None}
        session.card[key] = entry
        changed[key] = entry
    header = patient_id is not None and patient_id != session.card_patient
    if header:
        session.card_patient = patient_id
    if not changed and not header:
        return None
    return {"agent": agent, "agent_label": AGENT_LABELS[agent], "patient_id": session.card_patient,
            "name": session.name, "fields": changed}


def chat_only_rows(session: Session, values: Mapping[str, Any]) -> tuple[dict | None, str | None]:
    """Giliran tanpa pemrosesan pasien (pertanyaan, data kurang): hanya baris Data pasien.

    Jika pasien sebelumnya sudah selesai dan data pasien baru mulai dikirim, baris hasil
    lama dikosongkan agar tidak tercampur dengan pasien baru.
    """
    collected = values.get("collected_input") or {}
    patient_id = patient_input(values)["patient_id"]
    if session.finished:
        if not collected:
            return None, None
        session.finished = False
        session.name = None
        rows = {key: _row(EMPTY) for key in ROWS}
        rows["data_pasien"] = data_row(values)
        return rows, patient_id
    if not collected and not session.card:
        return None, None
    return {"data_pasien": data_row(values)}, patient_id


# ---------- hasil dan laporan ----------

def result_view(state: Mapping[str, Any], name: str | None = None) -> dict[str, Any]:
    probability = state.get("probability_rf")
    category = state.get("risk_category")
    imputed = list(state.get("imputed_fields") or [])
    return {
        "patient_id": state.get("patient_id"),
        "name": name,
        "category": category,
        "category_label": CATEGORY_LABELS.get(category),
        "probability": float(probability) if probability is not None else None,
        "probability_text": format_probability(probability) if probability is not None else None,
        "thresholds": THRESHOLDS,
        "confidence": state.get("confidence"),
        "recommendation": state.get("recommendation"),
        "imputed_fields": imputed,
        "imputed_labels": [SHORT_LABELS[n] for n in imputed],
        "rounds": {"perbaikan_data": int(state.get("repair_attempts") or 0),
                   "simulasi": int(state.get("simulation_round") or 0),
                   "revisi_laporan": int(state.get("review_round") or 0)},
        "final_status": state.get("final_status"),
        "validation_notes": ([friendly(str(n)) for n in state.get("validation_notes") or []]
                             if category == "REVIEW" else []),
    }


def report_view(state: Mapping[str, Any], path: list[str], functions: list[str],
                name: str | None = None) -> dict[str, Any]:
    return plain({
        "patient_id": state.get("patient_id"),
        "name": name,
        "category": state.get("risk_category"),
        "report": state.get("report"),
        "recommendation": state.get("recommendation"),
        "validation_notes": [friendly(str(n)) for n in state.get("validation_notes") or []],
        "repair_log": [friendly(str(n)) for n in state.get("repair_log") or []],
        "simulation_results": list(state.get("simulation_results") or []),
        "decision_history": list(state.get("decision_history") or []),
        "review_notes": list(state.get("review_notes") or []),
        "final_status": state.get("final_status"),
        "path": list(path),
        "functions": list(functions),
    })


def error_view(exc: BaseException) -> dict[str, Any]:
    name = type(exc).__name__
    if isinstance(exc, FileNotFoundError):
        return {"code": "model_missing",
                "message": "Model Random Forest belum tersedia (models/rf_bundle.joblib). Jalankan train_model.py."}
    if isinstance(exc, RuntimeError):
        return {"code": "llm_unavailable", "message": str(exc)}
    if name in RETRY_ERRORS or getattr(exc, "status_code", None) == 429:
        return {"code": "rate_limit", "retry_after_s": auto_demo.RATE_WAIT_S,
                "message": f"Batas pemakaian atau jaringan Groq ({name}). Coba lagi sebentar lagi."}
    return {"code": "failed", "message": f"Gagal mendapatkan jawaban ({name}). Coba kirim ulang sebentar lagi."}


def _reply_text(final: Mapping[str, Any], before: int) -> str:
    new = list(final.get("messages") or [])[before:]
    texts = [message.text for message in new if isinstance(message, AIMessage) and message.text]
    return "\n\n".join(texts).split(REPORT_MARK, 1)[0].strip()


# ---------- satu giliran ----------

def stream_turn(session: Session, graph, inputs: Mapping[str, Any], config: Mapping[str, Any], *,
                chat: bool, reply_text: str | None = None, dont_know: bool = False,
                clock: Callable[[], float] = time.perf_counter) -> Iterator[str]:
    """Jalankan graph untuk satu giliran dan hasilkan event SSE berurutan.

    chat: True untuk thread percakapan (checkpointer); False untuk input dict langsung
        (pasien contoh, pasien populasi, pasien dataset demo tanpa LLM).
    """
    emit = Emitter(session)
    started = clock()
    live = not chat                       # baris hasil di Monitor Pasien milik pasien giliran ini
    path: list[str] = []
    functions: list[str] = []
    values: Mapping[str, Any] = {}
    before = 0
    if chat:
        before = len((graph.get_state(config).values or {}).get("messages") or [])
    previous: str | None = None
    started_at: float = started
    step = 0
    step_functions: list[str] = []
    next_agent: str | None = None
    pending: dict[str, Any] | None = None

    def close_step(state: Mapping[str, Any]) -> Iterator[str]:
        nonlocal pending
        agent = pending["agent"]
        if live:
            rows, patient_id = card_rows(state), state.get("patient_id")
        else:
            rows, patient_id = chat_only_rows(session, state)
        update = card_update(session, rows, agent, patient_id) if rows is not None else None
        vitals = vitals_update(session, vitals_of(state, live), agent) if rows is not None else {}
        if update is None and vitals:
            update = {"agent": agent, "agent_label": AGENT_LABELS[agent], "patient_id": session.card_patient,
                      "name": session.name, "fields": {}}
        if update is not None:
            update["vitals"] = vitals
            # angka untuk jarum meteran risiko (teksnya tetap baris prediksi_rf); None = belum ada
            update["probability"] = plain(state.get("probability_rf")) if live else None
            yield emit("card_update", update)
        field = AGENT_ROUND_FIELD.get(agent)
        yield emit("agent_end", {**pending, "round": int(state.get(field) or 0) if field else 0})
        pending = None

    try:
        for mode, chunk in graph.stream(dict(inputs), dict(config), stream_mode=["tasks", "updates", "values"]):
            if mode == "values":
                values = chunk
                if pending is not None:
                    yield from close_step(values)
            elif mode == "tasks":
                name = chunk.get("name")
                if name not in AGENT_NAMES:
                    continue
                if "result" not in chunk:
                    step += 1
                    started_at = clock()
                    step_functions, next_agent = [], None
                    path.append(name)
                    back = previous is not None and (previous, name) in BACK_EDGES
                    field = AGENT_ROUND_FIELD.get(name)
                    yield emit("agent_start", {
                        "agent": name, "label": AGENT_LABELS[name], "step": step,
                        "from": previous or USER, "back_edge": back,
                        "loop": LOOP_NAMES.get(field) if back and field else None,
                        "round": int(values.get(field) or 0) if field else 0,
                        "room": room_of(name),
                    })
                else:
                    pending = {
                        "agent": name, "label": AGENT_LABELS[name], "step": step,
                        "duration_ms": int(round((clock() - started_at) * 1000)),
                        "functions": list(step_functions),
                        "moves": not set(step_functions) <= STAY_FUNCTIONS,
                        "next": next_agent or END,
                    }
                    previous = name
            else:  # updates
                for node, update in chunk.items():
                    if node not in AGENT_NAMES or not isinstance(update, dict):
                        continue
                    for message in update.get("agent_messages") or []:
                        parts = [part["function"] for part in message.get("parts") or []]
                        step_functions += parts
                        functions += parts
                        yield emit("agent_message", message_view(message))
                    next_agent = update.get("next_agent") or next_agent
                    if "intake" in step_functions:
                        live = True
        if pending is not None:
            yield from close_step(values)
    except Exception as exc:  # Groq, model, jaringan: dilaporkan sebagai event, bukan 500
        log.warning("Giliran gagal: %s: %s", type(exc).__name__, exc)
        yield emit("error", error_view(exc))
        yield emit("done", {"ok": False, "path": path, "functions": functions, "exit": False,
                            "duration_ms": int(round((clock() - started) * 1000))})
        return

    final = values or {}
    processed = "laporan" in path
    missing: list[str] = []
    if "ask_missing" in functions:
        collected = final.get("collected_input") or {}
        missing = missing_fields(collected)
        yield emit("ask", {
            "filled": len(FEATURES) - len(missing), "total": len(FEATURES),
            "can_skip": len(missing) <= MAX_MISSING,
            "fields": [feature_meta(name) for name in missing],
            "collected": plain({n: collected[n] for n in FEATURES if collected.get(n) is not None}),
        })
    if processed:
        result = result_view(final, session.name)
        session.last_result = result
        session.last_state = report_view(final, path, functions, session.name)
        session.finished = (not chat) or final.get("risk_category") in FINAL_CATEGORIES
        yield emit("result", result)
    text = reply_text if reply_text is not None else _reply_text(final, before)
    if dont_know and len(missing) > MAX_MISSING:
        text += (f"\n\nSistem hanya boleh mengimputasi maksimal {MAX_MISSING} atribut kosong. "
                 f"Mohon isi minimal {len(missing) - MAX_MISSING} atribut lagi, lalu kirim jawaban.")
    if text:
        yield emit("reply", {"from": ASSISTANT, "text": text.strip()})
    yield emit("done", {"ok": True, "path": path, "functions": functions, "exit": processed,
                        "duration_ms": int(round((clock() - started) * 1000))})


def local_reply(session: Session, text: str = NO_LLM_TEXT) -> Iterator[str]:
    """Balasan tetap tanpa menjalankan graph (mode tanpa LLM menerima kalimat bebas)."""
    emit = Emitter(session)
    yield emit("reply", {"from": ASSISTANT, "text": text})
    yield emit("done", {"ok": True, "path": [], "functions": [], "exit": False, "duration_ms": 0})
