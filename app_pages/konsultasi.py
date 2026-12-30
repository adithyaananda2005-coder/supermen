"""Halaman Konsultasi: chat dengan graph 6 agen, berdampingan dengan rumah sakit jantung.

Dua kolom: kiri (sekitar 40%) chatbot, kanan (sekitar 60%) simulasi rumah sakit yang
memutar perjalanan pesan setiap balasan baru. Layar sempit (< 1000 px): chat di atas,
denah di bawah.

Panel kanan punya dua mode di atas denah:
- "Pasien ini" (bawaan): denah tenang, tersinkron dengan chat. Bisa juga memutar ulang
  satu balasan (tombol "Putar simulasi pesan ini") atau pasien contoh (menu "Pasien contoh").
- "Validasi populasi": 60 pasien data uji (atau 299 dengan peringatan) berjalan dan
  mengantre, lalu divalidasi terhadap DEATH_EVENT asli.
Tombol "Simulasi otomatis" menjalankan demo (auto_demo.py): satu pasien, satu masalah,
bergantian. Kolom kiri mengetik dan mengirim pesan ke graph 6 agen asli; denah
hanya berisi petugas dan pasien yang sedang diproses. Setelah 5 kasus contoh dan
penutup, pasien dataset terus berdatangan (tanpa batas) sampai tombol "Stop" ditekan.
Pesan antaragen setiap balasan tampil di chat sebagai gelembung (components/agent_log),
muncul satu per satu sinkron dengan denah; kartu hasil dan balasan akhir Supermen baru
tampil setelah pasien di denah sampai Pintu Keluar. Selama demo, percakapan pasien
sebelumnya tetap di chat (maks. 15 pasien), dikosongkan hanya oleh Pasien baru atau Stop.

Semua logika chatbot ada di graph 6 agen (agents/graph.py, fungsi chat di chat_graph.py);
file ini hanya tampilan.
Angka dan kategori di kartu hasil serta baris data pasien dibaca dari state graph,
bukan dari teks LLM. Denah dibuat world_trace.session_payload dari jalur yang benar-benar
dilewati graph (deterministik, tanpa LLM).
"""
import functools
import html
import json
import os
import time
import uuid
from collections.abc import Mapping

import pandas as pd

import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver

import auto_demo
import chat_graph
import webui
import world_trace
from agent_messages import format_transcript
from components.agent_log import render_agent_log
from components.auto_typer import render_typer
from components.hospital_world import render_world
from nodes import cleaning
from schema import FEATURES

ALUR_PAGE = "app_pages/alur_sistem.py"
# Panel kanan: mode denah dan pemutaran khusus (ulang balasan / pasien contoh).
# "Pasien ini" (bawaan) tenang: hanya memutar perjalanan pasien dari chat. Rumah sakit
# hidup (60 pasien data uji berjalan terus) tampil selama Simulasi otomatis.
MAP_MODES = ["Pasien ini", "Validasi populasi"]
TYPER_KEY = "konsul_typer"
SPEED_KEY = "auto_speed"
NO_LLM_KEY = "auto_no_llm"
SPEED_LABELS = {1: "1×", 2: "2×", 4: "4×"}
SESSION_CACHE = 64     # denah per giliran: demo tanpa batas tidak boleh menumpuk cache
RETRY_ERRORS = ("RateLimitError", "APIConnectionError", "APITimeoutError", "ConnectError",
                "ConnectTimeout", "ReadTimeout", "ConnectionError", "TimeoutError")
MODE_KEY = "konsul_map_mode"
OVERRIDE_KEY = "konsul_map_override"
POPULATIONS = {"60 pasien (data uji)": 60, "299 pasien (semua data)": 299}
POPULATION_KEY = "konsul_population"
EXAMPLE_NOTE = (
    "Pasien contoh memakai graph 6 agen asli dengan 3 loop; input berupa data, "
    "jadi semua agen berjalan tanpa LLM."
)
PLACEHOLDER = "Tulis data pasien atau pertanyaan Anda"
THINKING = "Sedang memproses..."
REPORT_MARKER = "\nLaporan lengkap:\n"
WORLD_KEY = "konsul_world"
# Kartu hasil (pasien diproses) baru tampil setelah pasien di denah sampai Pintu Keluar.
HOLD_KEY = "konsul_hold"            # id balasan yang kartunya masih ditahan
REVEAL_KEY = "konsul_reveal"        # sekali: kartu baru dilepas, chat digulir ke bawah
WAIT_TEXT = "Menunggu pasien selesai di denah..."
# Demo otomatis: pasien yang sudah selesai tetap di chat (tampilan saja, thread graph dihapus).
ARCHIVE_KEY = "konsul_demo_archive"
DEMO_PATIENT_KEY = "konsul_demo_patient"   # header pasien yang riwayatnya sedang tampil
CHAT_KEEP = 15                      # pasien di chat selama demo (pasien aktif + 14 sebelumnya)
USER_AVATAR = ":material/person:"

P001_PART1 = (
    "Pasien laki-laki 65 tahun, anemia, ejection fraction 20%, kreatinin 1,9, "
    "natrium 130, hipertensi, tidak diabetes, tidak merokok."
)

# (kunci, judul, keterangan, ikon, pesan yang dikirim)
STARTERS = [
    ("cek", "Cek risiko pasien", "Coba dengan contoh pasien laki-laki 65 tahun",
     ":material/monitor_heart:", P001_PART1),
    ("kategori", "Arti kategori risiko", "Beda LOW, UNCERTAIN, HIGH, dan REVIEW",
     ":material/menu_book:", "Apa beda kategori LOW, UNCERTAIN, HIGH, dan REVIEW?"),
    ("data", "Data apa saja yang dibutuhkan?", "Daftar 11 data klinis yang dipakai",
     ":material/checklist:", "Data apa saja yang dibutuhkan?"),
]

# kategori -> (warna utama, warna latar, label)
CATEGORY_STYLE = {
    "HIGH": ("#C5352B", "#FBEAE8", "Risiko tinggi"),
    "UNCERTAIN": ("#9A6B00", "#FBF1D6", "Belum pasti"),
    "LOW": ("#2E7D4F", "#E4F2E9", "Risiko rendah"),
    "REVIEW": ("#5F6B73", "#ECEEEF", "Perlu diperiksa"),
}

# Nama singkat atribut untuk panel data pasien dan kartu hasil.
SHORT_NAMES = {
    "age": "Umur",
    "sex": "Jenis kelamin",
    "ejection_fraction": "Fraksi ejeksi",
    "serum_creatinine": "Kreatinin",
    "serum_sodium": "Natrium",
    "creatinine_phosphokinase": "CPK",
    "platelets": "Trombosit",
    "anaemia": "Anemia",
    "diabetes": "Diabetes",
    "high_blood_pressure": "Hipertensi",
    "smoking": "Merokok",
}
UNITS = {
    "age": " tahun",
    "ejection_fraction": "%",
    "serum_creatinine": " mg/dL",
    "serum_sodium": " mEq/L",
    "creatinine_phosphokinase": " mcg/L",
    "platelets": " /mL",
}


CHECK_SVG = (
    '<svg width="11" height="11" viewBox="0 0 12 12" aria-hidden="true">'
    '<path d="M2.5 6.3l2.3 2.3 4.7-5" fill="none" stroke="#fff" stroke-width="1.8" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)



def new_thread(keep_archive: bool = False) -> None:
    """Thread graph baru dan chat kosong. keep_archive: demo otomatis menyimpan tampilan
    pasien sebelumnya; tombol Pasien baru dan Stop mengosongkan semuanya."""
    old = st.session_state.get("thread_id")
    graph = st.session_state.get("graph")
    if old and graph is not None and getattr(graph, "checkpointer", None) is not None:
        # Percakapan lama tidak dipakai lagi; demo tanpa batas tidak boleh menumpuk memori.
        graph.checkpointer.delete_thread(old)
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = []
    st.session_state.pop(HOLD_KEY, None)
    if not keep_archive:
        st.session_state.pop(ARCHIVE_KEY, None)
        st.session_state.pop(DEMO_PATIENT_KEY, None)
    clear_override()


def release_hold(value) -> None:
    """Pasien di denah sudah keluar: kartu hasil balasan ini boleh tampil."""
    if value and value == st.session_state.get(HOLD_KEY):
        st.session_state.pop(HOLD_KEY, None)
        st.session_state[REVEAL_KEY] = value


def on_log_done(key: str) -> None:
    release_hold(_trigger(key, "done"))


def archive_patient() -> None:
    """Demo: pindahkan percakapan pasien yang selesai ke arsip tampilan (maks. CHAT_KEEP - 1).

    Yang disimpan hanya isi tampilan (gelembung, pesan antaragen, ringkasan hasil);
    thread graph pasien itu dihapus dari checkpointer oleh new_thread.
    """
    header = st.session_state.pop(DEMO_PATIENT_KEY, None)
    history = st.session_state.get("history") or []
    if header is None or not history:
        return
    entries = []
    for entry in history:
        item = {k: entry[k] for k in ("id", "role", "content", "direct", "path", "error", "agent_log") if k in entry}
        if entry.get("result"):
            item["result"] = {k: entry["result"].get(k)
                              for k in ("patient_id", "risk_category", "probability_rf", "recommendation")}
        entries.append(item)
    archive = st.session_state.get(ARCHIVE_KEY) or {"blocks": [], "hidden": 0}
    blocks = [*archive["blocks"], {"header": header, "entries": entries}]
    extra = max(0, len(blocks) - (CHAT_KEEP - 1))
    st.session_state[ARCHIVE_KEY] = {"blocks": blocks[extra:], "hidden": archive["hidden"] + extra}


# ---------- demo otomatis ----------

def start_auto() -> None:
    """Simulasi otomatis: chat kosong, denah tenang, pasien 1 mulai diketik."""
    new_thread()
    auto_demo.start(st.session_state, dataset_rows())
    st.session_state[MODE_KEY] = MAP_MODES[0]
    st.session_state[SPEED_KEY] = SPEED_LABELS[1]
    st.session_state[NO_LLM_KEY] = False


def stop_demo() -> None:
    """Tombol Stop: hentikan demo, kosongkan chat, denah kembali ke tampilan awal."""
    auto_demo.stop(st.session_state)
    new_thread()
    st.session_state[MODE_KEY] = MAP_MODES[0]


def toggle_auto_pause() -> None:
    auto_demo.toggle_pause(st.session_state)


def change_speed() -> None:
    label = st.session_state.get(SPEED_KEY) or SPEED_LABELS[1]
    speed = next((v for v, text in SPEED_LABELS.items() if text == label), 1)
    auto_demo.set_speed(st.session_state, speed)


def change_no_llm() -> None:
    auto_demo.set_no_llm(st.session_state, bool(st.session_state.get(NO_LLM_KEY)), dataset_rows())


def _trigger(key: str, name: str):
    component = st.session_state.get(key)
    value = getattr(component, name, None)
    if value is None and isinstance(component, Mapping):
        value = component.get(name)
    return value


def on_typer_sent() -> None:
    st.session_state[auto_demo.SIGNAL_KEY] = ("sent", _trigger(TYPER_KEY, "sent"))


def on_world_done() -> None:
    st.session_state[auto_demo.SIGNAL_KEY] = ("done", _trigger(WORLD_KEY, "done"))


def process_auto_signal() -> None:
    """Aba-aba dari browser (atau tes): kirim pesan langkah ini, atau lanjut ke langkah berikutnya."""
    signal = st.session_state.pop(auto_demo.SIGNAL_KEY, None)
    if not signal:
        return
    if signal[0] == "done":
        release_hold(signal[1])   # denah: pasien sudah keluar
    auto = auto_demo.current(st.session_state)
    before = auto["case"] if auto else None
    send = auto_demo.handle_signal(st.session_state, *signal, dataset_rows())
    auto = auto_demo.current(st.session_state)
    if auto and auto["case"] != before:
        # Pasien sebelumnya sudah keluar: percakapannya tetap di chat (arsip), thread graph dihapus.
        archive_patient()
        new_thread(keep_archive=True)
    if send is None:
        return
    if send.new_patient:
        archive_patient()     # mis. pasien yang dilewati karena balasan gagal
        new_thread(keep_archive=True)
        st.session_state[DEMO_PATIENT_KEY] = send.case.header
    if send.step.direct:
        st.session_state.pending_direct = {"raw": dict(send.step.raw), "case": send.case}
    else:
        st.session_state.pending = send.step.text


@st.cache_data(show_spinner=False)
def dataset_rows() -> list[dict]:
    """299 pasien UCI (indeks asli, 11 atribut, DEATH_EVENT) untuk pasien demo tanpa batas."""
    data = world_trace.load_dataset()
    rows = []
    for index, row in data.iterrows():
        raw = world_trace.row_to_raw(row)
        rows.append({**raw, "index": int(index), "DEATH_EVENT": int(row["DEATH_EVENT"])})
    return rows


def run_direct(raw: dict, case) -> tuple[dict, dict]:
    """Tanpa LLM: data pasien dataset langsung ke graph 6 agen (input dict), tanpa chatbot.

    Angka dan kategori tetap dari model; tidak ada panggilan Groq.
    """
    patient_id = f"DATA-{case.dataset_index:03d}"
    user = {"id": uuid.uuid4().hex, "role": "user", "direct": True,
            "content": auto_demo.attribute_summary(raw)}
    entry = {"id": uuid.uuid4().hex, "role": "assistant", "path": [], "direct": True,
             "collected": dict(raw),
             "content": "Hasil langsung dari graph 6 agen (tanpa chatbot, tanpa penjelasan LLM)."}
    try:
        trace = world_trace.trace_patient(single_graph(), {"patient_id": patient_id, "raw_input": dict(raw)})
    except Exception as exc:  # graph lokal; tidak diharapkan gagal
        return user, {**entry, "error": f"Graph gagal memproses pasien ({type(exc).__name__})."}
    final = trace["final"]
    entry["path"] = list(trace["path"])
    entry["messages"] = list(final.get("agent_messages") or [])
    entry["functions"] = list(final.get("supermen_path") or [])
    entry["result"] = {
        "patient_id": patient_id, "risk_category": final.get("risk_category"),
        "probability_rf": final.get("probability_rf"), "imputed_fields": final.get("imputed_fields") or [],
        "recommendation": final.get("recommendation"), "report": final.get("report"),
        "supermen_path": list(final.get("supermen_path") or []),
    }
    return user, entry


def turn_outcome(entry: dict, case) -> dict | None:
    """Ringkasan pasien dari denah giliran ini (keyakinan ikut dari jejak graph asli)."""
    result = entry.get("result")
    if not result:
        return None
    focus = session_world(world_history(st.session_state.history), next_patient_id(graph_values()))
    return auto_demo.outcome_of(case, focus.get("patient"), result.get("supermen_path") or [],
                                result.get("imputed_fields") or [])


def next_patient_id(values: dict) -> str:
    return f"CHAT-{int(values.get('patient_count') or 0) + 1:03d}"


@st.cache_resource
def chat_supermen_graph():
    return world_trace.build_chat_supermen_graph()


@st.cache_data(show_spinner=False, max_entries=SESSION_CACHE)
def session_world(history_json: str, next_patient_id: str) -> dict:
    return world_trace.session_payload(chat_supermen_graph(), json.loads(history_json), next_patient_id)


@st.cache_resource
def single_graph():
    return world_trace.build_single_graph()


@st.cache_resource
def population_graph():
    return world_trace.build_population_graph()


@st.cache_data(show_spinner="Menjalankan ulang graph untuk balasan ini...")
def replay_world(request_json: str) -> dict:
    return world_trace.replay_payload(chat_supermen_graph(), json.loads(request_json))


@st.cache_data(show_spinner="Menjalankan graph untuk pasien contoh...")
def example_world(label: str) -> dict:
    return world_trace.single_payload(single_graph(), world_trace.example_cases()[label])


@st.cache_data(show_spinner="Menyiapkan rumah sakit: menjalankan graph asli untuk setiap pasien (sekali per server)...")
def population_patients(size: int) -> list[dict]:
    data = world_trace.load_dataset()
    cases = world_trace.test_split(data) if size == 60 else data
    return world_trace.run_population(population_graph(), cases)


@st.cache_data(show_spinner=False)
def population_run(size: int) -> tuple[dict, dict]:
    patients = population_patients(size)
    return world_trace.population_payload(population_graph(), patients), world_trace.population_metrics(patients)


def compact(payload: dict, turn_key: str, **extra) -> dict:
    """Salinan payload (hasil cache tidak diubah) untuk denah ringkas di kolom kanan."""
    return {**payload, "layout": "compact", "turn_key": turn_key, "autoplay": True,
            "start_at": 0.0, "scroll_chat": None, **extra}


def world_history(history: list[dict]) -> str:
    """Bagian riwayat yang dipakai denah (jalur, data terkumpul, ID hasil), sebagai kunci cache."""
    slim = []
    for entry in history:
        if entry.get("role") != "assistant":
            continue
        item = {key: entry.get(key) for key in ("id", "role", "path", "collected", "error",
                                                "messages", "functions")}
        if entry.get("result"):
            item["result"] = {"patient_id": entry["result"].get("patient_id")}
        slim.append(item)
    return json.dumps(slim, sort_keys=True, default=float)


def init_session() -> None:
    if "graph" not in st.session_state:
        # Satu graph per sesi browser; InMemorySaver menyimpan percakapan per thread.
        # include_notices=False: penafian tampil tetap di bawah kotak ketik.
        st.session_state.graph = chat_graph.build_chat_graph(
            checkpointer=InMemorySaver(), include_notices=False
        )
        new_thread()


def queue_example(text: str) -> None:
    st.session_state.pending = text


def graph_config() -> dict:
    return {"configurable": {"thread_id": st.session_state.thread_id}}


def graph_values() -> dict:
    return st.session_state.graph.get_state(graph_config()).values or {}


# ---------- menjalankan satu giliran ----------

def run_turn(text: str) -> dict:
    """Kirim satu pesan ke graph. Error dikembalikan sebagai pesan ramah."""
    graph = st.session_state.graph
    entry: dict = {"id": uuid.uuid4().hex, "role": "assistant", "path": [], "messages": [],
                   "functions": []}
    try:
        for update in graph.stream(
            {"messages": [{"role": "user", "content": text}]}, graph_config(), stream_mode="updates"
        ):
            entry["path"].extend(update)
            for change in update.values():
                if not isinstance(change, dict):
                    continue
                # Pesan agen langkah ini dan fungsi lama yang dipanggilnya.
                for message in change.get("agent_messages") or []:
                    entry["messages"].append(dict(message))
                    entry["functions"] += [part["function"] for part in message.get("parts") or []]
                # Data terkumpul saat giliran ini (sebelum dikosongkan setelah hasil), untuk
                # memutar ulang jejak pesan di denah kolom kanan.
                if "collected_input" in change and "collected" not in entry:
                    entry["collected"] = dict(change["collected_input"] or {})
    except RuntimeError as exc:
        # Pesan dari chat_graph sudah ramah (kunci belum ada/ditolak, model Groq).
        return {**entry, "error": str(exc)}
    except FileNotFoundError:
        return {**entry, "error": model_missing_message()}
    except Exception as exc:  # jaringan, batas pemakaian Groq, dll.
        name = type(exc).__name__
        retry_later = name in RETRY_ERRORS or getattr(exc, "status_code", None) == 429
        return {
            **entry,
            "error": f"Gagal mendapatkan jawaban ({name}). Coba kirim ulang sebentar lagi.",
            "retry_later": retry_later,
        }

    values = graph_values()
    entry["content"] = values["messages"][-1].text
    if world_trace.processed_patient(entry["path"]):
        # Hasil giliran ini saja, langsung dari state graph.
        entry["result"] = {
            key: values.get(key)
            for key in ("patient_id", "risk_category", "probability_rf", "imputed_fields",
                        "recommendation", "report", "supermen_path")
        }
    return entry


# ---------- format ----------

def model_missing_message() -> str:
    return (
        "Model Random Forest belum tersedia (models/rf_bundle.joblib). "
        "Jalankan dulu `.\\.venv\\Scripts\\python.exe train_model.py` "
        "(sekitar 3 menit), lalu muat ulang halaman ini."
    )


def as_markdown(text: str) -> str:
    """Baris baru tunggal tetap menjadi baris baru di markdown."""
    return text.replace("\n", "  \n")


def format_number(value: float) -> str:
    """Angka gaya Indonesia: 265.000 dan 1,9."""
    value = float(value)
    if value.is_integer():
        return f"{int(value):,}".replace(",", ".")
    return f"{value:.2f}".rstrip("0").replace(".", ",")


def format_value(name: str, value) -> str:
    if name == "sex":
        return "Laki-laki" if int(value) == 1 else "Perempuan"
    if name in ("anaemia", "diabetes", "high_blood_pressure", "smoking"):
        return "Ya" if int(value) == 1 else "Tidak"
    return format_number(value) + UNITS.get(name, "")


# ---------- tampilan ----------

def render_welcome() -> None:
    st.markdown(
        '<div class="sm-welcome"><h3>Selamat datang</h3>'
        f"<p>{chat_graph.CAPABILITIES} Tulis datanya dengan bahasa sehari-hari; "
        "data yang belum lengkap akan ditanyakan.</p></div>",
        unsafe_allow_html=True,
    )
    for key, title, description, icon, message in STARTERS:
        st.button(
            f"{icon} **{title}** {description}",
            key=f"starter_{key}",
            width="stretch",
            on_click=queue_example,
            args=(message,),
        )


def probability_bar(probability: float, color: str) -> str:
    percent = probability * 100
    label = chat_graph.format_probability(probability)
    return (
        f'<div class="sm-bar" role="img" aria-label="Probabilitas {label} pada skala 0 sampai '
        '100 persen, dengan ambang 30% dan 60%">'
        f'<div class="sm-track"><div class="sm-fill" style="width:{percent:.2f}%;background:{color}"></div>'
        '<div class="sm-tick" style="left:30%"></div><div class="sm-tick" style="left:60%"></div></div>'
        '<div class="sm-scale"><span style="left:0">0%</span><span style="left:30%">30%</span>'
        '<span style="left:60%">60%</span><span style="left:100%">100%</span></div>'
        '<div class="sm-zones"><span style="width:30%">rendah</span>'
        '<span style="width:30%">belum pasti</span><span style="width:40%">tinggi</span></div></div>'
    )


def render_result_card(result: dict, key: str) -> None:
    category = result["risk_category"]
    color, background, label = CATEGORY_STYLE[category]
    probability = result.get("probability_rf")
    imputed = result.get("imputed_fields") or []

    with st.container(border=True, key=f"card_{key}"):
        st.markdown(
            '<div class="sm-card-head">'
            f'<span class="sm-pill" style="color:{color};background:{background}">'
            f'<i style="background:{color}"></i>{label} · {category}</span>'
            '<span class="sm-card-kicker">Ringkasan hasil simulasi</span></div>',
            unsafe_allow_html=True,
        )
        if probability is None:
            st.metric("Probabilitas model Random Forest", "Tidak dihitung")
        else:
            st.metric("Probabilitas model Random Forest", chat_graph.format_probability(probability))
            st.markdown(probability_bar(probability, color), unsafe_allow_html=True)

        if probability is None:
            imputed_text = "-"
        elif imputed:
            imputed_text = f"{len(imputed)} ({', '.join(SHORT_NAMES[n] for n in imputed)})"
        else:
            imputed_text = "0"
        recommendation = result.get("recommendation") or "-"
        if probability is None:
            recommendation = "Prediksi tidak dijalankan. Perbaiki data yang ditandai di bawah."
        st.markdown(
            '<dl class="sm-meta">'
            f"<dt>ID pasien</dt><dd>{html.escape(str(result.get('patient_id')))}</dd>"
            f"<dt>Data diimputasi</dt><dd>{html.escape(imputed_text)}</dd>"
            f"<dt>Rekomendasi</dt><dd>{html.escape(recommendation)}</dd></dl>",
            unsafe_allow_html=True,
        )


def render_path(path: list[str], supermen_path: list[str] | None = None) -> None:
    """Jalur agen (6 agen) dan urutan fungsi lama yang dipanggil agen pada giliran ini."""
    def chip(node: str) -> str:
        return f'<span class="sm-step">{html.escape(node)}</span>'

    steps = '<span class="sm-sep">›</span>'.join(chip(n) for n in path)
    inner = ""
    if supermen_path:
        names = '<span class="sm-sep">›</span>'.join(chip(n) for n in supermen_path)
        inner = f'<div class="sm-path"><span>Fungsi</span>{names}</div>'
    st.markdown(
        f'<div class="sm-path notranslate" translate="no"><span>Jalur agen</span>{steps}</div>{inner}',
        unsafe_allow_html=True,
    )


def render_assistant(entry: dict) -> None:
    if entry["id"] == st.session_state.get(HOLD_KEY):
        # Kartu hasil dan balasan akhir menunggu pasien sampai Pintu Keluar di denah.
        st.caption(f":material/hourglass_top: {WAIT_TEXT}")
        return
    if entry.get("error"):
        st.error(entry["error"], icon=":material/error:")
    else:
        result = entry.get("result")
        if result:
            render_result_card(result, entry["id"])
        main_text = entry["content"].split(REPORT_MARKER, 1)[0].strip()
        if main_text:
            st.markdown(as_markdown(main_text))
        if "out_of_scope" in (entry.get("functions") or []):
            # Teks penolakan menyebut tombol ini; kartu sambutan sudah tidak tampil.
            st.button(
                "Cek risiko pasien",
                icon=":material/monitor_heart:",
                key=f"oos_{entry['id']}",
                on_click=queue_example,
                args=(P001_PART1,),
            )
        if result and result.get("report"):
            with st.expander("Lihat laporan lengkap", icon=":material/description:"):
                st.code(result["report"], language=None, wrap_lines=True)
        if result and "collected" in entry:
            st.button(
                "Putar simulasi pesan ini",
                icon=":material/play_circle:",
                key=f"replay_{entry['id']}",
                help="Putar ulang perjalanan pesan ini antaragen di denah sebelah kanan.",
                disabled=auto_demo.running(st.session_state),
                on_click=play_replay,
                args=(entry["id"],),
            )
        # Demo otomatis tanpa batas: diagram graphviz dilewati (alurnya sudah ada di log agen,
        # jalur agen, dan denah); SVG graphviz lama tertahan di browser dan membuat memori naik.
        if result and not auto_demo.running(st.session_state):
            with st.expander("Lihat alur agen", icon=":material/account_tree:"):
                passed = list(entry["path"])
                webui.flow_chart(
                    highlight=passed,
                    compact=True,
                    alt="Alur agen pesan ini: " + " > ".join(passed),
                )
                st.caption("Agen berwarna dilewati pesan ini; agen samar tidak dilewati.")
    if entry.get("path"):
        render_path(entry["path"], entry.get("functions") or (entry.get("result") or {}).get("supermen_path"))


def hold(entry: dict) -> None:
    """Balasan berisi hasil pasien: tahan kartu hasil sampai pasien keluar di denah."""
    if entry.get("result") and not entry.get("error"):
        st.session_state[HOLD_KEY] = entry["id"]
    else:
        st.session_state.pop(HOLD_KEY, None)


def next_play() -> int:
    """Nomor urut pemutaran: menekan tombol yang sama lagi memulai ulang animasi."""
    st.session_state["konsul_play_count"] = st.session_state.get("konsul_play_count", 0) + 1
    return st.session_state["konsul_play_count"]


def play_replay(entry_id: str) -> None:
    """Putar ulang perjalanan balasan ini di panel kanan halaman yang sama."""
    history = st.session_state.history
    index = next(i for i, item in enumerate(history) if item.get("id") == entry_id)
    request = world_trace.chat_replay_request(history, index)
    st.session_state[OVERRIDE_KEY] = {"kind": "replay", "request": request, "n": next_play()}
    st.session_state[MODE_KEY] = MAP_MODES[0]


def play_example(label: str) -> None:
    st.session_state[OVERRIDE_KEY] = {"kind": "example", "label": label, "n": next_play()}
    st.session_state[MODE_KEY] = MAP_MODES[0]


def clear_override() -> None:
    st.session_state.pop(OVERRIDE_KEY, None)


def chat_log_context() -> tuple[str | None, dict, float]:
    """Pesan antaragen sesi ini dari denah yang sama: (turn_key denah, {id balasan: pesan}, akhir denah)."""
    payload = session_world(world_history(st.session_state.history), next_patient_id(graph_values()))
    return payload.get("turn_key"), world_trace.agent_log(payload), float(payload.get("total") or 0.0)


def render_agent_rows(entry: dict, ctx: tuple[str | None, dict, float] | None, latest: bool) -> None:
    """Gelembung pesan antaragen di antara gelembung pengguna dan balasan Supermen.

    Balasan terbaru terbuka dan gelembungnya muncul satu per satu sinkron dengan denah;
    balasan lama terlipat ("Percakapan agen (N pesan)"). Jika kartu hasil balasan ini
    ditahan, komponen memberi tahu Python saat pasien di denah sudah keluar.
    """
    map_key, log, end = ctx if ctx else (None, {}, 0.0)
    rows = log.get(entry["id"])
    if rows is None:
        rows, map_key = entry.get("agent_log") or [], None   # giliran lama: tidak ada di denah
    held = entry["id"] if entry["id"] == st.session_state.get(HOLD_KEY) else None
    if not rows:
        release_hold(held)        # tidak ada yang diputar: kartu langsung tampil
        return
    live = bool(latest and map_key and not st.session_state.get(OVERRIDE_KEY))
    # Kunci per posisi di riwayat (bukan per id balasan): demo tanpa batas memakai ulang
    # kunci yang sama, sehingga state komponen di browser tidak terus bertambah.
    slot = next((i for i, e in enumerate(st.session_state.history) if e["id"] == entry["id"]), 0)
    key = f"alog_c_{slot}"
    reveal = st.session_state.get(REVEAL_KEY) == entry["id"]
    if reveal:
        st.session_state.pop(REVEAL_KEY, None)
    with st.container(key=f"alog_{slot}"):
        render_agent_log({"rows": rows, "map_key": map_key, "open": latest, "live": live,
                          "hold": held, "end": end, "reveal": reveal, "title": "Percakapan agen"},
                         key=key, on_done=functools.partial(on_log_done, key))


def render_override_block(override: dict) -> None:
    """Pasien contoh / putar ulang: blok di chat dengan pesan antaragen yang sedang diputar."""
    payload, title, _ = override_payload(override)
    rows = world_trace.agent_log({**payload, "turns": None, "turn_starts": None}).get(payload["turn_key"], [])
    with st.container(key="override_block"):
        st.markdown(f"**{title}**")
        render_agent_log({"rows": rows, "map_key": payload["turn_key"], "open": True, "live": True,
                          "title": "Percakapan agen"}, key="alog_override")


def render_demo_header(auto: dict) -> None:
    """Selama demo: percakapan pasien sebelumnya (maks. CHAT_KEEP - 1), lalu header pasien aktif."""
    render_archive()
    with st.container(key="demo_header"):
        st.markdown(f"**{auto['current'].header}**")


def render_archive() -> None:
    archive = st.session_state.get(ARCHIVE_KEY)
    if not archive:
        return
    if archive["hidden"]:
        st.caption(f"{archive['hidden']} pasien sebelumnya disembunyikan")
    for b, block in enumerate(archive["blocks"]):
        # Kunci per posisi: jumlah kunci tetap terbatas walau demo berjalan tanpa batas.
        with st.container(key=f"demo_done_{b}"):
            st.markdown(f"**{block['header']}**")
            for i, entry in enumerate(block["entries"]):
                render_archived_entry(entry, f"{b}_{i}")


def render_archived_entry(entry: dict, slot: str) -> None:
    """Pasien yang sudah selesai: gelembung pengguna, pesan antaragen terlipat, kartu ringkas."""
    if entry["role"] == "user":
        render_entry(entry)
        return
    if entry.get("agent_log"):
        with st.container(key=f"alog_a{slot}"):
            render_agent_log({"rows": entry["agent_log"], "map_key": None, "open": False, "live": False,
                              "hold": None, "end": 0, "title": "Percakapan agen"}, key=f"alog_ca{slot}")
    with st.chat_message("assistant", avatar=str(webui.LOGO_PATH)):
        if entry.get("error"):
            st.caption(entry["error"])
            return
        if entry.get("result"):
            render_compact_card(entry["result"])
        main_text = (entry.get("content") or "").split(REPORT_MARKER, 1)[0].strip()
        if main_text:
            st.markdown(as_markdown(main_text))


def render_compact_card(result: dict) -> None:
    """Kartu hasil ringkas untuk pasien yang sudah selesai (angka dari state graph)."""
    category = result.get("risk_category")
    if category not in CATEGORY_STYLE:
        return
    color, background, label = CATEGORY_STYLE[category]
    probability = result.get("probability_rf")
    shown = "tidak dihitung" if probability is None else chat_graph.format_probability(probability)
    st.markdown(
        '<div class="sm-mini-card">'
        f'<span class="sm-pill" style="color:{color};background:{background}">'
        f'<i style="background:{color}"></i>{label} · {category}</span>'
        f'<span><b>{html.escape(shown)}</b> · {html.escape(str(result.get("patient_id")))}</span></div>',
        unsafe_allow_html=True,
    )
    if result.get("recommendation") and probability is not None:
        st.caption(result["recommendation"])


def render_entry(entry: dict, ctx: tuple[str | None, dict, float] | None = None, latest: bool = False) -> None:
    if entry["role"] == "assistant" and entry.get("path") and not entry.get("error"):
        render_agent_rows(entry, ctx, latest)
    if entry["role"] == "user":
        with st.chat_message("user", avatar=USER_AVATAR):
            # Kunci umsg_ dipakai CSS untuk gelembung rata kanan.
            with st.container(key=f"umsg_{entry['id']}"):
                if entry.get("direct"):
                    st.markdown("**Data pasien dikirim langsung ke sistem (tanpa chatbot)**")
                    st.caption(entry["content"])
                else:
                    st.markdown(entry["content"])
    else:
        with st.chat_message("assistant", avatar=str(webui.LOGO_PATH)):
            render_assistant(entry)


def patient_rows(collected: dict) -> str:
    rows = []
    for name in SHORT_NAMES:
        value = collected.get(name)
        if value is None:
            rows.append(
                f'<div class="sm-row empty"><span class="sm-check"></span>'
                f'<span class="sm-label">{SHORT_NAMES[name]}</span>'
                '<span class="sm-value">belum</span></div>'
            )
        else:
            rows.append(
                f'<div class="sm-row filled"><span class="sm-check">{CHECK_SVG}</span>'
                f'<span class="sm-label">{SHORT_NAMES[name]}</span>'
                f'<span class="sm-value">{html.escape(format_value(name, value))}</span></div>'
            )
    return f'<div class="sm-rows">{"".join(rows)}</div>'


def render_patient_row(values: dict) -> None:
    """Baris ringkas di atas chat: penghitung data, rincian (popover), Pasien baru, Alur.

    Menggantikan sidebar: di layar 1366 px sidebar memakan sekitar 280 px dari kolom chat,
    dan sidebar yang dilipat menyembunyikan tombol Pasien baru.
    """
    collected = values.get("collected_input") or {}
    filled = [name for name in FEATURES if collected.get(name) is not None]
    percent = 100 * len(filled) / len(FEATURES)
    with st.container(horizontal=True, vertical_alignment="center", gap="small", key="konsul_patient"):
        st.markdown(
            '<div class="sm-count"><b>Data pasien</b> '
            f'<span>{len(filled)} dari {len(FEATURES)} terisi</span>'
            f'<div class="sm-mini" role="img" aria-label="{len(filled)} dari {len(FEATURES)} data terisi">'
            f'<i style="width:{percent:.0f}%"></i></div></div>',
            unsafe_allow_html=True,
            width="stretch",
        )
        with st.popover("Rincian", icon=":material/checklist:", key="konsul_detail"):
            st.markdown(patient_rows(collected), unsafe_allow_html=True)
            if not filled and values.get("patient_count"):
                st.caption(
                    f"Pasien {values.get('patient_id')} sudah diproses. "
                    "Data pasien berikutnya akan tampil di sini."
                )
        st.button(
            "Pasien baru",
            icon=":material/person_add:",
            on_click=new_thread,
            type="primary",
            key="new_patient",
            disabled=auto_demo.running(st.session_state),
            help="Memulai percakapan baru, mengosongkan data pasien, dan mengosongkan denah.",
        )
        if st.button(":material/account_tree:", key="see_flow", help="Lihat alur sistem"):
            st.switch_page(ALUR_PAGE)


def render_map_bar() -> str:
    """Bilah di atas denah: mode, lalu pasien contoh (mode Pasien ini) atau ukuran populasi."""
    if st.session_state.get(MODE_KEY) not in MAP_MODES:
        st.session_state[MODE_KEY] = MAP_MODES[0]
    override = st.session_state.get(OVERRIDE_KEY)
    demo = auto_demo.running(st.session_state)
    with st.container(horizontal=True, vertical_alignment="center", gap="small", key="konsul_map_bar"):
        if demo:
            # Selama demo denah selalu "Pasien ini" (satu pasien); bilah berisi kendali demo.
            render_demo_buttons(demo)
            return MAP_MODES[0]
        mode = st.segmented_control(
            "Mode denah", MAP_MODES, key=MODE_KEY, label_visibility="collapsed", disabled=demo,
            help="Pasien ini: perjalanan pasien dari chat. Validasi populasi: hasil terhadap "
                 "DEATH_EVENT asli, termasuk pilihan 299 pasien.",
        )
        mode = mode or MAP_MODES[0]
        if mode == MAP_MODES[0]:
            with st.popover("Pasien contoh", icon=":material/patient_list:", key="konsul_examples",
                            disabled=demo):
                st.caption("Putar pasien contoh di denah (graph loop, tanpa LLM).")
                for label in world_trace.example_cases():
                    st.button(label, key=f"example_{label}", width="stretch",
                              on_click=play_example, args=(label,))
            if override:
                st.button("Kembali ke pasien chat", icon=":material/forum:", key="konsul_back",
                          on_click=clear_override)
        else:
            if st.session_state.get(POPULATION_KEY) not in POPULATIONS:
                st.session_state[POPULATION_KEY] = next(iter(POPULATIONS))
            st.segmented_control("Ukuran populasi", list(POPULATIONS), key=POPULATION_KEY,
                                 label_visibility="collapsed")
        render_demo_buttons(demo)
    return mode


def render_demo_buttons(demo: bool) -> None:
    """Simulasi otomatis; selama demo: Jeda/Lanjut, kecepatan, Tanpa LLM, dan Stop."""
    auto = auto_demo.current(st.session_state)
    if demo:
        paused = auto["paused"]
        st.button("Lanjutkan demo" if paused else "Jeda demo",
                  icon=":material/play_arrow:" if paused else ":material/pause:",
                  key="auto_pause", on_click=toggle_auto_pause,
                  help="Menjeda atau melanjutkan chat otomatis dan denah bersamaan.")
        if st.session_state.get(SPEED_KEY) not in SPEED_LABELS.values():
            st.session_state[SPEED_KEY] = SPEED_LABELS[auto["speed"]]
        st.segmented_control("Kecepatan demo", list(SPEED_LABELS.values()), key=SPEED_KEY,
                             label_visibility="collapsed", on_change=change_speed,
                             help="Kecepatan animasi denah dan pengetik. Jeda antarpanggilan Groq tetap berlaku.")
        st.toggle("Tanpa LLM (hemat Groq)", key=NO_LLM_KEY, on_change=change_no_llm,
                  help="Hanya untuk pasien dataset: data dikirim langsung ke graph supermen tanpa "
                       "chatbot. Angka dan kategori tetap dari model. Kasus contoh selalu lewat chatbot.")
    else:
        st.button("Simulasi otomatis", icon=":material/play_circle:", key="auto_start", type="primary",
                  on_click=start_auto,
                  help="Demo otomatis: satu pasien, satu masalah, bergantian. Chat mengetik dan "
                       "mengirim pesan ke chatbot asli; setelah 5 kasus contoh, pasien dataset terus datang.")
    if demo:
        st.button("Stop", icon=":material/stop:", key="auto_stop", on_click=stop_demo,
                  help="Hentikan demo, kosongkan chat, reset denah, dan kembali ke tampilan awal.")


def override_payload(override: dict) -> tuple[dict, str, str]:
    """Denah untuk putar ulang / pasien contoh: (payload, judul blok chat, catatan)."""
    if override["kind"] == "replay":
        request = override["request"]
        payload = compact(replay_world(json.dumps(request, sort_keys=True)), f"ulang-{override['n']}",
                          source=f"Putar ulang: {request['patient_id']}")
        note = "Putar ulang balasan ini: agen chat di lobi, lalu sub-graph supermen asli."
        if not payload["replay"]["matches"]:
            note += " Jalur saat diputar ulang berbeda dengan yang tercatat di chat."
        return payload, f"Putar ulang: {request['patient_id']}", note
    label = override["label"]
    case = world_trace.example_cases()[label]
    payload = compact(example_world(label), f"contoh-{override['n']}", source=f"Pasien contoh: {case['patient_id']}")
    return payload, f"Pasien contoh: {label}", f"{case['note']} {EXAMPLE_NOTE}"


def render_patient_map(values: dict) -> None:
    override = st.session_state.get(OVERRIDE_KEY)
    if override:
        payload, _, note = override_payload(override)
    else:
        focus = session_world(world_history(st.session_state.history), next_patient_id(values))
        auto = auto_demo.current(st.session_state)
        if auto_demo.active(st.session_state):
            # Demo: denah tenang yang sama, satu pasien aktif, ditambah aba-aba "done",
            # jeda/kecepatan, dan barisan pasien yang sudah keluar di Pintu Keluar.
            render_demo_card(auto)
            payload = {**focus, "demo": {**auto_demo.map_overlay(st.session_state), "epoch": auto["epoch"]}}
        else:
            payload = focus     # tampilan awal: denah tenang, hanya pasien dari chat
        note = None
    st.session_state["konsul_world_payload"] = payload
    render_world(payload, key=WORLD_KEY, on_done=on_world_done)
    if note:
        st.caption(note + " Pesan antaragennya tampil di chat sebelah kiri.")


def percent(value) -> str:
    return "-" if value is None else f"{value:.2%}"


def render_population() -> None:
    size = POPULATIONS[st.session_state[POPULATION_KEY]]
    if size == 299:
        st.warning(
            "239 dari 299 pasien adalah data latih model, jadi hasil validasi terlalu optimistis. "
            "Gunakan 60 pasien data uji untuk penilaian yang jujur.",
            icon=":material/warning:",
        )
    payload, metrics = population_run(size)
    payload = compact(payload, f"populasi-{size}", source=f"Populasi {size} pasien")
    st.session_state["konsul_world_payload"] = payload
    st.session_state["konsul_world_metrics"] = metrics
    render_world(payload, key=WORLD_KEY)

    with st.container(key="konsul_population_results"):
        st.markdown("**Validasi terhadap DEATH_EVENT asli** (model asli, graph loop)")
        cols = st.columns(4)
        cols[0].metric("Akurasi (ambang 0.5)", f"{metrics['accuracy']:.4f}")
        cols[1].metric("Presisi", f"{metrics['precision']:.4f}")
        cols[2].metric("Recall", f"{metrics['recall']:.4f}")
        cols[3].metric("Pasien yang berputar", metrics["looped"],
                       help=f"Masuk uji ketahanan atau perbaikan; {metrics['low_confidence']} "
                            "pasien berakhir dengan keyakinan RENDAH.")
        left, right = st.columns([2, 3])
        with left:
            st.markdown("**Confusion matrix** (ambang 0.5)")
            (tn, fp), (fn, tp) = metrics["confusion"]
            st.dataframe(
                pd.DataFrame({"Prediksi 0": [tn, fn], "Prediksi 1": [fp, tp]}, index=["Aktual 0", "Aktual 1"]),
                width="stretch",
            )
        with right:
            st.markdown("**Kalibrasi per kategori triage**")
            st.dataframe(
                pd.DataFrame([
                    {
                        "Kategori": row["kategori"],
                        "Jumlah": row["jumlah"],
                        "Rata-rata prob.": percent(row["rata_rata_probabilitas"]),
                        "DEATH_EVENT aktual": percent(row["death_event_aktual"]),
                    }
                    for row in metrics["calibration"]
                ]),
                hide_index=True,
                width="stretch",
            )
        st.caption(
            "Ambang 0.5 untuk metrik evaluasi model (sama dengan docs/evaluasi_terbaru.md); kategori "
            "triage memakai ambang 30% dan 60%. Cincin merah di pintu keluar: DEATH_EVENT asli = 1."
        )


def render_demo_notice() -> None:
    auto = auto_demo.current(st.session_state)
    if auto and auto.get("notice"):
        icon = ":material/hourglass_top:" if auto.get("hold_s") else ":material/info:"
        st.warning(auto["notice"], icon=icon)


def render_demo_card(auto: dict) -> None:
    """Ringkasan kumulatif di atas denah (header pasien dan ringkasan per pasien ada di chat)."""
    case = auto["current"]
    with st.container(key="demo_card"):
        title = f"{case.title} ({case.label})" if case.patient else case.title
        if case.patient and case.dataset_index is not None:
            title += f" · dataset indeks {case.dataset_index}"
        if auto.get("outcome"):
            title += f" · terdeteksi: {auto_demo.problem_of(auto['outcome'])}"
        if auto_demo.in_dataset(auto) and auto["case"] == len(auto_demo.FIXED) and auto["step"] == 0 \
                and auto["phase"] == "typing":
            title = "Kasus contoh selesai. Lanjut pasien dataset tanpa batas · " + title
        st.markdown(f"**{title}**")
        stats = auto["stats"]
        cats = " ".join(f"{k} {v}" for k, v in sorted(stats["categories"].items())) or "-"
        conf = " ".join(f"{'tanpa' if k == '-' else k} {v}" for k, v in sorted(stats["confidence"].items())) or "-"
        acc = f"{stats['correct'] / stats['scored']:.2%} ({stats['correct']}/{stats['scored']})" \
            if stats["scored"] else "-"
        loops = ", ".join(f"{name} {stats['loops'][name]}" for name in auto_demo.LOOP_TYPES)
        st.caption(f"Diproses **{stats['processed']}** · loop **{stats['looped']}** ({loops}) · kategori {cats} · "
                   f"keyakinan {conf} · akurasi berjalan {acc}",
                   help="Akurasi berjalan: hanya pasien dataset tanpa skenario uji, dibandingkan dengan "
                        "DEATH_EVENT asli. Angka dan kategori dari model, bukan dari LLM.")


def render_map(values: dict) -> None:
    if render_map_bar() == MAP_MODES[0]:
        render_patient_map(values)
    else:
        render_population()


def main() -> None:
    if not cleaning.MODEL_PATH.exists():
        st.error(model_missing_message(), icon=":material/error:")
        st.stop()
    if not os.environ.get("GROQ_API_KEY", "").strip():
        st.error(
            "GROQ_API_KEY belum diatur. Salin `.env.example` menjadi `.env`, isi "
            "`GROQ_API_KEY=gsk_...` dari https://console.groq.com/keys, lalu jalankan "
            "ulang aplikasi.",
            icon=":material/key:",
        )
        st.stop()

    init_session()
    process_auto_signal()
    demo = auto_demo.running(st.session_state)

    with st.container(key="konsul_cols"):
        left, right = st.columns([2, 3], gap="medium")

    with left:
        patient_row = st.container(key="konsul_patient_slot")
        chat = st.container(key="konsul_chat")
        if demo:
            # Kotak ketik terkunci: pengetik demo mengetik dan mengirim pesan skrip sendiri.
            typed = None
            with st.container(key="konsul_typer_slot"):
                render_typer(auto_demo.typer_data(st.session_state, now=time.time()), key=TYPER_KEY,
                             on_sent=on_typer_sent)
        else:
            typed = st.chat_input(PLACEHOLDER, key="konsul_input")
        render_demo_notice()
        st.caption(chat_graph.DISCLAIMER)

    with chat:
        text = typed or st.session_state.pop("pending", None)
        direct = st.session_state.pop("pending_direct", None)
        incoming = bool(text or direct)
        auto = auto_demo.current(st.session_state)
        if auto:
            render_demo_header(auto)
        welcome = st.empty()
        if not st.session_state.history and not auto:
            with welcome.container():
                render_welcome()
        history = st.session_state.history
        ctx = chat_log_context() if history else None
        last_reply = next((e["id"] for e in reversed(history) if e["role"] == "assistant"), None)
        for entry in history:
            render_entry(entry, ctx, latest=not incoming and entry["id"] == last_reply)

        demo_turn = False
        if direct:
            welcome.empty()
            user_entry, entry = run_direct(direct["raw"], direct["case"])
            hold(entry)
            st.session_state.history += [user_entry, entry]
            ctx = chat_log_context()
            entry["agent_log"] = ctx[1].get(entry["id"], [])
            render_entry(user_entry)
            render_entry(entry, ctx, latest=True)
            demo_turn = auto_demo.waiting(st.session_state)
            auto_demo.record_turn(st.session_state, entry, dataset_rows(),
                                  outcome=turn_outcome(entry, direct["case"]), now=time.time())
        elif text:
            welcome.empty()
            st.session_state.pop(HOLD_KEY, None)   # balasan baru: kartu sebelumnya tidak ditahan lagi
            clear_override()  # balasan baru: denah kembali mengikuti chat
            st.session_state[MODE_KEY] = MAP_MODES[0]
            user_entry = {"id": uuid.uuid4().hex, "role": "user", "content": text}
            st.session_state.history.append(user_entry)
            render_entry(user_entry)
            log_slot = st.container()   # log agen tampil di antara pesan pengguna dan balasan
            with st.chat_message("assistant", avatar=str(webui.LOGO_PATH)):
                with st.spinner(THINKING):
                    entry = run_turn(text)
                hold(entry)
                render_assistant(entry)
            st.session_state.history.append(entry)
            if auto_demo.waiting(st.session_state) and entry.get("error") and not entry.get("retry_later"):
                # Demo otomatis: coba ulang sekali, lalu lanjut ke langkah berikutnya (tidak macet).
                with st.chat_message("assistant", avatar=str(webui.LOGO_PATH)):
                    st.info("Balasan gagal. Demo mencoba ulang sekali...", icon=":material/refresh:")
                    with st.spinner(THINKING):
                        entry = run_turn(text)
                    hold(entry)
                    render_assistant(entry)
                st.session_state.history.append(entry)
            if entry.get("path") and not entry.get("error"):
                ctx = chat_log_context()
                entry["agent_log"] = ctx[1].get(entry["id"], [])
                with log_slot:
                    render_agent_rows(entry, ctx, latest=True)
            demo_turn = auto_demo.waiting(st.session_state)
            if demo_turn:
                auto = auto_demo.current(st.session_state)
                status = auto_demo.record_turn(st.session_state, entry, dataset_rows(),
                                               outcome=turn_outcome(entry, auto["current"]), now=time.time())
                if status == "retry_later":
                    # Batas Groq / jaringan: pesan ini dikirim ulang setelah menunggu,
                    # gelembung gagal dibuang agar pasien tidak tercatat dua kali.
                    st.session_state.history = [e for e in st.session_state.history
                                                if e["id"] not in (user_entry["id"], entry["id"])]
        override = st.session_state.get(OVERRIDE_KEY)
        if override and st.session_state.get(MODE_KEY, MAP_MODES[0]) == MAP_MODES[0]:
            render_override_block(override)

    # Baris data pasien dan denah dibuat terakhir agar menampilkan state setelah giliran ini.
    values = graph_values()
    with patient_row:
        render_patient_row(values)
    with right:
        with st.container(key="konsul_map"):
            render_map(values)
    if demo_turn:
        # Pengetik demo digambar sebelum balasan datang: satu rerun cepat (tanpa LLM)
        # agar ia menampilkan fase berikutnya (menunggu denah / selesai).
        st.rerun()

main()

