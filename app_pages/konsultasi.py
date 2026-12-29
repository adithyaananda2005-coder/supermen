"""Halaman Konsultasi: chat dengan graph supermen_chat, berdampingan dengan rumah sakit jantung.

Dua kolom: kiri (sekitar 40%) chatbot, kanan (sekitar 60%) simulasi rumah sakit yang
memutar perjalanan pesan setiap balasan baru. Layar sempit (< 1000 px): chat di atas,
denah di bawah.

Panel kanan punya dua mode di atas denah:
- "Pasien ini" (bawaan): tersinkron dengan chat. Bisa juga memutar ulang satu balasan
  (tombol "Putar simulasi pesan ini") atau pasien contoh (menu "Pasien contoh").
- "Populasi": 60 pasien data uji (atau 299 dengan peringatan) berjalan dan mengantre,
  lalu divalidasi terhadap DEATH_EVENT asli.

Semua logika chatbot ada di chat_graph.build_chat_graph; file ini hanya tampilan.
Angka dan kategori di kartu hasil serta baris data pasien dibaca dari state graph,
bukan dari teks LLM. Denah dibuat world_trace.session_payload dari jalur yang benar-benar
dilewati graph (deterministik, tanpa LLM).
"""
import html
import json
import os
import uuid

import pandas as pd

import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver

import chat_graph
import webui
import world_trace
from agent_messages import format_transcript
from components.hospital_world import render_world
from nodes import cleaning
from schema import FEATURES

ALUR_PAGE = "app_pages/alur_sistem.py"
# Panel kanan: mode denah dan pemutaran khusus (ulang balasan / pasien contoh).
MAP_MODES = ["Pasien ini", "Populasi"]
MODE_KEY = "konsul_map_mode"
OVERRIDE_KEY = "konsul_map_override"
POPULATIONS = {"60 pasien (data uji)": 60, "299 pasien (semua data)": 299}
POPULATION_KEY = "konsul_population"
EXAMPLE_NOTE = (
    "Pasien contoh memakai graph loop asli: evaluator, simulation, repair, reviewer, "
    "dan safe_report berjalan tanpa LLM."
)
PLACEHOLDER = "Tulis data pasien atau pertanyaan Anda"
THINKING = "Sedang memproses..."
REPORT_MARKER = "\nLaporan lengkap:\n"
WORLD_KEY = "konsul_world"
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



def new_thread() -> None:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = []
    clear_override()


@st.cache_resource
def chat_supermen_graph():
    return world_trace.build_chat_supermen_graph()


@st.cache_data(show_spinner=False)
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


@st.cache_data(show_spinner="Menjalankan graph untuk setiap pasien...")
def population_run(size: int) -> tuple[dict, dict]:
    data = world_trace.load_dataset()
    cases = world_trace.test_split(data) if size == 60 else data
    patients = world_trace.run_population(population_graph(), cases)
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
        item = {key: entry.get(key) for key in ("id", "role", "path", "collected", "error")}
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
    entry: dict = {"id": uuid.uuid4().hex, "role": "assistant", "path": []}
    try:
        for update in graph.stream(
            {"messages": [{"role": "user", "content": text}]}, graph_config(), stream_mode="updates"
        ):
            entry["path"].extend(update)
            # Data terkumpul saat giliran ini (sebelum dikosongkan setelah hasil), untuk
            # memutar ulang jejak pesan di denah kolom kanan.
            change = update.get("chat_intake")
            if isinstance(change, dict) and "collected_input" in change:
                entry["collected"] = dict(change["collected_input"] or {})
    except RuntimeError as exc:
        # Pesan dari chat_graph sudah ramah (kunci belum ada/ditolak, model Groq).
        return {**entry, "error": str(exc)}
    except FileNotFoundError:
        return {**entry, "error": model_missing_message()}
    except Exception as exc:  # jaringan, batas pemakaian Groq, dll.
        return {
            **entry,
            "error": f"Gagal mendapatkan jawaban ({type(exc).__name__}). Coba kirim ulang sebentar lagi.",
        }

    values = graph_values()
    entry["content"] = values["messages"][-1].text
    if "run_supermen" in entry["path"]:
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
    def chip(node: str) -> str:
        return f'<span class="sm-step">{html.escape(node)}</span>'

    parts = []
    for node in path:
        parts.append(chip(node))
        if node == "run_supermen" and supermen_path:
            inner = '<span class="sm-sep">›</span>'.join(chip(n) for n in supermen_path)
            parts[-1] += f'<span class="sm-sep">(</span>{inner}<span class="sm-sep">)</span>'
    steps = '<span class="sm-sep">›</span>'.join(parts)
    st.markdown(
        f'<div class="sm-path"><span>Jalur agen</span>{steps}</div>', unsafe_allow_html=True
    )


def render_assistant(entry: dict) -> None:
    if entry.get("error"):
        st.error(entry["error"], icon=":material/error:")
    else:
        result = entry.get("result")
        if result:
            render_result_card(result, entry["id"])
        main_text = entry["content"].split(REPORT_MARKER, 1)[0].strip()
        if main_text:
            st.markdown(as_markdown(main_text))
        if entry.get("path", [])[-1:] == ["out_of_scope"]:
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
                on_click=play_replay,
                args=(entry["id"],),
            )
        if result:
            with st.expander("Lihat alur agen", icon=":material/account_tree:"):
                passed = []
                for node in entry["path"]:
                    passed.append(node)
                    if node == "run_supermen":  # urutan sebenarnya: sub-graph di dalam run_supermen
                        passed += list(result.get("supermen_path") or [])
                webui.flow_chart(
                    highlight=passed,
                    compact=True,
                    alt="Alur agen pesan ini: " + " > ".join(passed),
                )
                st.caption("Node berwarna dilewati pesan ini; node samar tidak dilewati.")
    if entry.get("path"):
        render_path(entry["path"], (entry.get("result") or {}).get("supermen_path"))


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


def render_entry(entry: dict) -> None:
    if entry["role"] == "user":
        with st.chat_message("user", avatar=USER_AVATAR):
            # Kunci umsg_ dipakai CSS untuk gelembung rata kanan.
            with st.container(key=f"umsg_{entry['id']}"):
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
            help="Memulai percakapan baru, mengosongkan data pasien, dan mengosongkan denah.",
        )
        if st.button(":material/account_tree:", key="see_flow", help="Lihat alur sistem"):
            st.switch_page(ALUR_PAGE)


def render_map_bar() -> str:
    """Bilah di atas denah: mode, lalu pasien contoh (mode Pasien ini) atau ukuran populasi."""
    if st.session_state.get(MODE_KEY) not in MAP_MODES:
        st.session_state[MODE_KEY] = MAP_MODES[0]
    override = st.session_state.get(OVERRIDE_KEY)
    with st.container(horizontal=True, vertical_alignment="center", gap="small", key="konsul_map_bar"):
        mode = st.segmented_control(
            "Mode denah", MAP_MODES, key=MODE_KEY, label_visibility="collapsed",
            help="Pasien ini: tersinkron dengan chat. Populasi: pasien data uji berjalan dan mengantre.",
        )
        mode = mode or MAP_MODES[0]
        if mode == MAP_MODES[0]:
            with st.popover("Pasien contoh", icon=":material/patient_list:", key="konsul_examples"):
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
    return mode


def render_patient_map(values: dict) -> None:
    override = st.session_state.get(OVERRIDE_KEY)
    if override and override["kind"] == "replay":
        request = override["request"]
        payload = compact(replay_world(json.dumps(request, sort_keys=True)), f"ulang-{override['n']}",
                          source=f"Putar ulang: {request['patient_id']}")
        note = "Putar ulang balasan ini: agen chat di lobi, lalu sub-graph supermen asli."
        if not payload["replay"]["matches"]:
            note += " Jalur saat diputar ulang berbeda dengan yang tercatat di chat."
    elif override and override["kind"] == "example":
        label = override["label"]
        case = world_trace.example_cases()[label]
        payload = compact(example_world(label), f"contoh-{override['n']}",
                          source=f"Pasien contoh: {case['patient_id']}")
        note = f"{case['note']} {EXAMPLE_NOTE}"
    else:
        next_id = f"CHAT-{int(values.get('patient_count') or 0) + 1:03d}"
        payload = session_world(world_history(st.session_state.history), next_id)
        note = None
    st.session_state["konsul_world_payload"] = payload
    render_world(payload, key=WORLD_KEY)
    if note:
        st.caption(note)
        with st.expander("Transkrip pesan", icon=":material/description:"):
            messages = [e["message"] | {"step": e["step"]} for e in payload["events"]]
            st.code("\n".join(format_transcript(messages)) or "(tidak ada pesan)", language=None)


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

    with st.container(key="konsul_cols"):
        left, right = st.columns([2, 3], gap="medium")

    with left:
        patient_row = st.container(key="konsul_patient_slot")
        chat = st.container(key="konsul_chat")
        typed = st.chat_input(PLACEHOLDER, key="konsul_input")
        st.caption(chat_graph.DISCLAIMER)

    with chat:
        welcome = st.empty()
        if not st.session_state.history:
            with welcome.container():
                render_welcome()
        for entry in st.session_state.history:
            render_entry(entry)

        text = typed or st.session_state.pop("pending", None)
        if text:
            welcome.empty()
            clear_override()  # balasan baru: denah kembali mengikuti chat
            st.session_state[MODE_KEY] = MAP_MODES[0]
            user_entry = {"id": uuid.uuid4().hex, "role": "user", "content": text}
            st.session_state.history.append(user_entry)
            render_entry(user_entry)
            with st.chat_message("assistant", avatar=str(webui.LOGO_PATH)):
                with st.spinner(THINKING):
                    entry = run_turn(text)
                render_assistant(entry)
            st.session_state.history.append(entry)

    # Baris data pasien dan denah dibuat terakhir agar menampilkan state setelah giliran ini.
    values = graph_values()
    with patient_row:
        render_patient_row(values)
    with right:
        with st.container(key="konsul_map"):
            render_map(values)

main()

