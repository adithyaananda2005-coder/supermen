"""Halaman Konsultasi: chat dengan graph supermen_chat.

Semua logika chatbot ada di chat_graph.build_chat_graph; file ini hanya tampilan.
Angka dan kategori di kartu hasil serta panel data pasien dibaca dari state graph,
bukan dari teks LLM.
"""
import html
import os
import uuid

import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver

import chat_graph
import webui
from nodes import cleaning
from schema import FEATURES

ALUR_PAGE = "app_pages/alur_sistem.py"
PLACEHOLDER = "Tulis data pasien atau pertanyaan Anda"
THINKING = "Sedang memproses..."
REPORT_MARKER = "\nLaporan lengkap:\n"
USER_AVATAR = ":material/person:"

P001_PART1 = (
    "Pasien laki-laki 65 tahun, anemia, ejection fraction 20%, kreatinin 1,9, "
    "natrium 130, hipertensi, tidak diabetes, tidak merokok."
)

# (kunci, judul, keterangan, ikon, pesan yang dikirim)
STARTERS = [
    ("cek", "Cek risiko pasien", "Coba dengan contoh pasien laki-laki 65 tahun",
     ":material/monitor_heart:", P001_PART1),
    ("hf", "Apa itu gagal jantung?", "Penjelasan singkat dengan bahasa sehari-hari",
     ":material/menu_book:", "Apa itu gagal jantung?"),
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
    columns = st.columns(len(STARTERS))
    for column, (key, title, description, icon, message) in zip(columns, STARTERS):
        with column:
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
        if result and result.get("report"):
            with st.expander("Lihat laporan lengkap", icon=":material/description:"):
                st.code(result["report"], language=None, wrap_lines=True)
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


def render_entry(entry: dict) -> None:
    if entry["role"] == "user":
        with st.chat_message("user", avatar=USER_AVATAR):
            # Kunci umsg_ dipakai CSS untuk gelembung rata kanan.
            with st.container(key=f"umsg_{entry['id']}"):
                st.markdown(entry["content"])
    else:
        with st.chat_message("assistant", avatar=str(webui.LOGO_PATH)):
            render_assistant(entry)


def render_sidebar(values: dict) -> None:
    collected = values.get("collected_input") or {}
    filled = [name for name in FEATURES if collected.get(name) is not None]
    order = list(SHORT_NAMES)

    with st.sidebar:
        st.subheader("Data pasien")
        st.caption(f"{len(filled)} dari {len(FEATURES)} terisi")
        st.progress(len(filled) / len(FEATURES))
        rows = []
        for name in order:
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
        st.markdown(f'<div class="sm-rows">{"".join(rows)}</div>', unsafe_allow_html=True)

        if not filled and values.get("patient_count"):
            st.caption(
                f"Pasien {values.get('patient_id')} sudah diproses. "
                "Data pasien berikutnya akan tampil di sini."
            )
        st.space("small")
        st.button(
            "Pasien baru",
            icon=":material/person_add:",
            on_click=new_thread,
            type="primary",
            width="stretch",
        )
        st.caption("Memulai percakapan baru dan mengosongkan data pasien.")
        if st.button("Lihat alur sistem", icon=":material/account_tree:", width="stretch"):
            st.switch_page(ALUR_PAGE)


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

    welcome = st.empty()
    if not st.session_state.history:
        with welcome.container():
            render_welcome()

    for entry in st.session_state.history:
        render_entry(entry)

    typed = st.chat_input(PLACEHOLDER)
    st.bottom.caption(chat_graph.DISCLAIMER)
    text = typed or st.session_state.pop("pending", None)

    if text:
        welcome.empty()
        user_entry = {"id": uuid.uuid4().hex, "role": "user", "content": text}
        st.session_state.history.append(user_entry)
        render_entry(user_entry)
        with st.chat_message("assistant", avatar=str(webui.LOGO_PATH)):
            with st.spinner(THINKING):
                entry = run_turn(text)
            render_assistant(entry)
        st.session_state.history.append(entry)

    # Panel dibuat terakhir agar menampilkan state graph setelah giliran ini.
    render_sidebar(graph_values())


main()

