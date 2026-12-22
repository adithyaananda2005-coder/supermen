"""Halaman Alur Sistem: visualisasi orkestrasi multi-agen Supermen.

Struktur diagram dibaca dari graph asli (get_graph().nodes / edges) lewat
flow_diagram.build_dot. Angka di mode langkah demi langkah berasal dari
menjalankan graph supermen asli untuk P001, bukan ditulis tangan.
"""
import copy
import html

import pandas as pd
import streamlit as st

import chat_graph
import flow_diagram
import webui
from flow_diagram import NODE_INFO, ROLES, graph_structure
from nodes import cleaning

DATASET = webui.BASE_DIR / "data" / "heart_failure_clinical_records_dataset.csv"
MODES = ["Diagram lengkap", "Langkah demi langkah"]


@st.cache_resource
def p001_trace():
    """Jalankan P001 lewat graph supermen asli; None jika model belum dilatih."""
    if not cleaning.MODEL_PATH.exists():
        return None
    from graph import build_graph
    from main import P001

    case = copy.deepcopy(P001)
    final, path = chat_graph.run_subgraph(
        build_graph(), {"patient_id": case["patient_id"], "raw_input": case["raw_input"]}
    )
    return {"state": final, "path": path}


@st.cache_data
def dataset_shape() -> tuple[int, int]:
    data = pd.read_csv(DATASET)
    return data.shape


def build_steps(trace: dict | None) -> list[dict]:
    """Urutan alur P001: dua pesan chat, lalu 6 node supermen di dalam run_supermen."""
    s = (trace or {}).get("state", {})
    probability = s.get("probability_rf")
    prob_text = chat_graph.format_probability(probability) if probability is not None else "(model belum dilatih)"
    category = s.get("risk_category", "?")
    imputed = s.get("imputed_fields") or []
    steps = [
        ("chat_intake", "Pesan 1",
         "Pengguna menulis data P001 dalam bahasa sehari-hari. LLM Groq mengekstrak 9 atribut "
         "ke collected_input; CPK dan trombosit belum disebut, jadi rutenya \"data kurang\"."),
        ("ask_missing", "Pesan 1",
         "Agen menanyakan CPK dan trombosit sekali saja. Panel Data pasien menunjukkan 9 dari 11 terisi."),
        ("chat_intake", "Pesan 2",
         "Pengguna menjawab \"CPK 582, trombosit 265 ribu\". Data menjadi 11 dari 11, rutenya \"data cukup\"."),
        ("run_supermen", "Pesan 2",
         "Orkestrator memanggil graph supermen 6 node sebagai sub-graph dan mencatat urutan node "
         "yang dilewati ke supermen_path."),
        ("intake", "Graph supermen",
         f"Semua nilai P001 lengkap dan dalam rentang, is_valid = {s.get('is_valid', True)}. "
         "Rutenya \"valid\" ke cleaning."),
        ("cleaning", "Graph supermen",
         "Fitur disiapkan untuk model. Atribut yang diimputasi: "
         + (", ".join(imputed) if imputed else "tidak ada") + "."),
        ("classification", "Graph supermen",
         f"Model Random Forest menghitung probability_rf = {prob_text} untuk P001."),
        ("triage", "Graph supermen",
         f"Probabilitas {prob_text} dibandingkan ambang 30% dan 60%, hasilnya kategori {category}."),
        ("recommendation", "Graph supermen",
         f"Rekomendasi untuk kategori {category}: {s.get('recommendation', '-')}"),
        ("report", "Graph supermen",
         "Laporan lengkap disusun dengan PromptTemplate LangChain, termasuk catatan bahwa sistem "
         "bukan alat diagnosis."),
        ("chat_response", "Pesan 2",
         f"Balasan dikirim ke pengguna. Kartu hasil membaca kategori {category} dan probabilitas "
         f"{prob_text} langsung dari State, bukan dari teks LLM."),
    ]
    return [dict(node=n, stage=st_, text=t) for n, st_, t in steps]


def change_step(delta: int, total: int) -> None:
    st.session_state.flow_step = min(max(st.session_state.flow_step + delta, 0), total - 1)


def render_full(chat_g, sup_g) -> None:
    left, right = st.columns([7, 3], gap="large")
    with left:
        webui.flow_chart(
            alt="Diagram dua lapis: graph supermen_chat dengan graph supermen 6 node di dalam run_supermen"
        )
    with right:
        st.markdown("**Peran agen**")
        st.markdown(flow_diagram.legend_html(), unsafe_allow_html=True)
        st.markdown(
            "**Cara membaca**\n\n"
            "- Lapis luar adalah graph `supermen_chat`: menerima pesan, lalu memilih satu dari empat "
            "rute (tentang sistem, di luar cakupan, data kurang, data cukup).\n"
            "- Kotak `run_supermen` adalah sub-graph `supermen`: enam agen berurutan dari validasi "
            "sampai laporan.\n"
            "- Data tidak valid langsung dari `intake` ke `recommendation`, tanpa prediksi.\n"
            "- Garis putus-putus adalah edge bersyarat (routing)."
        )
        st.caption(
            "Node dan edge dibaca dari get_graph() graph asli di chat_graph.py dan graph.py, "
            "sehingga diagram selalu sesuai kode."
        )
    st.subheader("Tugas tiap node")
    st.table(pd.DataFrame(flow_diagram.node_rows(chat_g, sup_g)), hide_index=True)


def render_steps(trace: dict | None) -> None:
    steps = build_steps(trace)
    total = len(steps)
    if "flow_step" not in st.session_state:
        st.session_state.flow_step = 0
    index = st.session_state.flow_step
    step = steps[index]

    with st.container(horizontal=True, vertical_alignment="center"):
        st.button("Sebelumnya", icon=":material/arrow_back:", key="step_prev",
                  on_click=change_step, args=(-1, total), disabled=index == 0)
        st.markdown(f"**Langkah {index + 1} dari {total}** · alur pasien P001", width="stretch",
                    text_alignment="center")
        st.button("Berikutnya", icon=":material/arrow_forward:", key="step_next", type="primary",
                  on_click=change_step, args=(1, total), disabled=index == total - 1)
    st.progress((index + 1) / total)

    info = NODE_INFO[step["node"]]
    role = ROLES[info["role"]]
    left, right = st.columns([3, 2], gap="large")
    with left:
        visited = [s["node"] for s in steps[: index + 1]]
        webui.flow_chart(
            highlight=visited,
            active=step["node"],
            alt=f"Langkah {index + 1}: node {step['node']} disorot",
        )
    with right, st.container(border=True, key="step_card"):
        st.markdown(
            f'<div class="sm-step-head">{html.escape(step["stage"])}</div>'
            f'<div class="sm-step-title">{html.escape(step["node"])}</div>'
            f'<span class="sm-step-role" style="border-color:{role.border};background:{role.fill};'
            f'color:{role.text}">{role.name} · {role.short}</span>'
            f"<div>{html.escape(step['text'])}</div>"
            f'<div class="sm-fields">Tugas: {html.escape(info["task"])}<br/>'
            f'Membaca: <code>{"</code> <code>".join(info["reads"])}</code><br/>'
            f'Menulis: <code>{"</code> <code>".join(info["writes"])}</code></div>',
            unsafe_allow_html=True,
        )
    if trace is None:
        st.caption("Model belum dilatih: angka P001 tampil setelah train_model.py dijalankan.")


def render_fit(chat_g, sup_g) -> None:
    chat_nodes, _ = graph_structure(chat_g)
    sup_nodes, _ = graph_structure(sup_g)
    n_chat, n_sup = len(chat_nodes) - 2, len(sup_nodes) - 2
    rows, cols = dataset_shape()
    st.subheader("Kesesuaian dengan instruksi tugas besar")
    st.markdown(
        f"""
- **LangGraph dan LangChain.** Dua StateGraph: `supermen` ({n_sup} node, graph.py) dan
  `supermen_chat` ({n_chat} node, chat_graph.py) yang memanggil `supermen` sebagai sub-graph.
  LangChain dipakai untuk ChatGroq dengan structured output (chat_graph.py) dan PromptTemplate
  laporan (nodes/report.py).
- **Minimal 3 agen yang saling berelasi.** {len(ROLES)} peran agen berbagi satu State: hasil
  tulisan satu agen menjadi bacaan agen berikutnya (kolom Membaca dan Menulis di tabel).
- **Agen dengan model AI.** Agen Prediksi (`classification`) memakai Random Forest scikit-learn
  yang dilatih `train_model.py` (models/rf_bundle.joblib).
- **Satu agen satu tugas.** Setiap node adalah satu fungsi dengan satu tugas, seperti di tabel.
- **Dataset UCI.** Heart Failure Clinical Records (UCI Machine Learning Repository), {rows} pasien
  dan {cols} kolom (data/heart_failure_clinical_records_dataset.csv).
"""
    )


def main() -> None:
    st.set_page_config(layout="wide")  # diagram dan penjelasan berdampingan
    chat_g, sup_g = webui.structure_graphs()
    st.subheader("Alur sistem multi-agen")
    st.caption(
        "Graph supermen_chat menerima pesan; di dalam kotak run_supermen, graph supermen "
        "menjalankan enam agen dari validasi sampai laporan."
    )
    mode = st.segmented_control(
        "Tampilan", MODES, default=MODES[0], key="flow_mode", required=True,
        label_visibility="collapsed",
    )
    if mode == MODES[1]:
        render_steps(p001_trace())
    else:
        render_full(chat_g, sup_g)
    render_fit(chat_g, sup_g)


main()
