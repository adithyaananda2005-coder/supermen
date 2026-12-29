"""Halaman Alur Sistem: visualisasi orkestrasi multi-agen Supermen (fase 7, versi loop).

Struktur diagram dibaca dari graph asli (get_graph().nodes / edges) lewat
flow_diagram.build_dot: graph supermen_chat dan graph supermen versi loop yang sama
dengan yang dipakai chat, main.py, dan LangSmith Studio. Mode langkah demi langkah
menjalankan graph supermen asli untuk empat skenario; setiap langkah, nilai yang
ditulis, dan pesan antaragen (agent_messages) berasal dari jejak eksekusi itu,
bukan ditulis tangan. Jumlah node, batas loop, dan ukuran dataset dibaca dari kode/data.
"""
import html
import json

import pandas as pd
import streamlit as st

import chat_graph
import flow_diagram
import webui
import world_trace
from flow_diagram import NODE_INFO, ROLES, graph_structure
from nodes import cleaning
from schema import MAX_REPAIR_ROUNDS, MAX_REVIEW_ROUNDS, MAX_SIM_ROUNDS, RECURSION_LIMIT

DATASET = webui.BASE_DIR / "data" / "heart_failure_clinical_records_dataset.csv"
MODES = ["Diagram lengkap", "Langkah demi langkah"]
STEP_KEY = "flow_step"
SCENARIO_KEY = "flow_scenario"

# Skenario langkah demi langkah: label -> pasien (dari world_trace.example_cases atau P001 + EF 150).
SCENARIOS = {
    "a. P001 lengkap": "P001 (data lengkap)",
    "b. Dekat ambang UJI-282": "Pasien dekat ambang (data uji indeks 282)",
    "c. EF 0,2 (repair)": "Data perlu perbaikan (EF ditulis 0.20)",
    "d. EF 150 (REVIEW)": "ef150",
}
HIDDEN_FIELDS = {"agent_messages"}


def scenario_input(label: str) -> dict:
    key = SCENARIOS[label]
    if key == "ef150":
        from main import P001

        return {"patient_id": "P001-EF150", "raw_input": {**P001["raw_input"], "ejection_fraction": 150}}
    case = world_trace.example_cases()[key]
    return {"patient_id": case["patient_id"], "raw_input": dict(case["raw_input"])}


def short_value(name: str, value) -> str:
    if name == "probability_rf" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return chat_graph.format_probability(value)
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False, default=str)
    else:
        text = str(value)
    return text if len(text) <= 110 else text[:107] + "..."


@st.cache_data(show_spinner="Menjalankan graph supermen asli untuk skenario ini...")
def scenario_trace(label: str) -> dict | None:
    """Jejak graph supermen versi loop untuk satu skenario; None jika model belum dilatih."""
    if not cleaning.MODEL_PATH.exists():
        return None
    from graph import graph as supermen_loop

    trace = world_trace.trace_patient(supermen_loop, scenario_input(label))
    steps, previous, seen = [], dict(trace["initial"]), 0
    for step in trace["steps"]:
        state = step["state"]
        messages = list(state.get("agent_messages") or [])
        new = messages[seen:]
        seen = len(messages)
        changed = {}
        for field in NODE_INFO[step["node"]]["writes"]:
            if field in HIDDEN_FIELDS or field not in state:
                continue
            if state.get(field) != previous.get(field):
                changed[field] = short_value(field, state.get(field))
        steps.append({
            "node": step["node"],
            "messages": [{"sender": m["sender"], "receiver": m["receiver"], "kind": m["kind"],
                          "text": m["text"], "round": int(m.get("round") or 0)} for m in new],
            "changed": changed,
        })
        previous = dict(state)
    final = trace["final"]
    probability = final.get("probability_rf")
    return {
        "steps": steps,
        "path": trace["path"],
        "category": final.get("risk_category"),
        "probability": None if probability is None else chat_graph.format_probability(probability),
        "confidence": final.get("confidence"),
        "rounds": trace["path"].count("simulation"),
        "repairs": trace["path"].count("repair"),
    }


@st.cache_data
def dataset_shape() -> tuple[int, int]:
    data = pd.read_csv(DATASET)
    return data.shape


@st.cache_data
def test_size() -> int:
    return len(world_trace.test_split(world_trace.load_dataset()))


def change_step(delta: int, total: int) -> None:
    st.session_state[STEP_KEY] = min(max(st.session_state.get(STEP_KEY, 0) + delta, 0), total - 1)


def reset_step() -> None:
    st.session_state[STEP_KEY] = 0


def render_full(chat_g, sup_g) -> None:
    chat_nodes, _ = graph_structure(chat_g)
    sup_nodes, _ = graph_structure(sup_g)
    left, right = st.columns([7, 3], gap="large")
    with left:
        webui.flow_chart(
            alt=f"Diagram dua lapis: graph supermen_chat ({len(chat_nodes) - 2} node) dengan graph supermen "
                f"versi loop ({len(sup_nodes) - 2} node, 3 loop umpan balik) di dalam run_supermen"
        )
    with right:
        st.markdown("**Peran agen**")
        st.markdown(flow_diagram.legend_html(), unsafe_allow_html=True)
        st.markdown(
            "**Cara membaca**\n\n"
            "- Lapis luar adalah graph `supermen_chat`: menerima pesan lalu memilih rute "
            "(tentang sistem, di luar cakupan, data kurang, data cukup).\n"
            f"- Kotak `run_supermen` adalah graph `supermen` versi loop ({len(sup_nodes) - 2} node).\n"
            "- Garis oranye putus-putus adalah loop umpan balik: "
            f"**perbaikan data** (repair → intake, maks {MAX_REPAIR_ROUNDS}x), "
            f"**uji ulang** (simulation → triage, maks {MAX_SIM_ROUNDS}x), dan "
            f"**revisi laporan** (reviewer → report, maks {MAX_REVIEW_ROUNDS}x).\n"
            "- Garis abu-abu putus-putus adalah edge bersyarat lainnya."
        )
        st.caption(
            "Node dan edge dibaca dari get_graph() graph asli di chat_graph.py dan graph.py "
            "(graph yang sama dengan chat, main.py, dan LangSmith Studio)."
        )
    st.subheader("Tugas tiap node")
    st.table(pd.DataFrame(flow_diagram.node_rows(chat_g, sup_g)), hide_index=True)


def message_html(m: dict) -> str:
    kind = world_trace.KIND_LABELS.get(m["kind"], m["kind"])
    loop = f'<span class="sm-msg-loop">↺ putaran {m["round"]}</span>' if m["round"] else ""
    return (
        f'<div class="sm-msg"><div class="sm-msg-who"><b>{html.escape(m["sender"])}</b> → '
        f'{html.escape(m["receiver"])} <span class="sm-msg-kind">{html.escape(kind)}</span>{loop}</div>'
        f'<div>{html.escape(m["text"])}</div></div>'
    )


def render_steps() -> None:
    label = st.segmented_control(
        "Skenario", list(SCENARIOS), default=next(iter(SCENARIOS)), key=SCENARIO_KEY, required=True,
        on_change=reset_step, label_visibility="collapsed",
    )
    trace = scenario_trace(label)
    if trace is None:
        st.info("Model belum dilatih: jalankan train_model.py agar skenario bisa dihitung dari graph asli.")
        return
    steps = trace["steps"]
    total = len(steps)
    index = min(st.session_state.get(STEP_KEY, 0), total - 1)
    st.session_state[STEP_KEY] = index
    step = steps[index]
    result = trace["category"] + (f" {trace['probability']}" if trace["probability"] else "")
    st.caption(
        f"Dihitung dari graph asli: {total} langkah · hasil {result} · keyakinan {trace['confidence'] or '-'} · "
        f"putaran simulasi {trace['rounds']} · repair {trace['repairs']}"
    )

    with st.container(horizontal=True, vertical_alignment="center"):
        st.button("Sebelumnya", icon=":material/arrow_back:", key="step_prev",
                  on_click=change_step, args=(-1, total), disabled=index == 0)
        st.markdown(f"**Langkah {index + 1} dari {total}** · {html.escape(label)}", width="stretch",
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
            highlight=["chat_intake", "run_supermen", *visited],
            active=step["node"],
            alt=f"Langkah {index + 1}: node {step['node']} disorot",
        )
    with right, st.container(border=True, key="step_card"):
        rounds = sorted({m["round"] for m in step["messages"] if m["round"]})
        stage = "Graph supermen" + (f" · putaran {', '.join(map(str, rounds))}" if rounds else "")
        changed = "".join(
            f"<li><code>{html.escape(k)}</code> = {html.escape(v)}</li>" for k, v in step["changed"].items()
        ) or "<li>tidak ada perubahan nilai</li>"
        messages = "".join(message_html(m) for m in step["messages"]) or '<div class="sm-msg">-</div>'
        st.markdown(
            f'<div class="sm-step-head">{html.escape(stage)}</div>'
            f'<div class="sm-step-title">{html.escape(step["node"])}</div>'
            f'<span class="sm-step-role" style="border-color:{role.border};background:{role.fill};'
            f'color:{role.text}">{role.name} · {role.short}</span>'
            f'<div class="sm-fields">Tugas: {html.escape(info["task"])} (pemilik: {info["owner"]})</div>'
            f'<div class="sm-step-head">Pesan antaragen pada langkah ini</div>{messages}'
            f'<div class="sm-step-head">Nilai yang ditulis ke State</div><ul class="sm-changed">{changed}</ul>',
            unsafe_allow_html=True,
        )


def render_fit(chat_g, sup_g) -> None:
    chat_nodes, _ = graph_structure(chat_g)
    sup_nodes, _ = graph_structure(sup_g)
    n_chat, n_sup = len(chat_nodes) - 2, len(sup_nodes) - 2
    rows, cols = dataset_shape()
    st.subheader("Kesesuaian dengan instruksi tugas besar")
    st.markdown(
        f"""
- **LangGraph dan LangChain.** Dua StateGraph: `supermen` (graph.py) dan `supermen_chat`
  (chat_graph.py) yang memanggil `supermen` sebagai sub-graph. LangChain dipakai untuk ChatGroq
  dengan structured output (chat_graph.py) dan PromptTemplate laporan (nodes/report.py).
- **Minimal 3 agen yang saling berelasi: {n_sup + n_chat} node** ({n_sup} node inti di `supermen` dan
  {n_chat} node chatbot di `supermen_chat`) dengan {len(ROLES)} peran agen. Semua berbagi satu State
  dan saling mengirim pesan antaragen (`agent_messages`).
- **Agen dengan model AI.** Agen Prediksi (`classification`) memakai Random Forest scikit-learn
  yang dilatih `train_model.py` (models/rf_bundle.joblib).
- **Satu agen satu tugas.** Setiap node adalah satu fungsi dengan satu tugas, seperti di tabel.
- **3 loop umpan balik dengan batas.** Perbaikan data (repair → intake, maks {MAX_REPAIR_ROUNDS}x),
  uji ulang (simulation → triage, maks {MAX_SIM_ROUNDS}x), revisi laporan (reviewer → report,
  maks {MAX_REVIEW_ROUNDS}x, lalu safe_report), dan `recursion_limit` {RECURSION_LIMIT} sebagai pengaman.
- **Visualisasi.** LangSmith Studio (langgraph.json membaca `graph.py:graph` dan
  `chat_graph.py:graph`), halaman Alur Sistem ini (diagram dari get_graph()), dan simulasi rumah
  sakit di Konsultasi (denah dari jejak graph asli, pesan antaragen di chat).
- **Simulasi populasi ala Simile.** Mode "Validasi populasi" di Konsultasi menjalankan
  {test_size()} pasien data uji (atau {rows} pasien) lewat graph loop asli, lalu membandingkan hasilnya
  dengan DEATH_EVENT asli (akurasi, presisi, recall, kalibrasi per kategori).
- **Dataset UCI.** Heart Failure Clinical Records (UCI Machine Learning Repository), {rows} pasien
  dan {cols} kolom (data/heart_failure_clinical_records_dataset.csv).
"""
    )


def main() -> None:
    st.set_page_config(layout="wide")  # diagram dan penjelasan berdampingan
    chat_g, sup_g = webui.structure_graphs()
    n_chat = len(graph_structure(chat_g)[0]) - 2
    n_sup = len(graph_structure(sup_g)[0]) - 2
    st.subheader("Alur sistem multi-agen")
    st.caption(
        f"Graph supermen_chat ({n_chat} node) menerima pesan; di dalam kotak run_supermen, graph supermen "
        f"versi loop ({n_sup} node) memvalidasi, memprediksi, menguji keyakinan, dan menyusun laporan, "
        "dengan 3 loop umpan balik."
    )
    mode = st.segmented_control(
        "Tampilan", MODES, default=MODES[0], key="flow_mode", required=True,
        label_visibility="collapsed",
    )
    if mode == MODES[1]:
        render_steps()
    else:
        render_full(chat_g, sup_g)
    render_fit(chat_g, sup_g)


main()
