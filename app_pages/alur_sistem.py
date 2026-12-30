"""Halaman Alur Sistem: visualisasi orkestrasi 6 agen Supermen (fase 8, 3 loop).

Struktur diagram dibaca dari graph asli (get_graph().nodes / edges) lewat
flow_diagram.build_dot: graph 6 agen (agents/graph.py) yang sama dengan yang dipakai
chat, main.py, dan LangSmith Studio. Mode langkah demi langkah menjalankan graph itu
untuk empat skenario; setiap langkah, fungsi lama yang dipanggil, nilai yang ditulis,
dan pesan antaragen (agent_messages) berasal dari jejak eksekusi itu, bukan ditulis
tangan. Jumlah agen, batas loop, dan ukuran dataset dibaca dari kode/data.
"""
import html
import json

import pandas as pd
import streamlit as st

import chat_graph
import flow_diagram
import webui
import world_trace
from agent_messages import AGENTS
from flow_diagram import NODE_INFO, OWNERS, ROLES, graph_structure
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


@st.cache_data(show_spinner="Menjalankan graph 6 agen asli untuk skenario ini...")
def scenario_trace(label: str) -> dict | None:
    """Jejak graph 6 agen untuk satu skenario; None jika model belum dilatih."""
    if not cleaning.MODEL_PATH.exists():
        return None
    trace = world_trace.trace_patient(webui.structure_graph(), scenario_input(label))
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
            "functions": [part["function"] for m in new for part in m.get("parts") or []],
            "changed": changed,
        })
        previous = dict(state)
    final = trace["final"]
    functions = list(final.get("supermen_path") or [])
    probability = final.get("probability_rf")
    return {
        "steps": steps,
        "path": trace["path"],
        "category": final.get("risk_category"),
        "probability": None if probability is None else chat_graph.format_probability(probability),
        "confidence": final.get("confidence"),
        "rounds": functions.count("simulation"),
        "repairs": functions.count("repair"),
        "revisions": int(final.get("review_round") or 0),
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


def render_full(graph) -> None:
    nodes, _ = graph_structure(graph)
    n_agents = len(nodes) - 2
    left, right = st.columns([7, 3], gap="large")
    with left:
        webui.flow_chart(
            alt=f"Diagram graph {n_agents} agen dengan 3 loop: perbaikan data (penerima ke penerima), "
                "uji ulang simulasi (evaluasi ke triase), revisi laporan (laporan ke laporan)"
        )
    with right:
        st.markdown("**Agen**")
        st.markdown(flow_diagram.legend_html(), unsafe_allow_html=True)
        st.markdown(
            "**Cara membaca**\n\n"
            f"- Satu graph LangGraph dengan **{n_agents} agen**. Setiap agen memanggil fungsi lama "
            "(baris kecil di kotak agen) tanpa mengubahnya.\n"
            "- Pesan yang bukan data pasien dijawab Agen Penerima lalu selesai.\n"
            "- Garis oranye putus-putus adalah 3 loop umpan balik: "
            f"**perbaikan data** (Penerima → Penerima, maks {MAX_REPAIR_ROUNDS}x), "
            f"**uji ulang simulasi** (Evaluasi → Triase, maks {MAX_SIM_ROUNDS}x), dan "
            f"**revisi laporan** (Laporan → Laporan, maks {MAX_REVIEW_ROUNDS}x, lalu laporan aman).\n"
            "- Garis abu-abu putus-putus adalah edge bersyarat lainnya."
        )
        st.caption(
            "Agen dan edge dibaca dari get_graph() graph asli di agents/graph.py "
            "(graph yang sama dengan chat, main.py, dan LangSmith Studio)."
        )
    st.subheader("Tugas tiap agen")
    st.table(pd.DataFrame(flow_diagram.node_rows(graph)), hide_index=True)
    st.subheader("Agen baru → fungsi lama")
    st.caption("Fungsi node lama tetap di file pemiliknya (nodes/, chat_graph.py) dan dipanggil agen "
               "tanpa diubah, dalam urutan yang sama dengan graph 11 node lama.")
    st.table(pd.DataFrame(flow_diagram.function_rows()), hide_index=True)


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
        f"Dihitung dari graph asli: {total} langkah agen · hasil {result} · keyakinan "
        f"{trace['confidence'] or '-'} · putaran simulasi {trace['rounds']} · perbaikan data "
        f"{trace['repairs']} · revisi laporan {trace['revisions']}"
    )

    with st.container(horizontal=True, vertical_alignment="center"):
        st.button("Sebelumnya", icon=":material/arrow_back:", key="step_prev",
                  on_click=change_step, args=(-1, total), disabled=index == 0)
        st.markdown(f"**Langkah {index + 1} dari {total}** · {html.escape(label)}", width="stretch",
                    text_alignment="center")
        st.button("Berikutnya", icon=":material/arrow_forward:", key="step_next", type="primary",
                  on_click=change_step, args=(1, total), disabled=index == total - 1)
    st.progress((index + 1) / total)

    role = ROLES[step["node"]]
    left, right = st.columns([3, 2], gap="large")
    with left:
        visited = [s["node"] for s in steps[: index + 1]]
        webui.flow_chart(
            highlight=visited,
            active=step["node"],
            alt=f"Langkah {index + 1}: {role.name} disorot",
        )
    with right, st.container(border=True, key="step_card"):
        rounds = sorted({m["round"] for m in step["messages"] if m["round"]})
        stage = f"Langkah {index + 1}" + (f" · putaran {', '.join(map(str, rounds))}" if rounds else "")
        changed = "".join(
            f"<li><code>{html.escape(k)}</code> = {html.escape(v)}</li>" for k, v in step["changed"].items()
        ) or "<li>tidak ada perubahan nilai</li>"
        messages = "".join(message_html(m) for m in step["messages"]) or '<div class="sm-msg">-</div>'
        st.markdown(
            f'<div class="sm-step-head">{html.escape(stage)}</div>'
            f'<div class="sm-step-title notranslate" translate="no">{html.escape(role.name)}</div>'
            f'<span class="sm-step-role" style="border-color:{role.border};background:{role.fill};'
            f'color:{role.text}">{html.escape(step["node"])} · {role.short}</span>'
            f'<div class="sm-fields">Tugas: {html.escape(AGENTS[step["node"]]["task"])} '
            f'(pemilik: {html.escape(OWNERS[step["node"]])})</div>'
            f'<div class="sm-fields">Fungsi lama yang dipanggil: <code>'
            f'{html.escape(" → ".join(step["functions"]) or "-")}</code></div>'
            f'<div class="sm-step-head">Pesan antaragen pada langkah ini</div>{messages}'
            f'<div class="sm-step-head">Nilai yang ditulis ke State</div><ul class="sm-changed">{changed}</ul>',
            unsafe_allow_html=True,
        )


def render_fit(graph) -> None:
    nodes, _ = graph_structure(graph)
    n_agents = len(nodes) - 2
    n_functions = sum(len(info["functions"]) for info in AGENTS.values())
    rows, cols = dataset_shape()
    st.subheader("Kesesuaian dengan instruksi tugas besar")
    st.markdown(
        f"""
- **LangGraph dan LangChain.** Satu StateGraph `supermen` dengan {n_agents} agen (agents/graph.py).
  LangChain dipakai untuk ChatGroq dengan structured output (chat_graph.py) dan PromptTemplate
  laporan (nodes/report.py).
- **Minimal 3 agen yang saling berelasi: {n_agents} agen** yang memanggil {n_functions} fungsi lama.
  Semua berbagi satu State dan saling mengirim pesan antaragen (`agent_messages`).
- **Agen dengan model AI.** Agen Prediksi (`classification`) memakai Random Forest scikit-learn
  yang dilatih `train_model.py` (models/rf_bundle.joblib).
- **Satu agen satu tugas.** Setiap agen memegang satu tahap, seperti di tabel tugas.
- **3 loop umpan balik dengan batas.** Perbaikan data (Penerima → Penerima, maks {MAX_REPAIR_ROUNDS}x),
  uji ulang simulasi (Evaluasi → Triase, maks {MAX_SIM_ROUNDS}x), revisi laporan (Laporan → Laporan,
  maks {MAX_REVIEW_ROUNDS}x, lalu laporan aman), dan `recursion_limit` {RECURSION_LIMIT} sebagai pengaman.
- **Visualisasi.** LangSmith Studio (langgraph.json membaca `agents/graph.py:graph`), halaman Alur
  Sistem ini (diagram dari get_graph()), simulasi rumah sakit 2D di Konsultasi, dan Simulasi 3D.
- **Simulasi populasi ala Simile.** Mode "Validasi populasi" di Konsultasi menjalankan
  {test_size()} pasien data uji (atau {rows} pasien) lewat graph 6 agen, lalu membandingkan hasilnya
  dengan DEATH_EVENT asli (akurasi, presisi, recall, kalibrasi per kategori).
- **Dataset UCI.** Heart Failure Clinical Records (UCI Machine Learning Repository), {rows} pasien
  dan {cols} kolom (data/heart_failure_clinical_records_dataset.csv).
"""
    )


def main() -> None:
    st.set_page_config(layout="wide")  # diagram dan penjelasan berdampingan
    graph = webui.structure_graph()
    n_agents = len(graph_structure(graph)[0]) - 2
    st.subheader("Alur sistem multi-agen", anchor=False)
    st.caption(
        f"Satu graph LangGraph dengan {n_agents} agen: menerima pesan, menyiapkan data, memprediksi, "
        "menentukan kategori, menilai keyakinan, dan menyusun laporan, dengan 3 loop umpan balik."
    )
    mode = st.segmented_control(
        "Tampilan", MODES, default=MODES[0], key="flow_mode", required=True,
        label_visibility="collapsed",
    )
    if mode == MODES[1]:
        render_steps()
    else:
        render_full(graph)
    render_fit(graph)


main()
