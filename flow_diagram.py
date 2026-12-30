"""Diagram alur 6 agen Supermen dalam bahasa DOT (dirender st.graphviz_chart).

Node dan edge DIAMBIL dari objek graph asli (compiled.get_graph().nodes / edges),
bukan digambar manual, sehingga diagram selalu sesuai kode. File ini hanya
menambahkan warna per agen, label edge, dan teks penjelasan.

Fase 8: satu graph (agents/graph.py) dengan 6 agen dan 3 loop:
  penerima -> penerima  (perbaikan data), evaluasi -> triase (uji ulang simulasi),
  laporan -> laporan    (revisi laporan).
Edge loop digambar oranye putus-putus dengan labelnya.
"""
from __future__ import annotations

from dataclasses import dataclass

from agent_messages import AGENTS
from schema import MAX_REPAIR_ROUNDS, MAX_REVIEW_ROUNDS, MAX_SIM_ROUNDS

START, END = "__start__", "__end__"


@dataclass(frozen=True)
class Role:
    name: str
    short: str
    fill: str
    border: str
    text: str


# Satu warna per agen.
ROLES = {
    "penerima": Role("Agen Penerima", "chat LLM + validasi", "#E3F1EF", "#0F6E6A", "#12333A"),
    "data": Role("Agen Data", "imputasi", "#E8EEF5", "#3D6890", "#1C3247"),
    "prediksi": Role("Agen Prediksi", "Random Forest", "#0F6E6A", "#0A4744", "#FFFFFF"),
    "triase": Role("Agen Triase", "ambang 30% / 60%", "#FBF1D6", "#9A6B00", "#3D2C00"),
    "evaluasi": Role("Agen Evaluasi", "keyakinan + simulasi", "#ECE8F6", "#6A5A9E", "#2C2346"),
    "laporan": Role("Agen Laporan", "rekomendasi + laporan", "#EFEBE3", "#6B5E4B", "#2E271D"),
}

LOOP_COLOR = "#D9822B"
# Edge loop -> label.
BACK_EDGES = {
    ("penerima", "penerima"): "perbaikan data",
    ("evaluasi", "triase"): "uji ulang simulasi",
    ("laporan", "laporan"): "revisi laporan",
}
LOOP_OF = {
    "penerima": f"perbaikan data (maks {MAX_REPAIR_ROUNDS}x)",
    "triase": f"uji ulang simulasi (maks {MAX_SIM_ROUNDS}x)",
    "evaluasi": f"uji ulang simulasi (maks {MAX_SIM_ROUNDS}x)",
    "laporan": f"revisi laporan (maks {MAX_REVIEW_ROUNDS}x, lalu laporan aman)",
}

# Field State yang dibaca/ditulis setiap agen (gabungan fungsi lama yang dipanggilnya).
NODE_INFO: dict[str, dict] = {
    "penerima": dict(
        reads=["messages", "collected_input", "missing_asked", "raw_input", "repair_hints", "repair_attempts"],
        writes=["message_kind", "question_topic", "collected_input", "missing_asked", "patient_id",
                "raw_input", "is_valid", "validation_notes", "imputed_fields", "repair_hints", "probability_rf",
                "risk_category", "repair_log", "repair_attempts", "iteration_count", "messages"]),
    "data": dict(reads=["is_valid", "raw_input"], writes=["cleaned_input", "imputed_fields"]),
    "prediksi": dict(reads=["is_valid", "cleaned_input"], writes=["probability_rf"]),
    "triase": dict(
        reads=["probability_rf", "risk_category", "simulation_results", "simulation_round", "decision_history"],
        writes=["risk_category", "decision_history"]),
    "evaluasi": dict(
        reads=["probability_rf", "cleaned_input", "imputed_fields", "simulation_results", "simulation_round"],
        writes=["evaluation", "confidence", "simulation_results", "simulation_round", "iteration_count"]),
    "laporan": dict(
        reads=["risk_category", "confidence", "probability_rf", "validation_notes", "repair_log",
               "review_notes", "decision_history"],
        writes=["recommendation", "report", "review_passed", "review_notes", "review_round",
                "final_status", "iteration_count", "messages", "collected_input", "missing_asked",
                "patient_count"]),
}

# Fungsi lama -> (pemilik, keterangan singkat). Untuk tabel "agen baru -> fungsi lama".
FUNCTION_INFO: dict[str, tuple[str, str]] = {
    "chat_intake": ("Adithya", "membaca pesan dan mengekstrak atribut (LLM, structured output)"),
    "general_answer": ("Adithya", "menjawab pertanyaan tentang sistem dari fakta Supermen"),
    "out_of_scope": ("Adithya", "menolak pertanyaan di luar cakupan (teks tetap, tanpa LLM)"),
    "ask_missing": ("Adithya", "menanyakan atribut yang belum ada"),
    "intake": ("Devina", "validasi kelengkapan dan rentang 11 atribut"),
    "repair": ("Devina", "memperbaiki satuan yang jelas salah (EF pecahan, kreatinin umol/L)"),
    "cleaning": ("Niken", "imputasi median data latih dan penyiapan fitur"),
    "classification": ("Niken", "probabilitas DEATH_EVENT dengan Random Forest"),
    "triage": ("Adithya", "kategori dari ambang 30% dan 60%, menimbang hasil simulasi"),
    "evaluator": ("Niken", "menilai keyakinan: jarak ke ambang, suara pohon, hasil simulasi"),
    "simulation": ("Niken", "uji ketahanan prediksi dengan gangguan kecil pada nilai pasien"),
    "recommendation": ("Devina", "rekomendasi tindak lanjut sesuai kategori dan keyakinan"),
    "report": ("Devina", "laporan dengan PromptTemplate LangChain; revisi jika ditolak"),
    "reviewer": ("Devina", "mencocokkan laporan dengan State; gagal berarti revisi"),
    "safe_report": ("Devina", "laporan aman dari State setelah batas revisi"),
    "chat_response": ("Adithya", "balasan ke pengguna; angka disisipkan kode dari State"),
}

# Pemilik per agen (ditampilkan di tabel dan diagram).
OWNERS = {
    "penerima": "Devina + Adithya (bagian chat)",
    "data": "Niken",
    "prediksi": "Niken",
    "triase": "Adithya",
    "evaluasi": "Niken",
    "laporan": "Devina (+ Adithya: chat_response)",
}

# Keterangan edge (sumber, tujuan) -> label.
EDGE_LABELS = {
    ("penerima", "data"): "data valid",
    ("penerima", "laporan"): "tidak valid (REVIEW)",
    ("penerima", END): "bukan data pasien / data kurang",
    ("evaluasi", "laporan"): "yakin",
    ("laporan", END): "lolos / laporan aman",
    **BACK_EDGES,
}

FADED = Role("", "", "#F4F2EE", "#DCD7CC", "#B5AFA4")
EDGE = "#7A8A90"
EDGE_ON = "#0F6E6A"
EDGE_OFF = "#DCD7CC"
FONT = "Helvetica"


def graph_structure(compiled) -> tuple[list[str], list[tuple[str, str, bool]]]:
    """Node dan edge (sumber, tujuan, bersyarat) dari graph LangGraph yang sudah di-compile."""
    drawable = compiled.get_graph()
    nodes = list(drawable.nodes)
    edges = [(e.source, e.target, bool(e.conditional)) for e in drawable.edges]
    return nodes, edges


def path_edges(path: list[str]) -> set[tuple[str, str]]:
    """Edge yang benar-benar dilalui, mengikuti URUTAN jalur agen (mulai -> ... -> selesai)."""
    edges: set[tuple[str, str]] = set()
    if not path:
        return edges
    previous = START
    for name in path:
        edges.add((previous, name))
        previous = name
    edges.add((previous, END))
    return edges


def _label(name: str, role: Role, faded: bool, compact: bool) -> str:
    color = FADED.text if faded else role.text
    caption = role.short if not compact else ""
    sub = "#B5AFA4" if faded else ("#D7EFEC" if role.text == "#FFFFFF" else "#5B6870")
    functions = ", ".join(f for f in AGENTS[name]["functions"])
    lines = [f'<font face="{FONT}" color="{color}" point-size="13"><b>{role.name}</b></font>',
             f'<font face="{FONT}" color="{sub}" point-size="9">{name}{" · " + caption if caption else ""}</font>']
    if not compact:
        lines.append(f'<font face="{FONT}" color="{sub}" point-size="8">{functions}</font>')
    return "<" + "<br/>".join(lines) + ">"


def build_dot(
    compiled,
    *,
    highlight: list[str] | None = None,
    active: str | None = None,
    compact: bool = False,
) -> str:
    """DOT graph 6 agen.

    highlight: urutan agen yang benar-benar dilewati; agen dan edge lain samar.
    active: satu agen yang disorot kuat (mode langkah demi langkah).
    compact: diagram kecil untuk expander di halaman Konsultasi.
    """
    nodes, edges = graph_structure(compiled)
    focus = set(highlight or []) | ({active} if active else set())
    use_focus = bool(focus)
    on_edges = path_edges(list(highlight or [])) if use_focus else set()
    touched = {node for edge in on_edges for node in edge}

    def is_on(name: str) -> bool:
        if not use_focus:
            return True
        if name in (START, END):
            return name in touched
        return name in focus

    lines = [
        "digraph supermen {",
        f'  graph [rankdir=TB, bgcolor="transparent", nodesep={0.3 if compact else 0.6}, '
        f'ranksep={0.3 if compact else 0.5}, fontname="{FONT}", pad=0.2];',
        f'  node [shape=box, style="rounded,filled", fontname="{FONT}", margin="0.2,0.08", penwidth=1.4];',
        f'  edge [fontname="{FONT}", fontsize=10, color="{EDGE}", fontcolor="#5B6870", arrowsize=0.7];',
    ]
    for name in nodes:
        on = is_on(name)
        if name in (START, END):
            text = "mulai" if name == START else "selesai"
            color = "#5B6870" if on else FADED.border
            lines.append(
                f'  {name} [label="{text}", shape=oval, style="filled", fillcolor="#FFFFFF", '
                f'color="{color}", fontcolor="{color}", fontsize=10, width=0.6, height=0.3, margin="0.06,0.02"];'
            )
            continue
        role = ROLES[name]
        faded = not on
        fill, border = (FADED.fill, FADED.border) if faded else (role.fill, role.border)
        pen = 3.0 if name == "prediksi" and not faded else 1.4   # agen dengan model AI ditonjolkan
        if active == name:
            pen = 4.0
            border = "#C5352B" if name == "prediksi" else "#0A4744"
        lines.append(f'  {name} [label={_label(name, role, faded, compact)}, fillcolor="{fill}", '
                     f'color="{border}", penwidth={pen}];')

    for src, dst, conditional in edges:
        on = not use_focus or (src, dst) in on_edges
        back = (src, dst) in BACK_EDGES
        attrs = []
        label = EDGE_LABELS.get((src, dst))
        if label and not compact:
            attrs.append(f'label=" {label} "')
        elif back:
            attrs.append(f'label=" {label} "')
        if conditional or back:
            attrs.append('style="dashed"')
        if back:
            faded = use_focus and not on
            attrs += [f'color="{EDGE_OFF if faded else LOOP_COLOR}"',
                      f'fontcolor="{"#C9C3B6" if faded else "#B35F12"}"',
                      f"penwidth={2.6 if use_focus and on else 1.8}"]
            if src != dst:
                attrs.append("constraint=false")  # alur maju tetap lurus
        elif use_focus:
            attrs.append(f'color="{EDGE_ON if on else EDGE_OFF}"')
            attrs.append(f'fontcolor="{"#0F6E6A" if on else "#C9C3B6"}"')
            if on:
                attrs.append("penwidth=2.2")
        lines.append(f"  {src} -> {dst} [{', '.join(attrs)}];")
    lines.append("}")
    return "\n".join(lines)


def node_rows(compiled) -> list[dict]:
    """Baris tabel tugas agen, urut sesuai graph asli."""
    rows = []
    nodes, _ = graph_structure(compiled)
    for name in nodes:
        if name in (START, END):
            continue
        info = NODE_INFO[name]
        rows.append({
            "Agen": ROLES[name].name,
            "Node": name,
            "Tugas": AGENTS[name]["task"],
            "Fungsi lama": ", ".join(AGENTS[name]["functions"]),
            "Membaca": ", ".join(info["reads"]),
            "Menulis": ", ".join(info["writes"]),
            "Loop": LOOP_OF.get(name, "—"),   # "-" saja dibaca markdown sebagai butir daftar
            "Pemilik": OWNERS[name],
        })
    return rows


def function_rows() -> list[dict]:
    """Tabel "agen baru -> fungsi lama": setiap fungsi node lama, agen pemanggilnya, pemiliknya."""
    rows = []
    for name, agent in AGENTS.items():
        for function in agent["functions"]:
            owner, note = FUNCTION_INFO[function]
            rows.append({"Agen baru": ROLES[name].name, "Fungsi lama": function,
                         "Pemilik fungsi": owner, "Keterangan": note})
    return rows


def legend_html() -> str:
    items = []
    for role in ROLES.values():
        items.append(
            f'<span class="sm-legend-item"><i style="background:{role.fill};border-color:{role.border}"></i>'
            f"<b>{role.name}</b> <span>{role.short}</span></span>"
        )
    items.append(
        '<span class="sm-legend-item"><i class="sm-legend-dash"></i><span>edge bersyarat</span></span>'
    )
    items.append(
        f'<span class="sm-legend-item"><i class="sm-legend-dash" style="border-top-color:{LOOP_COLOR}"></i>'
        "<span>loop umpan balik</span></span>"
    )
    return f'<div class="sm-legend notranslate" translate="no">{"".join(items)}</div>'
