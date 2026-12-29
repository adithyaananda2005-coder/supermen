"""Diagram alur agen Supermen dalam bahasa DOT (dirender st.graphviz_chart).

Node dan edge DIAMBIL dari objek graph asli (compiled.get_graph().nodes / edges),
bukan digambar manual, sehingga diagram selalu sesuai kode. File ini hanya
menambahkan warna per peran agen, label edge bersyarat, dan teks penjelasan.

Dua lapis: graph "supermen_chat" (chat_graph.py), dan di dalam kotak
run_supermen graph "supermen" 6 node (graph.py).
"""
from __future__ import annotations

from dataclasses import dataclass

START, END = "__start__", "__end__"
SUBGRAPH_NODE = "run_supermen"  # node supermen_chat yang menjalankan graph supermen
CHAT, SUP = "chat", "sup"       # awalan id node DOT per lapis


@dataclass(frozen=True)
class Role:
    name: str
    short: str
    fill: str
    border: str
    text: str


ROLES = {
    "percakapan": Role("Agen Percakapan", "LLM Groq", "#E3F1EF", "#0F6E6A", "#12333A"),
    "penjaga": Role("Agen Penjaga Cakupan", "tanpa LLM", "#ECEEEF", "#5F6B73", "#2B3439"),
    "validasi": Role("Agen Validasi", "aturan + imputasi", "#E8EEF5", "#3D6890", "#1C3247"),
    "prediksi": Role("Agen Prediksi", "Random Forest", "#0F6E6A", "#0A4744", "#FFFFFF"),
    "keputusan": Role("Agen Keputusan", "ambang + rekomendasi", "#FBF1D6", "#9A6B00", "#3D2C00"),
    "pelapor": Role("Agen Pelapor", "LangChain PromptTemplate", "#EFEBE3", "#6B5E4B", "#2E271D"),
}

# Satu node satu tugas. Field State yang dibaca/ditulis sesuai kode node.
NODE_INFO: dict[str, dict] = {
    # Lapis 1: supermen_chat (Adithya)
    "chat_intake": dict(
        role="percakapan", layer=CHAT,
        task="Membaca pesan, menentukan jenis dan topiknya, serta mengekstrak atribut pasien dengan LLM (structured output).",
        reads=["messages", "collected_input", "missing_asked"],
        writes=["message_kind", "question_topic", "collected_input"]),
    "general_answer": dict(
        role="percakapan", layer=CHAT,
        task="Menjawab pertanyaan tentang Supermen dengan LLM, hanya dari fakta sistem.",
        reads=["messages", "collected_input"], writes=["messages"]),
    "out_of_scope": dict(
        role="penjaga", layer=CHAT,
        task="Menolak pertanyaan di luar cakupan (pengetahuan umum, diet, obat) dengan teks tetap, tanpa LLM.",
        reads=["message_kind", "question_topic"], writes=["messages"]),
    "ask_missing": dict(
        role="percakapan", layer=CHAT,
        task="Menanyakan atribut yang belum ada; sisa 1-2 atribut boleh diimputasi.",
        reads=["collected_input", "missing_asked"], writes=["messages", "missing_asked"]),
    "run_supermen": dict(
        role="percakapan", layer=CHAT,
        task="Menjalankan graph supermen (loop, node asli) sebagai sub-graph dan menyalin hasilnya.",
        reads=["collected_input", "patient_count"],
        writes=["patient_id", "is_valid", "validation_notes", "imputed_fields", "probability_rf",
                "risk_category", "recommendation", "report", "supermen_path"]),
    "chat_response": dict(
        role="percakapan", layer=CHAT,
        task="Menyusun balasan ramah; angka dan kategori disisipkan kode dari State, bukan LLM.",
        reads=["risk_category", "probability_rf", "recommendation", "validation_notes",
               "imputed_fields", "report", "patient_id"],
        writes=["messages", "collected_input", "missing_asked", "patient_count"]),
    # Lapis 2: supermen
    "intake": dict(
        role="validasi", layer=SUP,
        task="Memeriksa kelengkapan dan rentang nilai 11 atribut (Devina).",
        reads=["raw_input"],
        writes=["is_valid", "validation_notes", "imputed_fields", "probability_rf", "risk_category"]),
    "cleaning": dict(
        role="validasi", layer=SUP,
        task="Mengisi atribut kosong dengan median data latih dan menyiapkan fitur (Niken).",
        reads=["is_valid", "raw_input"], writes=["cleaned_input", "imputed_fields"]),
    "classification": dict(
        role="prediksi", layer=SUP,
        task="Menghitung probabilitas kematian dengan model Random Forest (Niken).",
        reads=["is_valid", "cleaned_input"], writes=["probability_rf"]),
    "triage": dict(
        role="keputusan", layer=SUP,
        task="Mengubah probabilitas menjadi kategori: < 30% LOW, > 60% HIGH, sisanya UNCERTAIN (Adithya).",
        reads=["risk_category", "probability_rf"], writes=["risk_category"]),
    "recommendation": dict(
        role="keputusan", layer=SUP,
        task="Memilih rekomendasi tindak lanjut sesuai kategori risiko (Devina).",
        reads=["risk_category"], writes=["recommendation"]),
    "report": dict(
        role="pelapor", layer=SUP,
        task="Menyusun laporan lengkap dengan PromptTemplate LangChain (Devina).",
        reads=["patient_id", "is_valid", "validation_notes", "imputed_fields", "probability_rf",
               "risk_category", "recommendation"],
        writes=["report"]),
}

# Keterangan edge bersyarat (sumber, tujuan) -> label.
EDGE_LABELS = {
    ("chat_intake", "general_answer"): "tentang sistem",
    ("chat_intake", "out_of_scope"): "di luar cakupan",
    ("chat_intake", "ask_missing"): "data kurang",
    ("chat_intake", SUBGRAPH_NODE): "data cukup",
    ("intake", "cleaning"): "valid",
    ("intake", "recommendation"): "tidak valid",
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


def node_id(layer: str, name: str) -> str:
    return f"{layer}_{name}"


def path_edges(path: list[str], sup_names: set[str], chat_edges) -> set[tuple[str, str]]:
    """Edge DOT yang benar-benar dilalui, mengikuti URUTAN jalur.

    path: urutan node seperti dijalankan, misalnya
    [chat_intake, run_supermen, intake, cleaning, ..., report, chat_response].
    Node graph supermen ditulis setelah run_supermen. chat_intake berikutnya
    menandai pesan baru (mulai lagi dari __start__).
    """
    to_end = {src for src, dst, _ in chat_edges if dst == END}
    edges: set[tuple[str, str]] = set()
    prev: str | None = None
    prev_name: str | None = None

    def link(target: str) -> None:
        nonlocal prev
        if prev is not None:
            edges.add((prev, target))
        prev = target

    for name in path:
        if name in sup_names:
            link(node_id(SUP, name))
        else:
            if prev is not None and prev.startswith(f"{SUP}_"):
                link(node_id(SUP, END))  # sub-graph selesai
            if prev is None or name == "chat_intake":
                if prev_name in to_end:
                    link(node_id(CHAT, END))  # pesan sebelumnya selesai
                prev = None
                link(node_id(CHAT, START))
            link(node_id(SUP, START) if name == SUBGRAPH_NODE else node_id(CHAT, name))
        prev_name = name
    if prev_name in to_end:
        link(node_id(CHAT, END))
    return edges


def _label(name: str, role: Role, faded: bool, compact: bool) -> str:
    color = FADED.text if faded else role.text
    caption = f"{role.name} · {role.short}" if not compact else role.name
    sub = "#B5AFA4" if faded else ("#D7EFEC" if role.text == "#FFFFFF" else "#5B6870")
    return (
        f'<<font face="{FONT}" color="{color}" point-size="13"><b>{name}</b></font>'
        f'<br/><font face="{FONT}" color="{sub}" point-size="9">{caption}</font>>'
    )


def build_dot(
    chat_compiled,
    supermen_compiled,
    *,
    highlight: list[str] | None = None,
    active: str | None = None,
    compact: bool = False,
) -> str:
    """DOT dua lapis.

    highlight: urutan node (kedua lapis) yang benar-benar dilewati; node dan edge
        lain samar. Node graph supermen ditulis setelah run_supermen.
    active: satu node yang disorot kuat (mode langkah demi langkah).
    compact: diagram kecil untuk expander di halaman Konsultasi.
    """
    chat_nodes, chat_edges = graph_structure(chat_compiled)
    sup_nodes, sup_edges = graph_structure(supermen_compiled)
    if SUBGRAPH_NODE not in chat_nodes:
        raise ValueError(f"graph supermen_chat tidak memiliki node {SUBGRAPH_NODE}")

    focus = set(highlight or []) | ({active} if active else set())
    use_focus = bool(focus)
    sup_names = {n for n in sup_nodes if n not in (START, END)}
    on_edges = path_edges(list(highlight or []), sup_names, chat_edges) if use_focus else set()
    touched = {node for edge in on_edges for node in edge}

    def is_on(layer: str, name: str) -> bool:
        if not use_focus:
            return True
        if name in (START, END):
            return node_id(layer, name) in touched
        return name in focus

    def edge_on(src_id: str, dst_id: str) -> bool:
        return not use_focus or (src_id, dst_id) in on_edges

    lines = [
        "digraph supermen {",
        f'  graph [rankdir=TB, bgcolor="transparent", compound=true, '
        f'nodesep={0.3 if compact else 0.5}, ranksep={0.3 if compact else 0.55}, '
        f'fontname="{FONT}", pad=0.2];',
        f'  node [shape=box, style="rounded,filled", fontname="{FONT}", margin="0.18,0.08", penwidth=1.4];',
        f'  edge [fontname="{FONT}", fontsize=10, color="{EDGE}", fontcolor="#5B6870", arrowsize=0.7];',
    ]

    def emit_node(layer: str, name: str, indent: str) -> None:
        nid = node_id(layer, name)
        on = is_on(layer, name)
        if name in (START, END):
            text = "mulai" if name == START else "selesai"
            color = "#5B6870" if on else FADED.border
            lines.append(
                f'{indent}{nid} [label="{text}", shape=oval, style="filled", fillcolor="#FFFFFF", '
                f'color="{color}", fontcolor="{color}", fontsize=10, width=0.6, height=0.3, margin="0.06,0.02"];'
            )
            return
        role = ROLES[NODE_INFO[name]["role"]]
        faded = not on
        fill, border = (FADED.fill, FADED.border) if faded else (role.fill, role.border)
        pen = 1.4
        if NODE_INFO[name]["role"] == "prediksi" and not faded:
            pen = 3.0  # agen dengan model AI ditonjolkan
        if active == name:
            pen = 4.0
            border = "#C5352B" if NODE_INFO[name]["role"] == "prediksi" else "#0A4744"
        lines.append(
            f'{indent}{nid} [label={_label(name, role, faded, compact)}, fillcolor="{fill}", '
            f'color="{border}", penwidth={pen}];'
        )

    def emit_edge(src: str, dst: str, label: str | None, conditional: bool, on: bool, extra: str = "") -> None:
        attrs = []
        if label:
            attrs.append(f'label=" {label} "')
        if conditional:
            attrs.append('style="dashed"')
        if use_focus:
            attrs.append(f'color="{EDGE_ON if on else EDGE_OFF}"')
            attrs.append(f'fontcolor="{"#0F6E6A" if on else "#C9C3B6"}"')
            if on:
                attrs.append("penwidth=2.2")
        if extra:
            attrs.append(extra)
        lines.append(f"  {src} -> {dst} [{', '.join(attrs)}];")

    # Lapis 1: node supermen_chat, kecuali run_supermen yang digambar sebagai kotak.
    for name in chat_nodes:
        if name != SUBGRAPH_NODE:
            emit_node(CHAT, name, "  ")

    # Lapis 2: graph supermen di dalam kotak run_supermen.
    box_on = is_on(CHAT, SUBGRAPH_NODE)
    lines += [
        f"  subgraph cluster_{SUBGRAPH_NODE} {{",
        f'    label=<<font face="{FONT}" point-size="11"><b>{SUBGRAPH_NODE} · graph supermen '
        f'({len(sup_nodes) - 2} node)</b></font>>;',
        '    labeljust="l"; style="rounded,dashed"; penwidth=1.4;',
        f'    color="{"#0F6E6A" if box_on else FADED.border}"; '
        f'fontcolor="{"#12333A" if box_on else FADED.text}"; bgcolor="#FFFFFF";',
    ]
    for name in sup_nodes:
        emit_node(SUP, name, "    ")
    lines.append("  }")

    sub_start, sub_end = node_id(SUP, START), node_id(SUP, END)
    for src, dst, conditional in chat_edges:
        a = sub_end if src == SUBGRAPH_NODE else node_id(CHAT, src)
        b = sub_start if dst == SUBGRAPH_NODE else node_id(CHAT, dst)
        emit_edge(a, b, EDGE_LABELS.get((src, dst)), conditional, edge_on(a, b))
    for src, dst, conditional in sup_edges:
        a, b = node_id(SUP, src), node_id(SUP, dst)
        emit_edge(a, b, EDGE_LABELS.get((src, dst)), conditional, edge_on(a, b))

    lines.append("}")
    return "\n".join(lines)


def node_rows(chat_compiled, supermen_compiled) -> list[dict]:
    """Baris tabel penjelasan node, urut sesuai graph asli."""
    rows = []
    for compiled, graph_name in ((chat_compiled, "supermen_chat"), (supermen_compiled, "supermen")):
        nodes, _ = graph_structure(compiled)
        for name in nodes:
            if name in (START, END):
                continue
            info = NODE_INFO[name]
            role = ROLES[info["role"]]
            rows.append({
                "Node": name,
                "Graph": graph_name,
                "Agen": role.name,
                "Tugas": info["task"],
                "Membaca": ", ".join(info["reads"]),
                "Menulis": ", ".join(info["writes"]),
            })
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
    return f'<div class="sm-legend">{"".join(items)}</div>'
