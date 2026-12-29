"""Bagian tampilan yang dipakai bersama halaman Konsultasi dan Alur Sistem."""
from pathlib import Path

import streamlit as st

import chat_graph
import flow_diagram

BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "assets" / "logo.svg"
LOGO_SVG = LOGO_PATH.read_text(encoding="utf-8")

PAGE_TITLE = "Supermen · Prioritisasi Risiko Gagal Jantung"
BRAND = "Supermen"
TAGLINE = "Prioritisasi risiko pasien gagal jantung · simulasi akademik, bukan alat diagnosis"

CSS = """
<style>
/* Elemen bawaan Streamlit yang tidak perlu dilihat pengguna. */
[data-testid="stMainMenu"], [data-testid="stAppDeployButton"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"], footer { display: none !important; }
/* Menu atas berlatar solid: konten yang digulir tidak tembus ke belakang menu. */
[data-testid="stHeader"] { background: #FBFAF7; border-bottom: 1px solid #ECE8DF; }

/* Header */
.sm-header { display: flex; align-items: center; gap: 0.9rem; margin: 0.25rem 0 1.5rem; }
.sm-header svg { width: 46px; height: 46px; flex: none; }
.sm-brand { font-size: 1.55rem; font-weight: 700; line-height: 1.2; color: #12333A; }
.sm-tagline { font-size: 0.9rem; color: #5B6870; line-height: 1.4; }

/* Sambutan dan kartu contoh */
.sm-welcome h3 { font-size: 1.15rem; margin: 0 0 0.35rem; padding: 0; }
.sm-welcome p { color: #44535B; margin: 0 0 1rem; }
[class*="st-key-starter_"] button {
    min-height: 118px; height: 100%; padding: 0.95rem 1rem;
    justify-content: flex-start; align-items: flex-start; text-align: left;
    background: #FFFFFF; border: 1px solid #E3DFD5; border-radius: 12px;
    flex-direction: column; gap: 0.45rem;
}
[class*="st-key-starter_"] button:hover { border-color: #0F6E6A; background: #F5FAF9; }
[class*="st-key-starter_"] button div, [class*="st-key-starter_"] button p {
    white-space: normal; text-align: left; line-height: 1.45; width: 100%;
}
[class*="st-key-starter_"] button p { color: #5B6870; font-size: 0.86rem; }
[class*="st-key-starter_"] button strong {
    display: block; color: #12333A; font-size: 0.95rem; font-weight: 600; margin: 0.55rem 0 0.2rem;
}
[class*="st-key-starter_"] button > div { width: 100%; justify-content: flex-start; }
[class*="st-key-starter_"] button > div > span { width: 100%; }
[class*="st-key-starter_"] button span[role="img"] {
    display: block !important; width: fit-content; color: #0F6E6A; font-size: 1.5rem;
}

/* Gelembung chat */
[data-testid="stChatMessage"] { background: transparent; padding: 0.35rem 0; gap: 0.75rem; }
[data-testid="stChatMessage"]:has([class*="st-key-umsg_"]) { flex-direction: row-reverse; }
[data-testid="stChatMessage"]:has([class*="st-key-umsg_"]) [data-testid="stChatMessageContent"] {
    display: flex; flex-direction: column; align-items: flex-end;
}
[class*="st-key-umsg_"] { width: fit-content !important; max-width: 82%; align-self: flex-end; }
[class*="st-key-umsg_"] [data-testid="stMarkdownContainer"] {
    background: #0F6E6A; padding: 0.6rem 1rem; border-radius: 16px 16px 4px 16px;
}
[class*="st-key-umsg_"] p { color: #FFFFFF; margin: 0; }
[data-testid="stChatMessageAvatarCustom"] { background: #E7E4DC; color: #12333A; }
[data-testid="stChatMessageAvatarImage"] img { border-radius: 10px; }

/* Kartu hasil */
.sm-card-head { display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; flex-wrap: wrap; }
.sm-pill {
    display: inline-flex; align-items: center; gap: 0.45rem; padding: 0.25rem 0.75rem;
    border-radius: 999px; font-weight: 600; font-size: 0.85rem;
}
.sm-pill i { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.sm-card-kicker { font-size: 0.8rem; color: #6B777E; letter-spacing: 0.02em; }
.sm-bar { margin: 0.1rem 0 0.4rem; }
.sm-track { position: relative; height: 10px; background: #ECE9E1; border-radius: 999px; }
.sm-fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 999px; }
.sm-tick { position: absolute; top: -4px; width: 2px; height: 18px; background: #6B777E; border-radius: 1px; transform: translateX(-1px); }
.sm-scale { position: relative; height: 1.1rem; margin-top: 0.35rem; font-size: 0.75rem; color: #6B777E; }
.sm-scale span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
.sm-scale span:first-child { transform: none; }
.sm-scale span:last-child { transform: translateX(-100%); }
.sm-zones { display: flex; font-size: 0.72rem; color: #8A949A; margin-top: 0.1rem; }
.sm-zones span { text-align: center; }
.sm-meta { display: grid; grid-template-columns: auto 1fr; gap: 0.3rem 1rem; font-size: 0.86rem; margin-top: 0.2rem; }
.sm-meta dt { color: #6B777E; }
.sm-meta dd { margin: 0; color: #1D2A33; }

/* Jalur agen */
.sm-path { display: flex; flex-wrap: wrap; align-items: center; gap: 0.3rem; font-size: 0.74rem; color: #8A949A; margin-top: 0.2rem; }
.sm-path .sm-step { background: #F1EFE9; border: 1px solid #E8E4DA; border-radius: 6px; padding: 0.05rem 0.45rem; font-family: 'JetBrains Mono', monospace; color: #6B777E; }

/* Panel data pasien */
.sm-rows { display: flex; flex-direction: column; gap: 0.15rem; }
.sm-row { display: flex; align-items: center; gap: 0.55rem; padding: 0.32rem 0; border-bottom: 1px solid #EAE6DC; font-size: 0.88rem; }
.sm-row:last-child { border-bottom: none; }
.sm-check { width: 18px; height: 18px; border-radius: 50%; flex: none; display: inline-flex; align-items: center; justify-content: center; }
.sm-row.filled .sm-check { background: #0F6E6A; }
.sm-row.empty .sm-check { border: 1.5px solid #C9C3B6; }
.sm-row .sm-label { flex: 1; color: #33434B; }
.sm-row .sm-value { font-weight: 600; color: #12333A; text-align: right; }
.sm-row.empty .sm-value { font-weight: 400; color: #9AA2A7; }
/* Navigasi atas */
[data-testid="stTopNavLink"] { font-weight: 500; }

/* Halaman Alur Sistem */
.sm-legend { display: flex; flex-wrap: wrap; gap: 0.5rem 1.1rem; font-size: 0.84rem; margin: 0.2rem 0 0.6rem; }
.sm-legend-item { display: inline-flex; align-items: center; gap: 0.4rem; color: #33434B; }
.sm-legend-item span { color: #6B777E; }
.sm-legend-item i { width: 14px; height: 14px; border-radius: 4px; border: 2px solid; display: inline-block; }
.sm-legend-item i.sm-legend-dash { width: 22px; height: 0; border: none; border-top: 2px dashed #7A8A90; border-radius: 0; }
.sm-step-head { font-size: 0.8rem; color: #6B777E; letter-spacing: 0.02em; }
.sm-step-title { font-size: 1.15rem; font-weight: 700; color: #12333A; margin: 0.1rem 0 0.3rem; }
.sm-step-role { display: inline-block; font-size: 0.78rem; font-weight: 600; padding: 0.1rem 0.55rem; border-radius: 999px; border: 1.5px solid; margin-bottom: 0.5rem; }
.sm-fields { font-size: 0.82rem; color: #5B6870; margin: 0.4rem 0 0.5rem; line-height: 1.7; }
.sm-fields code { font-size: 0.78rem; }
.sm-msg { font-size: 0.86rem; color: #1D2A33; background: #FAF9F6; border: 1px solid #E8E4DA; border-radius: 4px 12px 12px 12px; padding: 0.35rem 0.6rem; margin: 0.25rem 0 0.35rem; }
.sm-msg-who { font-size: 0.76rem; color: #5B6870; margin-bottom: 0.1rem; }
.sm-msg-kind { font-size: 0.68rem; border: 1px solid #C9C3B6; border-radius: 6px; padding: 0 0.35rem; margin-left: 0.25rem; }
.sm-msg-loop { font-size: 0.68rem; font-weight: 700; color: #9A5B13; background: #FBEBD6; border-radius: 6px; padding: 0 0.35rem; margin-left: 0.25rem; }
.sm-changed { font-size: 0.8rem; color: #33434B; margin: 0.2rem 0 0.2rem 1rem; padding: 0; }
.sm-changed code { font-size: 0.76rem; }
.sm-fit li { margin-bottom: 0.35rem; }
/* ---------- Konsultasi dua kolom: chat kiri (40%), rumah sakit jantung kanan (60%) ---------- */
/* Ruang atas dirapatkan agar chat dan denah muat satu layar 1366x768 tanpa menggulir halaman. */
[data-testid="stMainBlockContainer"]:has(.st-key-konsul_cols) { padding-top: 4.4rem; padding-bottom: 0.8rem; }
[data-testid="stMainBlockContainer"]:has(.st-key-konsul_cols) .sm-header { margin-bottom: 0.2rem; }
.st-key-konsul_chat {
  max-height: calc(100vh - 335px); min-height: 220px;
  overflow-y: auto; overscroll-behavior: contain; padding-right: 6px; scrollbar-width: thin;
}
.st-key-konsul_map { position: sticky; top: 3.75rem; }
/* Demo otomatis: ringkasan kumulatif ringkas di atas denah; header dan ringkasan pasien di chat. */
.st-key-demo_card { gap: 0.15rem; padding: 0.1rem 0.1rem 0.15rem; }
.st-key-demo_card [data-testid="stElementContainer"],
.st-key-demo_card [data-testid="stMarkdownContainer"],
.st-key-demo_card [data-testid="stCaptionContainer"] { margin: 0 !important; }
.st-key-demo_card p { font-size: 0.82rem; line-height: 1.3; margin: 0; }
.st-key-demo_card [data-testid="stCaptionContainer"] p { font-size: 0.74rem; }
/* Demo: setiap pasien diberi pemisah dan header "Pasien ke-N · kondisi · masalah". */
[class*="st-key-demo_done_"], .st-key-demo_header { border-top: 1px dashed #CFC8BA; padding-top: 0.45rem; }
[class*="st-key-demo_done_"] > div > [data-testid="stElementContainer"]:first-child p,
.st-key-demo_header p { font-size: 0.92rem; color: #12333A; }
.sm-mini-card { display: flex; align-items: center; gap: 0.6rem; flex-wrap: wrap; font-size: 0.86rem; color: #33434B; }
.sm-mini-card .sm-pill { font-size: 0.78rem; padding: 0.15rem 0.6rem; }
.sm-count { font-size: 0.84rem; color: #33434B; line-height: 1.25; min-width: 7.5rem; }
.sm-count b { color: #12333A; display: block; }
.sm-mini { height: 5px; border-radius: 3px; background: #E7E3DA; margin-top: 4px; overflow: hidden; }
.sm-mini i { display: block; height: 100%; background: #0F6E6A; border-radius: 3px; }
/* Layar sempit: kolom bertumpuk, chat di atas dan denah di bawah. */
@media (max-width: 1000px) {
  .st-key-konsul_cols [data-testid="stHorizontalBlock"] { flex-direction: column; flex-wrap: nowrap; }
  .st-key-konsul_cols [data-testid="stColumn"] { width: 100% !important; flex: 1 1 auto !important; min-width: 100% !important; }
  .st-key-konsul_chat { max-height: 62vh; }
  .st-key-konsul_map { position: static; }
}
</style>
"""


# Cegah terjemahan otomatis browser: nama "Supermen", label STUB, dan kategori
# HIGH/LOW/UNCERTAIN/REVIEW harus tampil apa adanya. Meta google notranslate hanya
# berlaku di <head>, jadi dipasang lewat st.html dengan JavaScript (fitur resmi
# Streamlit, unsafe_allow_javascript) bersama atribut translate="no" di <html>.
NOTRANSLATE_JS = """
<script>
(() => {
  const doc = window.document;
  doc.documentElement.setAttribute("translate", "no");
  doc.documentElement.classList.add("notranslate");
  if (!doc.querySelector('meta[name="google"][content="notranslate"]')) {
    const meta = doc.createElement("meta");
    meta.name = "google";
    meta.content = "notranslate";
    doc.head.appendChild(meta);
  }
})();
</script>
"""


def install_notranslate() -> None:
    st.html(NOTRANSLATE_JS, unsafe_allow_javascript=True)


def render_header() -> None:
    st.markdown(
        f'<div class="sm-header notranslate" translate="no">{LOGO_SVG}<div>'
        f'<div class="sm-brand">{BRAND}</div>'
        f'<div class="sm-tagline">{TAGLINE}</div></div></div>',
        unsafe_allow_html=True,
    )


@st.cache_resource
def structure_graphs():
    """Graph asli untuk membaca struktur diagram (tanpa LLM dan tanpa menjalankan pasien).

    Graph supermen versi loop (11 node, 3 loop): objek yang sama dengan yang dibaca
    LangSmith Studio (graph.graph), dibuat dengan build_graph(loops=True) seperti yang
    dipakai sub-graph chat (chat_graph.py) dan main.py.
    """
    from graph import graph as supermen_loop

    return chat_graph.build_chat_graph(), supermen_loop


def flow_chart(*, highlight=None, active=None, compact=False, alt: str) -> None:
    chat_g, sup_g = structure_graphs()
    dot = flow_diagram.build_dot(chat_g, sup_g, highlight=highlight, active=active, compact=compact)
    st.graphviz_chart(dot, width="stretch", alt=alt)
