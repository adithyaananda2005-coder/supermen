"""Halaman web Supermen (Streamlit): pintu masuk dan navigasi.

Jalankan: .\\.venv\\Scripts\\streamlit.exe run app.py
- Konsultasi (app_pages/konsultasi.py): chat dengan graph supermen_chat.
- Alur Sistem (app_pages/alur_sistem.py): diagram orkestrasi yang dibaca dari graph asli.
Tema ada di .streamlit/config.toml.
"""
import streamlit as st

import chat_graph  # noqa: F401  (memuat .env sebelum halaman berjalan)
import webui

st.set_page_config(
    page_title=webui.PAGE_TITLE,
    page_icon=str(webui.LOGO_PATH),
    layout="centered",
    initial_sidebar_state="auto",
)
st.html(webui.CSS)

page = st.navigation(
    [
        st.Page(
            "app_pages/konsultasi.py",
            title="Konsultasi",
            icon=":material/forum:",
            default=True,
            help="Kirim data pasien dalam bahasa sehari-hari dan lihat kategori risiko simulasinya.",
        ),
        st.Page(
            "app_pages/alur_sistem.py",
            title="Alur Sistem",
            icon=":material/account_tree:",
            help="Diagram agen LangGraph yang dibaca dari kode, tabel tugas tiap node, "
            "dan mode langkah demi langkah untuk presentasi.",
        ),
    ],
    position="top",
)
webui.render_header()
page.run()
