"""Halaman web Supermen (Streamlit): pintu masuk dan navigasi.

Jalankan: .\\.venv\\Scripts\\streamlit.exe run app.py
- Konsultasi (app_pages/konsultasi.py): chat dengan graph supermen_chat (kiri) dan denah rumah
  sakit jantung (kanan): pasien dari chat, pasien contoh, atau populasi data uji yang divalidasi
  terhadap DEATH_EVENT asli.
- Alur Sistem (app_pages/alur_sistem.py): diagram orkestrasi yang dibaca dari graph asli.
Tema ada di .streamlit/config.toml.
"""
import streamlit as st

import chat_graph  # noqa: F401  (memuat .env sebelum halaman berjalan)
import webui

# Konsultasi adalah halaman bawaan (url_path ""): chat dan denah berdampingan.
WIDE_PAGES = {"": "wide"}

st.set_page_config(
    page_title=webui.PAGE_TITLE,
    page_icon=str(webui.LOGO_PATH),
    initial_sidebar_state="auto",
)
st.html(webui.CSS)
webui.install_notranslate()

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
# Layout ditetapkan sekali per halaman (satu pesan per rerun, tidak berganti-ganti):
# Konsultasi lebar agar chat dan denah berdampingan.
st.set_page_config(layout=WIDE_PAGES.get(page.url_path, "centered"))
webui.render_header()
page.run()
