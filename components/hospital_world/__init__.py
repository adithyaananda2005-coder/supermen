"""Komponen dunia simulasi rumah sakit (Streamlit Custom Components v2, inline).

HTML, CSS, dan JS dibaca dari file di folder ini lalu dikirim sebagai string
inline (tanpa build, tanpa CDN, tanpa iframe). Komponen hanya memutar timeline
yang disusun world_trace.py dari jejak eksekusi graph asli.
"""
from pathlib import Path
from typing import Any

import streamlit as st

_DIR = Path(__file__).resolve().parent
HTML = (_DIR / "world.html").read_text(encoding="utf-8")
CSS = (_DIR / "world.css").read_text(encoding="utf-8")
JS = (_DIR / "world.js").read_text(encoding="utf-8")

# Didaftarkan sekali saat modul diimpor (lihat panduan CCv2).
_WORLD = st.components.v2.component("supermen_hospital_world", html=HTML, css=CSS, js=JS)


def render_world(payload: dict[str, Any], *, key: str = "hospital_world"):
    """Tampilkan dunia simulasi untuk payload dari world_trace (mode single/population)."""
    return _WORLD(key=key, data=payload, height="content")
