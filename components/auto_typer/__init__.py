"""Pengetik demo otomatis (Streamlit Custom Components v2, inline, tanpa CDN).

Menggantikan kotak ketik selama demo otomatis: menampilkan pesan skrip yang diketik
per karakter, lalu mengirim trigger `sent` (step_id) ke Python. Kotak ini tidak bisa
diketik pengguna, jadi kotak ketik terkunci selama demo.
"""
from pathlib import Path
from typing import Any, Callable

import streamlit as st

_DIR = Path(__file__).resolve().parent
HTML = (_DIR / "typer.html").read_text(encoding="utf-8")
CSS = (_DIR / "typer.css").read_text(encoding="utf-8")
JS = (_DIR / "typer.js").read_text(encoding="utf-8")

_TYPER = st.components.v2.component("supermen_auto_typer", html=HTML, css=CSS, js=JS)


def render_typer(data: dict[str, Any], *, key: str, on_sent: Callable[[], None]):
    return _TYPER(key=key, data=data, on_sent_change=on_sent, height="content")
