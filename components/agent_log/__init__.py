"""Pesan antaragen di kolom chat Konsultasi (Streamlit Custom Components v2, inline, tanpa CDN).

Setiap balasan Supermen menampilkan pesan antaragennya sebagai gelembung chat (avatar
petugas ruangan, nama ruangan pengirim, "-> penerima"). Balasan yang sedang diputar di
denah memunculkan gelembungnya satu per satu, sinkron dengan denah (event window
"supermen-hw" dari components/hospital_world). Klik satu gelembung mengirim
"supermen-hw-seek" sehingga denah melompat ke langkah itu. Jika `hold` diisi, komponen
memicu trigger `done` (nilai = hold) saat pasien di denah sampai di akhir perjalanan.
"""
from pathlib import Path
from typing import Any, Callable

import streamlit as st

_DIR = Path(__file__).resolve().parent
HTML = (_DIR / "log.html").read_text(encoding="utf-8")
CSS = (_DIR / "log.css").read_text(encoding="utf-8")
JS = (_DIR / "log.js").read_text(encoding="utf-8")

_LOG = st.components.v2.component("supermen_agent_log", html=HTML, css=CSS, js=JS)


def _ignore() -> None:
    return None


def render_agent_log(data: dict[str, Any], *, key: str, on_done: Callable[[], None] | None = None):
    """data: rows (dari world_trace.agent_log), map_key (turn_key denah atau None),
    open (terbuka atau terlipat), live (muncul bertahap mengikuti denah),
    hold (id balasan yang kartunya ditahan, atau None), end (detik akhir denah)."""
    return _LOG(key=key, data=data, height="content", on_done_change=on_done or _ignore)
