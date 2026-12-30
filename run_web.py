"""Jalankan web Supermen tanpa Streamlit: python run_web.py [--port 8000] [--host 127.0.0.1]

Buka http://127.0.0.1:8000. Browser hanya memuat file dari server ini; Groq (jika
GROQ_API_KEY ada di .env) hanya dipanggil oleh server untuk membaca kalimat pengguna.
"""
import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Web Supermen (FastAPI + HTML/CSS/JS).")
    parser.add_argument("--host", default="127.0.0.1", help="alamat server (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="port server (default 8000)")
    args = parser.parse_args()
    uvicorn.run("web.server:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
