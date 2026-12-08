"""Runner Supermen: jalankan pasien dari awal sampai akhir dan cetak laporannya.

Tanpa argumen: P001 dan satu pasien tidak valid, memakai node asli.
--input FILE.json : satu pasien dari file JSON (patient_id + raw_input).
--demo            : graph dengan STUB (tests/stubs.py), untuk uji routing saja.
--diagram FILE    : simpan diagram Mermaid dari graph yang dijalankan.
--save FILE       : simpan seluruh keluaran terminal ke file (UTF-8).
"""
import argparse
import json
from pathlib import Path

from state import PatientState

# Pasien contoh sesuai PDF pembagian tugas (11 atribut, urutan schema.FEATURES).
P001: PatientState = {
    "patient_id": "P001",
    "raw_input": {
        "age": 65, "anaemia": 1, "creatinine_phosphokinase": 582, "diabetes": 0,
        "ejection_fraction": 20, "high_blood_pressure": 1, "platelets": 265000,
        "serum_creatinine": 1.9, "serum_sodium": 130, "sex": 1, "smoking": 0,
    },
}

# Tiga atribut kosong (> MAX_MISSING = 2), jadi harus berakhir REVIEW.
P_INVALID: PatientState = {
    "patient_id": "P002-INVALID",
    "raw_input": {
        "age": 70, "anaemia": None, "creatinine_phosphokinase": 120, "diabetes": 1,
        "ejection_fraction": "", "high_blood_pressure": 0, "platelets": None,
        "serum_creatinine": 1.2, "serum_sodium": 136, "sex": 0, "smoking": 0,
    },
}

DEFAULT_CASES = (P001, P_INVALID)


def run_case(graph, initial: PatientState) -> tuple[PatientState, list[str]]:
    """Stream perubahan State agar urutan node bisa diperiksa saat responsi."""
    final: PatientState = dict(initial)
    visited: list[str] = []
    for update in graph.stream(initial, stream_mode="updates"):
        for name, changes in update.items():
            visited.append(name)
            final.update(changes or {})
    return final, visited


def format_result(final: PatientState, visited: list[str]) -> str:
    probability = final.get("probability_rf")
    prob_text = "tidak dihitung" if probability is None else f"{probability:.4f}"
    return "\n".join([
        "=" * 60,
        f"Pasien       : {final.get('patient_id')}",
        "Jalur        : " + " -> ".join(visited),
        f"Kategori     : {final.get('risk_category')}",
        f"Probabilitas : {prob_text}",
        "Laporan:",
        str(final.get("report", "(report tidak dihasilkan)")),
    ])


def load_case(path: Path) -> PatientState:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Input JSON harus berupa object.")
    if not isinstance(payload.get("patient_id"), str):
        raise ValueError("Input harus memiliki patient_id berupa teks.")
    if not isinstance(payload.get("raw_input"), dict):
        raise ValueError("Input harus memiliki raw_input berupa object.")
    # Hanya input awal yang disalin, agar hasil node tidak bisa disisipkan dari JSON.
    return {"patient_id": payload["patient_id"], "raw_input": payload["raw_input"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prototype orkestrasi Supermen")
    parser.add_argument("--input", type=Path, help="JSON satu pasien")
    parser.add_argument("--demo", action="store_true", help="Pakai STUB (uji routing)")
    parser.add_argument("--diagram", type=Path, help="Simpan diagram Mermaid")
    parser.add_argument("--save", type=Path, help="Simpan keluaran ke file")
    args = parser.parse_args(argv)

    lines: list[str] = []

    def emit(text: str) -> None:
        print(text)
        lines.append(text)

    try:
        if args.demo:
            from tests.stubs import build_stub_graph
            graph = build_stub_graph()
            emit("MODE STUB: probabilitas buatan untuk uji routing, BUKAN model AI.")
        else:
            from graph import build_graph
            graph = build_graph()  # Ketat: semua node asli harus tersedia.

        cases = [load_case(args.input)] if args.input else list(DEFAULT_CASES)

        if args.diagram:
            args.diagram.parent.mkdir(parents=True, exist_ok=True)
            args.diagram.write_text(graph.get_graph().draw_mermaid(), encoding="utf-8")
            emit(f"Diagram disimpan: {args.diagram}")

        for initial in cases:
            # Salin dict agar setiap pasien mulai dari State baru.
            final, visited = run_case(graph, {**initial, "raw_input": dict(initial["raw_input"])})
            emit(format_result(final, visited))
        status = 0
    except (OSError, ValueError, RuntimeError) as exc:
        emit(f"Gagal: {exc}")
        status = 1

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
