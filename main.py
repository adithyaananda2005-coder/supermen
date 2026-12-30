"""Runner Supermen: jalankan pasien dari awal sampai akhir dan cetak laporannya.

Semua mode memakai graph 6 agen (agents/graph.py). "Jalur" berisi urutan agen.
Tanpa argumen: 6 agen dengan 3 loop. P001, satu pasien tidak valid, lalu empat
              pasien yang memicu loop (dekat ambang, imputasi, dua perbaikan data).
--input FILE.json : satu pasien dari file JSON (patient_id + raw_input).
--demo            : fungsi STUB (tests/stubs.py), untuk uji routing saja.
                    Dengan loop, ditambah tiga pasien STUB yang memicu loop.
--no-loop         : 6 agen tanpa loop (Penerima, Data, Prediksi, Triase, Laporan).
                    Angka sama dengan docs/hasil_main.txt (graph linear lama); hanya
                    baris "Jalur" yang berbeda (docs/hasil_main_6agen.txt).
--messages        : cetak transkrip pesan antaragen (hanya graph loop).
--diagram FILE    : simpan diagram Mermaid dari graph yang dijalankan.
--save FILE       : simpan seluruh keluaran terminal ke file (UTF-8).
"""
import argparse
import json
from pathlib import Path

from langgraph.errors import GraphRecursionError

from schema import RECURSION_LIMIT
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

# Pasien asli yang memicu loop (tanpa argumen, graph loop). Tidak ikut --no-loop,
# sehingga keluaran --no-loop tetap sama dengan docs/hasil_main.txt.
LOOP_CASES: tuple[PatientState, ...] = (
    # Data uji indeks 282: probabilitas 0.6107, dekat ambang 60% -> simulasi 2 putaran.
    {"patient_id": "UJI-282", "raw_input": {
        "age": 42, "anaemia": 0, "creatinine_phosphokinase": 64, "diabetes": 0,
        "ejection_fraction": 30, "high_blood_pressure": 0, "platelets": 215000,
        "serum_creatinine": 3.8, "serum_sodium": 128, "sex": 1, "smoking": 1}},
    # P001 tanpa EF dan kreatinin: diimputasi median -> 0.3577 UNCERTAIN, simulasi.
    {"patient_id": "P001-IMPUTASI", "raw_input": {
        **P001["raw_input"], "ejection_fraction": None, "serum_creatinine": None}},
    # EF ditulis sebagai pecahan -> repair mengubah 0.20 menjadi 20.
    {"patient_id": "P003-REPAIR", "raw_input": {**P001["raw_input"], "ejection_fraction": 0.20}},
    # Kreatinin dalam umol/L -> repair mengubah 168 menjadi 1.9 mg/dL.
    {"patient_id": "P004-KREATININ", "raw_input": {**P001["raw_input"], "serum_creatinine": 168}},
)

# Pasien STUB untuk --demo dengan loop (probabilitas dan hasil simulasi buatan,
# lihat tests/stubs.py). Tidak pernah dijalankan dengan node asli.
DEMO_LOOP_CASES: tuple[PatientState, ...] = (
    {"patient_id": "stub_near_low", "raw_input": dict(P001["raw_input"])},
    {"patient_id": "stub_near_high", "raw_input": dict(P001["raw_input"])},
    {"patient_id": "P003-REPAIR", "raw_input": {**P001["raw_input"], "ejection_fraction": 0.20}},
)


def run_case(
    graph, initial: PatientState, recursion_limit: int = RECURSION_LIMIT
) -> tuple[PatientState, list[str]]:
    """Stream State agar urutan node bisa diperiksa saat responsi.

    "updates" memberi nama node per langkah (node dalam loop bisa muncul berkali-kali);
    "values" memberi State lengkap, sehingga field ber-reducer (decision_history,
    simulation_results) terakumulasi dengan benar. recursion_limit diset eksplisit
    karena default LangGraph (10007) terlalu longgar untuk graph siklik.
    """
    final: PatientState = dict(initial)
    visited: list[str] = []
    config = {"recursion_limit": recursion_limit}
    for mode, chunk in graph.stream(initial, config, stream_mode=["updates", "values"]):
        if mode == "updates":
            visited.extend(chunk)
        else:
            final = chunk
    return final, visited


def format_loops(final: PatientState) -> list[str]:
    """Baris tambahan untuk graph loop: putaran, keyakinan, keputusan, perbaikan data."""
    lines = [
        f"Putaran      : perbaikan data {final.get('repair_attempts', 0)}x, "
        f"simulasi {final.get('simulation_round', 0)}x, "
        f"revisi laporan diminta {final.get('review_round', 0)}x "
        f"(total iterasi {final.get('iteration_count', 0)})",
        f"Keyakinan    : {final.get('confidence', 'tidak dinilai')}",
    ]
    for decision in final.get("decision_history") or []:
        lines.append(
            f"Keputusan    : putaran {decision.get('round')} -> {decision.get('category')} "
            f"({decision.get('basis')})"
        )
    for entry in final.get("repair_log") or []:
        lines.append(f"Perbaikan    : {entry}")
    for note in final.get("review_notes") or []:
        lines.append(f"Catatan review: {note}")
    lines.append(f"Status akhir : {final.get('final_status', 'tidak tercatat')}")
    return lines


def format_messages(final: PatientState) -> list[str]:
    from agent_messages import format_transcript

    messages = final.get("agent_messages") or []
    return ["Percakapan agen:", *format_transcript(messages)] if messages else []


def format_result(
    final: PatientState, visited: list[str], loops: bool = False, messages: bool = False
) -> str:
    probability = final.get("probability_rf")
    prob_text = "tidak dihitung" if probability is None else f"{probability:.4f}"
    return "\n".join([
        "=" * 60,
        f"Pasien       : {final.get('patient_id')}",
        "Jalur        : " + " -> ".join(visited),
        f"Kategori     : {final.get('risk_category')}",
        f"Probabilitas : {prob_text}",
        *(format_loops(final) if loops else []),
        *(format_messages(final) if loops and messages else []),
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
    parser.add_argument("--no-loop", action="store_true", help="6 agen tanpa loop")
    parser.add_argument("--messages", action="store_true", help="Cetak percakapan antaragen")
    parser.add_argument("--diagram", type=Path, help="Simpan diagram Mermaid")
    parser.add_argument("--save", type=Path, help="Simpan keluaran ke file")
    args = parser.parse_args(argv)

    lines: list[str] = []

    def emit(text: str) -> None:
        print(text)
        lines.append(text)

    loops = not args.no_loop
    try:
        from agents.graph import build_agent_graph

        if args.demo:
            from tests.stubs import LOOP_STUB_NODES, STUB_NODES
            stubs = {**STUB_NODES, **LOOP_STUB_NODES} if loops else STUB_NODES
            graph = build_agent_graph(stubs, loops=loops)
            emit("MODE STUB: probabilitas buatan untuk uji routing, BUKAN model AI.")
        else:
            graph = build_agent_graph(loops=loops)  # Ketat: semua fungsi asli harus tersedia.

        cases = [load_case(args.input)] if args.input else list(DEFAULT_CASES)
        if loops and not args.input:
            cases += list(DEMO_LOOP_CASES if args.demo else LOOP_CASES)

        if args.diagram:
            args.diagram.parent.mkdir(parents=True, exist_ok=True)
            args.diagram.write_text(graph.get_graph().draw_mermaid(), encoding="utf-8")
            emit(f"Diagram disimpan: {args.diagram}")

        for initial in cases:
            # Salin dict agar setiap pasien mulai dari State baru.
            final, visited = run_case(
                graph, {**initial, "raw_input": dict(initial["raw_input"])},
                recursion_limit=RECURSION_LIMIT,
            )
            emit(format_result(final, visited, loops=loops, messages=args.messages))
        status = 0
    except GraphRecursionError:
        # Jaring pengaman kedua; penghitung putaran di State seharusnya berhenti lebih dulu.
        emit(
            f"Gagal: graph melewati batas {RECURSION_LIMIT} langkah (recursion_limit). "
            "Hasil tidak dipakai; perlu tinjauan tenaga kesehatan."
        )
        status = 1
    except (OSError, ValueError, RuntimeError) as exc:
        message = f"Gagal: {exc}"
        if loops and "belum tersedia" in str(exc):
            message += " Node loop anggota belum di-merge: gunakan --no-loop atau --demo."
        emit(message)
        status = 1

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
