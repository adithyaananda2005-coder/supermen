"""Runner Adithya. Tanpa --demo, hanya node asli yang boleh dijalankan."""
import argparse
import json
from pathlib import Path

from graph import build_live_graph
from state import PatientState


def run_case(graph, initial: PatientState) -> tuple[PatientState, list[str]]:
    """Stream perubahan State agar urutan node dapat diperiksa saat responsi."""
    final: PatientState = dict(initial)
    visited: list[str] = []
    for update in graph.stream(initial, stream_mode="updates"):
        for name, changes in update.items():
            visited.append(name)
            final.update(changes)
    return final, visited


def main() -> int:
    parser = argparse.ArgumentParser(description="Prototype orkestrasi Supermen")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Uji empat skenario STUB")
    mode.add_argument("--input", type=Path, help="JSON pasien untuk node/model asli")
    parser.add_argument("--diagram", type=Path, help="Simpan diagram Mermaid dari graph")
    args = parser.parse_args()

    try:
        cases: list[PatientState]
        if args.demo:
            from demo import DEMO_CASES, build_demo_graph
            graph = build_demo_graph()
            print("MODE STUB: probabilitas buatan untuk uji routing, bukan model AI.")
            cases = [{"patient_id": name, "raw_input": {}} for name in DEMO_CASES]
        else:
            payload = json.loads(args.input.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Input JSON harus berupa object.")
            if not isinstance(payload.get("patient_id"), str):
                raise ValueError("Input harus memiliki patient_id berupa teks.")
            if not isinstance(payload.get("raw_input"), dict):
                raise ValueError("Input harus memiliki raw_input berupa object.")
            # Hanya terima input awal agar hasil node tidak bisa disisipkan dari JSON.
            cases = [{"patient_id": payload["patient_id"], "raw_input": payload["raw_input"]}]
            graph = build_live_graph()

        if args.diagram:
            args.diagram.parent.mkdir(parents=True, exist_ok=True)
            args.diagram.write_text(graph.get_graph().draw_mermaid(), encoding="utf-8")
            print(f"Diagram disimpan: {args.diagram}")

        for initial in cases:
            final, visited = run_case(graph, initial)
            print("Jalur: " + " -> ".join(visited))
            print(final["report"])
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Gagal: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
