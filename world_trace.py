"""Data untuk denah rumah sakit di Konsultasi: jejak eksekusi graph -> dunia yang bergerak.

Semua yang digambar berasal dari graph yang benar-benar dijalankan: urutan agen
dari stream "updates", isi State dari stream "values", dan pesan dari
agent_messages (satu pesan per langkah agen). Tidak ada skrip animasi yang ditulis
tangan: siapa berjalan ke mana dan kapan dihitung di sini.

Fase 8: graph 6 agen (agents/graph.py) dengan 3 loop. Denah = lobi + 6 ruang agen:
pasien contoh, populasi, dan putar ulang Konsultasi memakai graph yang sama.
"""
from __future__ import annotations

import copy
import hashlib
import html
import json
import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from agent_messages import AGENT_LABELS, AGENT_ROUND_FIELD, USER, build_agent_message
from schema import FEATURES, RECURSION_LIMIT

# ---------- tata letak denah (satuan viewBox SVG) ----------
# Ruangan 4 kolom x 2 baris. Di bawah setiap baris ada koridor mendatar; di antara
# kolom ada koridor tegak. Pintu setiap ruangan ada di dinding bawah, menghadap
# koridor di bawahnya. Semua rute berjalan lewat pintu dan koridor (siku-siku).

VIEW_W = 1180
ROOM_W, ROOM_H = 250, 150
CORRIDOR = 44
COL_X = (24, 318, 612, 906)
ROW_Y = (36, 230)
CORRIDOR_Y = tuple(y + ROOM_H + CORRIDOR / 2 for y in ROW_Y)          # 208, 402
GAP_X = tuple(x + ROOM_W + CORRIDOR / 2 for x in COL_X[:-1])           # 296, 590, 884
BUILDING = {"x": 12, "y": 24, "w": VIEW_W - 24, "h": ROW_Y[-1] + ROOM_H + CORRIDOR - 24 + 4}
EXIT_AREA = {"x": 24, "y": ROW_Y[-1] + ROOM_H + CORRIDOR + 12, "w": VIEW_W - 48, "h": 74}
VIEW_H = EXIT_AREA["y"] + EXIT_AREA["h"] + 8
DOOR_W = 34

# Rumah sakit jantung: lobi + satu ruangan per agen. Nama agen ditulis di setiap ruangan.
# Petugas adalah agen perangkat lunak (bukan dokter).
# node -> (kolom, baris, baris nama, subjudul, peran, petugas, seragam, perabot)
ROOM_LAYOUT = {
    "entry": (0, 0, ("Lobi Poli Jantung", "Pintu Masuk"), "", "lobi",
              "Pengguna menunggu di lobi", "#4E7C8A", "lobby"),
    "penerima": (1, 0, ("Agen Penerima", "Pendaftaran & Informasi"), "", "validasi",
                 "Petugas penerima", "#2F5D8A", "registration"),
    "data": (2, 0, ("Agen Data", "Laboratorium Data"), "imputasi atribut kosong", "validasi",
             "Analis data", "#F4F4F0", "lab"),
    "prediksi": (3, 0, ("Agen Prediksi", "Ruang AI Random Forest"), "", "prediksi",
                 "Petugas model AI", "#1F4E4B", "server"),
    "laporan": (1, 1, ("Agen Laporan", "Administrasi Laporan"), "", "pelapor",
                "Staf laporan", "#B59A6A", "files"),
    "evaluasi": (2, 1, ("Agen Evaluasi", "Keyakinan & Simulasi"), "", "evaluasi",
                 "Evaluator", "#6A4C93", "chart"),
    "triase": (3, 1, ("Agen Triase", "Triase Kardiologi"), "", "keputusan",
               "Petugas triase", "#2C8C7A", "nurse"),
}

# Pengguna (orang yang mengetik di chat) berdiri di lobi. Balasan Agen Penerima untuk
# pesan yang bukan data pasien tidak memindahkan pasien (langkah dengan moves=False).
NODE_ROOM = {USER: "entry"}

# Warna ruangan per peran (desain sendiri, selaras dengan tema halaman).
ROLE_STYLE = {
    "lobi": {"fill": "#F3F0E8", "accent": "#7D868B", "label": "Lobi"},
    "validasi": {"fill": "#E9EFF5", "accent": "#3D6890", "label": "Penerimaan dan data"},
    "prediksi": {"fill": "#E2F0EE", "accent": "#0F6E6A", "label": "Prediksi Random Forest"},
    "evaluasi": {"fill": "#EEE9F5", "accent": "#6A4C93", "label": "Evaluasi keyakinan"},
    "keputusan": {"fill": "#FAF2DC", "accent": "#9A6B00", "label": "Keputusan"},
    "pelapor": {"fill": "#F1ECE2", "accent": "#6B5E4B", "label": "Laporan"},
}

CATEGORY_COLORS = {
    "HIGH": "#C5352B", "UNCERTAIN": "#D9A21B", "LOW": "#2E8B57", "REVIEW": "#4A5258", None: "#A3ABB0",
}
KIND_COLORS = {"request": "#2F6DB5", "feedback": "#D9822B", "decision": "#1D2A33", "info": "#7D868B"}
KIND_LABELS = {"request": "permintaan", "feedback": "umpan balik", "decision": "keputusan", "info": "info"}
BACK_EDGES = {("penerima", "penerima"), ("evaluasi", "triase"), ("laporan", "laporan")}
STUB_NODES: tuple[str, ...] = ()
LOOP_NAMES = {"repair_attempts": "perbaikan data", "simulation_round": "uji ulang simulasi",
              "review_round": "revisi laporan"}

# ---------- waktu putar (detik pada kecepatan 1x) ----------
# Satu langkah graph = satu pesan. Urutan di dalam satu langkah (pecahan durasi):
#   0.20 pasien tiba dan ruangan pengirim menyala (petugas bekerja)
#   0.35 gelembung pesan muncul di atas petugas pengirim
#   0.45 amplop berangkat menyusuri koridor; pasien menyusul di belakangnya
#   0.85 amplop tiba: ruangan penerima menyala, pesan masuk panel percakapan
SECONDS_PER_MESSAGE = 2.5
PHASES = {"arrive": 0.20, "bubble": 0.35, "send": 0.45, "receive": 0.85}
LEAD = 1 - PHASES["send"] + PHASES["arrive"]   # jalan pertama dari lobi = 0.75 langkah
TAIL = 0.4

# Populasi: pasien dilepas bergiliran dari lobi; setiap ruangan melayani satu
# pasien sekaligus, sisanya antre rapi di dalam ruangan.
POP_RELEASE = 0.45
POP_SERVICE = 0.6
WALK_SPEED = 430.0  # satuan denah per detik

# Rumah sakit hidup (Konsultasi): populasi yang sama dilepas dengan jeda acak kecil
# (seed tetap, jadi jadwalnya sama di setiap sesi), hasil akhir tampil LIVE_HOLD detik,
# lalu populasi diulang dari awal di browser.
LIVE_SEED = 42
LIVE_JITTER = (0.5, 1.5)   # pengali jeda antarpasien
LIVE_HOLD = 6.0

Point = tuple[float, float]


# ---------- ruangan dan rute ----------

def rooms() -> list[dict[str, Any]]:
    result = []
    for node, (col, row, lines, subtitle, role, staff, uniform, furniture) in ROOM_LAYOUT.items():
        x, y = COL_X[col], ROW_Y[row]
        cx = x + ROOM_W / 2
        style = ROLE_STYLE[role]
        result.append({
            "node": node, "label": lines[0], "lines": list(lines), "subtitle": subtitle,
            "role": role, "role_label": style["label"],
            "x": x, "y": y, "w": ROOM_W, "h": ROOM_H, "col": col, "row": row,
            "cx": cx, "cy": y + ROOM_H / 2,
            "door": {"x": cx, "y": y + ROOM_H},
            "staff": {"x": cx + 30, "y": y + 74},
            "spot": {"x": cx + 30, "y": y + 128},
            "user": {"x": x + 214, "y": y + 128},
            "corridor": row,
            "staff_title": staff, "uniform": uniform, "furniture": furniture,
            "fill": style["fill"], "accent": style["accent"],
            "stub": node in STUB_NODES,
        })
    return result


def exit_place() -> dict[str, Any]:
    """Pintu keluar diperlakukan seperti ruangan: pintunya di dinding atas, menghadap koridor terakhir."""
    door_x = EXIT_AREA["x"] + 170
    return {
        "node": "exit", "label": "Pintu Keluar", "row": len(ROW_Y) - 1, "corridor": len(ROW_Y) - 1,
        "door": {"x": door_x, "y": EXIT_AREA["y"]},
        "spot": {"x": door_x, "y": EXIT_AREA["y"] + 50},
        "staff": {"x": door_x, "y": EXIT_AREA["y"] + 50},
        "x": EXIT_AREA["x"], "y": EXIT_AREA["y"], "w": EXIT_AREA["w"], "h": EXIT_AREA["h"],
    }


def places() -> dict[str, dict[str, Any]]:
    return {**{r["node"]: r for r in rooms()}, "exit": exit_place()}


def room_of(node: str) -> str:
    return NODE_ROOM.get(node, node)


def _clean(points: list[Point]) -> list[Point]:
    """Buang titik kembar dan titik tengah pada garis lurus."""
    out: list[Point] = []
    for p in points:
        p = (round(p[0], 1), round(p[1], 1))
        if out and out[-1] == p:
            continue
        if len(out) >= 2:
            (x1, y1), (x2, y2) = out[-2], out[-1]
            if (x1 == x2 == p[0]) or (y1 == y2 == p[1]):
                out[-1] = p
                continue
        out.append(p)
    return out


def route(start: str, end: str, start_at: str = "spot", end_at: str = "spot") -> list[Point]:
    """Rute siku-siku dari titik `start_at` di ruangan `start` ke titik `end_at` di ruangan `end`.

    Keluar lewat pintu ke koridor mendatar di bawah ruangan, pindah baris lewat
    koridor tegak terdekat di antara kolom, lalu masuk lewat pintu ruangan tujuan.
    Rute tidak pernah menembus ruangan lain (diuji di tests/test_world.py).
    """
    table = places()
    a, b = table[room_of(start)], table[room_of(end)]
    pa = (a[start_at]["x"], a[start_at]["y"])
    pb = (b[end_at]["x"], b[end_at]["y"])
    if a is b:
        return _clean([pa, (pa[0], pb[1]), pb])
    da, db = (a["door"]["x"], a["door"]["y"]), (b["door"]["x"], b["door"]["y"])
    ya, yb = CORRIDOR_Y[a["corridor"]], CORRIDOR_Y[b["corridor"]]
    points = [pa, (pa[0], da[1] - 14), (da[0], da[1] - 14), da, (da[0], ya)]
    if ya != yb:
        gap = min(GAP_X, key=lambda gx: (abs(da[0] - gx) + abs(gx - db[0]), gx))
        points += [(gap, ya), (gap, yb)]
    points += [(db[0], yb), db]
    inside = db[1] + 14 if b["node"] == "exit" else db[1] - 14
    points += [(db[0], inside), (pb[0], inside), pb]
    return _clean(points)


def loop_route(room: str) -> list[Point]:
    """Rute loop ke agen yang sama (perbaikan data, revisi laporan).

    route(a, a) hanya satu titik, jadi jalur loop tidak terlihat. Di sini pasien keluar
    lewat pintu, berputar pendek di koridor tepat di bawah ruangannya, lalu kembali ke
    titiknya. Rute tidak masuk ruangan lain (diuji di tests/test_world.py).
    """
    place = places()[room_of(room)]
    spot, door = place["spot"], place["door"]
    y = CORRIDOR_Y[place["corridor"]]
    inside = door["y"] - 14
    x0, x1 = door["x"], door["x"] + 70
    return [(spot["x"], spot["y"]), (spot["x"], inside), (x0, inside), (x0, y + 6),
            (x1, y + 6), (x1, y - 6), (x0 + 8, y - 6), (x0 + 8, inside),
            (spot["x"], inside), (spot["x"], spot["y"])]


def route_length(points: Sequence[Point]) -> float:
    return sum(math.dist(p, q) for p, q in zip(points, points[1:]))


def graph_edges(graph) -> list[dict[str, Any]]:
    """Edge graph asli; START -> lobi, END -> pintu keluar. Dipakai untuk uji struktur."""
    edges = []
    for edge in graph.get_graph().edges:
        source = "entry" if edge.source == "__start__" else edge.source
        target = "exit" if edge.target == "__end__" else edge.target
        edges.append({
            "from": source, "to": target,
            "back": (edge.source, edge.target) in BACK_EDGES,
            "conditional": bool(edge.conditional),
        })
    return edges


def _world(mode: str) -> dict[str, Any]:
    return {
        "mode": mode,
        "view": {"w": VIEW_W, "h": VIEW_H},
        "building": BUILDING,
        "corridor": {"rows": list(CORRIDOR_Y), "cols": list(GAP_X), "width": CORRIDOR},
        "door_w": DOOR_W,
        "rooms": rooms(),
        "exit": exit_place(),
        "colors": {
            "category": {str(k): v for k, v in CATEGORY_COLORS.items()},
            "kind": KIND_COLORS, "kind_label": KIND_LABELS,
        },
        "seconds_per_message": SECONDS_PER_MESSAGE,
    }


# ---------- graph untuk halaman ----------

def build_single_graph():
    """Graph 6 agen dengan 3 loop (agents/graph.py), fungsi asli."""
    from agents.graph import build_agent_graph

    return build_agent_graph()


def build_population_graph():
    """Graph 6 agen: pasien dekat ambang ikut uji ulang simulasi."""
    return build_single_graph()


def build_chat_supermen_graph():
    """Graph 6 agen yang sama dengan chat (dipakai memutar ulang data pasien dari chat)."""
    return build_single_graph()


# ---------- pasien contoh ----------

DATASET_COLUMNS = list(FEATURES) + ["DEATH_EVENT"]


def load_dataset() -> pd.DataFrame:
    from train_model import DATA_PATH

    return pd.read_csv(DATA_PATH)


def test_split(data: pd.DataFrame | None = None) -> pd.DataFrame:
    """Data uji yang sama persis dengan train_model.py (stratified 80:20, random_state 42)."""
    from sklearn.model_selection import train_test_split
    from train_model import RANDOM_STATE, TEST_SIZE

    data = load_dataset() if data is None else data
    _, test = train_test_split(
        data, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=data["DEATH_EVENT"]
    )
    return test


def row_to_raw(row: pd.Series) -> dict[str, object]:
    raw = {}
    for name in FEATURES:
        value = row[name]
        raw[name] = int(value) if float(value).is_integer() else float(value)
    return raw


def example_cases() -> dict[str, dict[str, Any]]:
    """Lima pasien pilihan halaman. Kunci = label yang tampil."""
    from main import P001, P_INVALID

    data = load_dataset()
    near = data.loc[282]
    p001 = copy.deepcopy(P001)
    return {
        "P001 (data lengkap)": {
            "patient_id": "P001", "raw_input": p001["raw_input"],
            "note": "Pasien contoh utama; diharapkan HIGH tanpa loop.",
        },
        "Pasien dekat ambang (data uji indeks 282)": {
            "patient_id": "UJI-282", "raw_input": row_to_raw(near),
            "note": "Probabilitas dekat ambang 60%, memicu loop keyakinan.",
        },
        "P001 dengan EF dan kreatinin kosong": {
            "patient_id": "P001-IMPUTASI",
            "raw_input": {**p001["raw_input"], "ejection_fraction": None, "serum_creatinine": None},
            "note": "Dua atribut kunci diimputasi, memicu loop keyakinan.",
        },
        "Data perlu perbaikan (EF ditulis 0.20)": {
            "patient_id": "P003-REPAIR", "raw_input": {**p001["raw_input"], "ejection_fraction": 0.20},
            "note": "EF ditulis sebagai pecahan; repair mengubahnya ke persen.",
        },
        "Data tidak valid (3 atribut kosong)": {
            "patient_id": P_INVALID["patient_id"], "raw_input": dict(P_INVALID["raw_input"]),
            "note": "Lebih dari 2 atribut kosong; berakhir REVIEW tanpa prediksi.",
        },
    }


# ---------- jejak satu pasien ----------

def trace_patient(graph, initial: dict, recursion_limit: int = RECURSION_LIMIT) -> dict[str, Any]:
    """Jalankan graph dan catat State setelah setiap langkah."""
    initial = copy.deepcopy(initial)
    steps: list[dict[str, Any]] = []
    pending: list[str] = []
    final: dict = dict(initial)
    config = {"recursion_limit": recursion_limit}
    for mode, chunk in graph.stream(initial, config, stream_mode=["updates", "values"]):
        if mode == "updates":
            pending.extend(chunk)
            continue
        final = chunk
        for node in pending:
            steps.append({"node": node, "state": dict(chunk)})
        pending = []
    path = [s["node"] for s in steps]
    return {"initial": initial, "steps": steps, "path": path, "final": final}


def _probability(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _message_view(message: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "sender": message["sender"], "receiver": message["receiver"],
        "sender_room": room_of(message["sender"]), "receiver_room": room_of(message["receiver"]),
        "kind": message["kind"], "text": message["text"], "round": int(message["round"]),
    }


def _message_point(node: str) -> str:
    """Titik di ruangan: petugas untuk agen, sosok pengguna untuk `pengguna`."""
    return "user" if node == USER else "staff"


def build_events(trace: dict[str, Any]) -> list[dict[str, Any]]:
    """Satu event per langkah graph, lengkap dengan pesan antaragen langkah itu.

    Graph 6 agen menulis agent_messages sendiri (satu per langkah). Jejak chat
    menempelkan pesan tercatat ke langkahnya (`message`), karena nomor langkah di
    jejak gabungan berbeda. Langkah tanpa pesan (jejak lama) disusun dengan
    build_agent_message dari State sebelum/sesudah langkah.
    """
    recorded = {m["step"]: m for m in trace["final"].get("agent_messages") or []}
    path = trace["path"]
    receivers = trace.get("receivers") or [*path[1:], USER]
    events, visits, previous = [], {}, "entry"
    before: Mapping[str, Any] = trace["initial"]
    for index, step in enumerate(trace["steps"], start=1):
        node, state = step["node"], step["state"]
        if step.get("message"):
            message = {**step["message"], "receiver": receivers[index - 1], "step": index}
        else:
            message = recorded.get(index) or build_agent_message(
                node, [], state, receivers[index - 1], index)
        visits[node] = visits.get(node, 0) + 1
        field = AGENT_ROUND_FIELD.get(node)
        events.append({
            "step": index,
            "node": node,
            "room": room_of(node),
            "from": previous,
            # Giliran chat baru bukan loop, walaupun agennya sama dengan langkah sebelumnya.
            "back_edge": (previous, node) in BACK_EDGES and not step.get("turn_start"),
            "moves": bool(step.get("moves", True)),
            "round": int(state.get(field) or 0) if field else 0,
            "loop": LOOP_NAMES.get(field, ""),
            "visit": visits[node],
            "category": state.get("risk_category"),
            "probability": _probability(state.get("probability_rf")),
            "message": _message_view(message),
        })
        previous, before = node, state
    return events


def schedule_events(events: list[dict[str, Any]], seconds: float = SECONDS_PER_MESSAGE,
                    exit_at_end: bool = True) -> dict[str, Any]:
    """Tambahkan waktu dan rute ke setiap event; kembalikan jalan terakhir, loop, dan durasi.

    Pasien berjalan dari ruangan tempatnya berada ke ruangan langkah ini; balasan Agen
    Penerima untuk pesan yang bukan data pasien (moves=False) tidak memindahkan pasien. Amplop berjalan dari pengirim ke penerima.
    Keduanya lewat koridor. Pasien ke pintu keluar hanya jika `exit_at_end`.
    """
    loops = []
    here = "entry"
    for k, event in enumerate(events):
        start = LEAD * seconds + k * seconds - PHASES["arrive"] * seconds
        times = {name: start + share * seconds for name, share in PHASES.items()}
        times["start"], times["end"] = start, start + seconds
        event["t"] = {k2: round(v, 3) for k2, v in times.items()}
        target = event["room"] if event.get("moves", True) else here
        walk_start = 0.0 if k == 0 else events[k - 1]["t"]["send"]
        event["walk"] = {
            "from": here, "to": target,
            "points": (loop_route(target) if event["back_edge"] and here == target
                       else route(here, target)),
            "t0": round(walk_start, 3), "t1": event["t"]["arrive"],
            "back": event["back_edge"], "round": event["round"],
        }
        here = target
        message = event["message"]
        message["route"] = route(message["sender_room"], message["receiver_room"],
                                 _message_point(message["sender"]), _message_point(message["receiver"]))
        if event["back_edge"]:
            loops.append({
                "from": event["from"], "to": event["node"], "round": event["round"],
                "loop": event["loop"], "points": event["walk"]["points"],
                "t_show": events[k - 1]["t"]["send"], "step": event["step"],
            })
    last = events[-1] if events else None
    if exit_at_end:
        final_start = last["t"]["send"] if last else 0.0
        final_end = final_start + (1 - PHASES["send"] + PHASES["arrive"]) * seconds
        final_walk = {"from": here, "to": "exit", "points": route(here, "exit"),
                      "t0": round(final_start, 3), "t1": round(final_end, 3), "back": False, "round": 0}
        end = final_end
    else:
        final_walk = None
        end = last["t"]["end"] if last else 0.0
    return {"final_walk": final_walk, "loops": loops, "patient_room": here,
            "total": round(end + TAIL * seconds, 3)}


def _single_world(events: list[dict[str, Any]], patient: dict[str, Any] | None,
                  exit_at_end: bool = True, **extra) -> dict[str, Any]:
    timing = schedule_events(events, exit_at_end=exit_at_end)
    return {
        **_world("single"),
        "patient": patient,
        "events": events,
        "path": [e["node"] for e in events],
        **timing,
        "autoplay": False,
        "start_at": 0.0,
        "layout": "full",
        "stub_nodes": [],
        **extra,
    }


def _patient_view(patient_id: str, final: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": patient_id,
        "category": final.get("risk_category"),
        "probability": _probability(final.get("probability_rf")),
        "confidence": final.get("confidence"),
        "final_status": final.get("final_status"),
        "iterations": int(final.get("iteration_count") or 0),
        "appear": 0.0,
    }


def single_payload(graph, case: dict[str, Any]) -> dict[str, Any]:
    trace = trace_patient(graph, {"patient_id": case["patient_id"], "raw_input": case["raw_input"]})
    events = build_events(trace)
    patient = _patient_view(case["patient_id"], trace["final"])
    return _single_world(events, patient, stub_nodes=list(STUB_NODES), source="graph 6 agen (fungsi asli)")


# ---------- jejak chat (Konsultasi) ----------

def _turn(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {"id": entry.get("id"), "path": list(entry.get("path") or []),
            "collected": dict(entry.get("collected") or {}),
            "messages": list(entry.get("messages") or []),
            "functions": list(entry.get("functions") or []),
            "result": dict(entry["result"]) if entry.get("result") else None}


def processed_patient(path: Sequence[str]) -> bool:
    """Giliran yang memproses data pasien selalu berakhir di Agen Laporan."""
    return "laporan" in path


def _chat_branch(turn: Mapping[str, Any]) -> str:
    return next((f for f in turn.get("functions") or []
                 if f in ("general_answer", "out_of_scope", "ask_missing")), "ask_missing")


def _chat_only_message(turn: Mapping[str, Any], state: Mapping[str, Any]) -> dict[str, Any]:
    branch = _chat_branch(turn)
    calls = [("chat_intake", state, state, branch), (branch, state, state, USER)]
    return build_agent_message("penerima", calls, state, USER, 0)


def chat_trace(graph, turns: Sequence[Mapping[str, Any]], patient_id: str) -> dict[str, Any]:
    """Susun jejak chat: langkah agen per giliran.

    Giliran yang memproses data pasien dijalankan ulang dengan graph 6 agen dan data
    yang terkumpul pada giliran itu (input dict, deterministik, angka sama dengan saat
    chat). Pesan yang tercatat saat chat (termasuk bagian chat Agen Penerima dan
    balasan Agen Laporan) dipakai jika jumlah langkahnya sama. Giliran balasan Agen
    Penerima saja menjadi satu langkah: pasien masuk dan menunggu di Agen Penerima jika
    datanya kurang, dan tidak ada pasien yang berjalan untuk pertanyaan.
    Hasilnya berbentuk sama dengan trace_patient, ditambah `receivers` dan `turn_starts`.
    """
    steps: list[dict[str, Any]] = []
    receivers: list[str] = []
    turn_starts: list[int] = []
    final: dict[str, Any] = {}
    supermen_path: list[str] = []
    for turn in turns:
        turn_starts.append(len(steps))
        recorded = list(turn.get("messages") or [])
        if processed_patient(turn["path"]):
            raw = {name: turn["collected"].get(name) for name in FEATURES}
            sub = trace_patient(graph, {"patient_id": patient_id, "raw_input": raw})
            final, supermen_path = sub["final"], list(sub["final"].get("supermen_path") or [])
            own = {m["step"]: m for m in sub["final"].get("agent_messages") or []}
            use_recorded = len(recorded) == len(sub["steps"])
            for i, step in enumerate(sub["steps"]):
                message = recorded[i] if use_recorded else own.get(i + 1)
                steps.append({**step, "message": message, "turn_start": i == 0})
                receivers.append(sub["steps"][i + 1]["node"] if i + 1 < len(sub["steps"]) else USER)
            continue
        state = {"collected_input": dict(turn["collected"])}
        message = recorded[0] if recorded else _chat_only_message(turn, state)
        # Data kurang: pasien masuk dan menunggu di Agen Penerima. Pertanyaan: tidak ada pasien.
        moves = _chat_branch(turn) == "ask_missing"
        steps.append({"node": "penerima", "state": state, "message": message, "moves": moves,
                      "turn_start": True})
        receivers.append(USER)
    return {
        "initial": {"collected_input": {}}, "steps": steps, "receivers": receivers,
        "path": [s["node"] for s in steps],
        # Pesan sudah menempel di langkahnya; nomornya tidak berlaku di jejak gabungan.
        "final": {k: v for k, v in final.items() if k != "agent_messages"},
        "supermen_path": supermen_path,
        "turn_starts": turn_starts,
    }


def chat_replay_request(history: Sequence[Mapping[str, Any]], index: int) -> dict[str, Any]:
    """Data yang dibawa tombol "Putar simulasi pesan ini" dari halaman Konsultasi.

    Giliran yang diputar: giliran berhasil ini, ditambah giliran sebelumnya untuk
    pasien yang sama (setelah hasil terakhir) yang meminta data tambahan.
    """
    entry = history[index]
    result = entry.get("result") or {}
    if not result or "collected" not in entry:
        raise ValueError("Balasan ini tidak memproses data pasien atau tidak menyimpan data jejak.")
    turns = []
    for earlier in reversed(history[:index]):
        if earlier.get("role") != "assistant":
            continue
        if earlier.get("result") or earlier.get("error"):
            break
        if "ask_missing" in (earlier.get("functions") or []):
            turns.insert(0, _turn(earlier))
    turns.append(_turn(entry))
    return {
        "entry_id": entry.get("id"),
        "patient_id": result.get("patient_id"),
        "raw_input": {name: entry["collected"].get(name) for name in FEATURES},
        "supermen_path": list(result.get("supermen_path") or []),
        "category": result.get("risk_category"),
        "probability": _probability(result.get("probability_rf")),
        "turns": turns,
    }


def replay_label(request: Mapping[str, Any]) -> str:
    return f"Dari Konsultasi: {request['patient_id']} ({request['category']})"


def replay_payload(graph, request: Mapping[str, Any]) -> dict[str, Any]:
    trace = chat_trace(graph, request["turns"], request["patient_id"])
    events = build_events(trace)
    return _single_world(
        events, _patient_view(request["patient_id"], trace["final"]),
        source="Konsultasi (graph 6 agen)", autoplay=True,
        replay={"supermen_path": trace["supermen_path"],
                "matches": trace["supermen_path"] == list(request["supermen_path"])},
    )


def session_turns(history: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Giliran pasien yang sedang dilayani: semua balasan sejak hasil terakhir.

    Balasan dengan hasil menutup segmen: hasil itu tetap tampil sampai pesan berikutnya,
    lalu peta mulai dari lobi lagi. Pasien yang diminta melengkapi data (Agen Penerima)
    tetap orang yang sama sampai hasilnya keluar. "Pasien baru" mengosongkan riwayat.
    """
    segment: list[dict[str, Any]] = []
    for entry in history:
        if entry.get("role") != "assistant" or entry.get("error") or not entry.get("path"):
            continue
        if segment and segment[-1]["result"]:
            segment = []
        segment.append(_turn(entry))
    return segment


def session_payload(graph, history: Sequence[Mapping[str, Any]], next_patient_id: str) -> dict[str, Any]:
    """Dunia untuk kolom kanan Konsultasi: perjalanan pesan sesi ini, diputar dari giliran terakhir."""
    turns = session_turns(history)
    patient_id = next((t["result"]["patient_id"] for t in turns if t["result"]), next_patient_id)
    extra = {"layout": "compact", "source": "Konsultasi (sesi ini)", "scroll_chat": ".st-key-konsul_chat",
             "turn_key": turns[-1]["id"] if turns else "kosong"}
    if not turns:
        return _single_world([], None, exit_at_end=False, **extra)
    trace = chat_trace(graph, turns, patient_id)
    events = build_events(trace)
    finished = processed_patient(turns[-1]["path"])
    patient = None
    moving = [i for i, e in enumerate(events) if e["moves"]]
    payload = _single_world(events, None, exit_at_end=finished and bool(moving), autoplay=True, **extra)
    if moving:
        first_turn = max(s for s in trace["turn_starts"] if s <= moving[0])
        patient = _patient_view(patient_id, trace["final"])
        patient["appear"] = events[first_turn]["t"]["start"]
    payload["patient"] = patient
    payload["start_at"] = events[trace["turn_starts"][-1]]["t"]["start"]
    payload["turns"] = [{"id": t["id"], "path": t["path"]} for t in turns]
    payload["turn_starts"] = list(trace["turn_starts"])
    payload["supermen_path"] = trace["supermen_path"]
    return payload


# ---------- pesan antaragen di kolom chat (Konsultasi) ----------

def _who(node: str, room: str, labels: Mapping[str, str]) -> str:
    """Nama pengirim/penerima sama dengan yang dipakai denah (world.js `who`)."""
    if node == USER:
        return "Pengguna"
    if room == "exit":
        return "Pintu Keluar"
    return AGENT_LABELS.get(node) or labels.get(room, node)


def agent_log(payload: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Pesan antaragen per giliran (kunci = id balasan chat, atau turn_key untuk satu giliran).

    Urutannya sama dengan event denah (dan agent_messages sub-graph). `at` = detik di
    denah saat amplop pesan tiba, dipakai untuk memunculkan pesan satu per satu di chat.
    """
    events = payload.get("events") or []
    turns = payload.get("turns") or [{"id": payload.get("turn_key")}]
    starts = payload.get("turn_starts") or [0]
    rooms_by = {r["node"]: r for r in payload.get("rooms") or rooms()}
    labels = {node: room["label"] for node, room in rooms_by.items()}
    log: dict[str, list[dict[str, Any]]] = {}
    for i, turn in enumerate(turns):
        end = starts[i + 1] if i + 1 < len(starts) else len(events)
        rows = []
        for event in events[starts[i]:end]:
            m = event["message"]
            sender_room = rooms_by.get(m["sender_room"])
            rows.append({
                "step": event["step"],
                "at": round(float(event["t"]["receive"]), 3) if "t" in event else None,
                "sender": _who(m["sender"], m["sender_room"], labels),
                "receiver": _who(m["receiver"], m["receiver_room"], labels),
                "nodes": f"{m['sender']} → {m['receiver']}",
                "kind": m["kind"], "kind_label": KIND_LABELS.get(m["kind"], m["kind"]),
                "color": KIND_COLORS.get(m["kind"], KIND_COLORS["info"]),
                "uniform": sender_room["uniform"] if sender_room else "#5D7D9A",
                "round": int(m["round"]), "text": m["text"],
            })
        log[str(turn["id"])] = rows
    return log



# ---------- populasi ----------

def run_population(graph, cases: pd.DataFrame) -> list[dict[str, Any]]:
    """Jalankan graph untuk setiap baris data; simpan jalur, hasil, dan DEATH_EVENT asli."""
    patients = []
    for index, row in cases.iterrows():
        trace = trace_patient(graph, {"patient_id": f"UJI-{index}", "raw_input": row_to_raw(row)})
        final = trace["final"]
        patients.append({
            "id": f"UJI-{index}",
            "path": trace["path"],
            "category": final.get("risk_category"),
            "probability": _probability(final.get("probability_rf")),
            "truth": int(row["DEATH_EVENT"]),
            "looped": int(final.get("iteration_count") or 0) > 0,
            "confidence": final.get("confidence"),
            "simulation_rounds": int(final.get("simulation_round") or 0),
        })
    return patients


def _correct(patient: Mapping[str, Any], threshold: float = 0.5) -> bool | None:
    """Prediksi ambang 0.5 sama dengan DEATH_EVENT asli? None jika tidak diprediksi (REVIEW)."""
    p = patient.get("probability")
    return None if p is None else (p >= threshold) == bool(patient["truth"])


def live_summary(patients: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Ringkasan akhir rumah sakit hidup: angka yang sama dengan yang dihitung browser
    ketika pasien terakhir tiba di pintu keluar (dan dengan evaluasi resmi)."""
    scored = [c for c in (_correct(p) for p in patients) if c is not None]
    rounds = Counter(str(int(p.get("simulation_rounds") or 0)) for p in patients)
    return {
        "patients": len(patients),
        "looped": sum(1 for p in patients if p["looped"]),
        "entered_simulation": sum(1 for p in patients if int(p.get("simulation_rounds") or 0) > 0),
        "simulation_rounds": dict(sorted(rounds.items())),
        "categories": dict(Counter(str(p["category"]) for p in patients)),
        "confidence": dict(Counter(p["confidence"] for p in patients if p.get("confidence"))),
        "scored": len(scored),
        "correct": sum(scored),
        "accuracy": sum(scored) / len(scored) if scored else None,
    }


def live_population(patients: list[dict[str, Any]]) -> dict[str, Any]:
    """Bagian populasi dari rumah sakit hidup: jadwal berjeda acak + data untuk penghitung live.

    `key` mengenali populasi ini di browser (sessionStorage), sehingga jam populasi
    berlanjut ketika Streamlit rerun atau komponen dipasang ulang.
    """
    schedule = population_schedule(patients, seed=LIVE_SEED)
    merged = [{**p, **plan, "correct": _correct(p)} for p, plan in zip(patients, schedule["plans"])]
    digest = hashlib.sha1(json.dumps([[p["id"], p["done"], p["category"]] for p in merged]).encode())
    return {
        "patients": merged,
        "routes": schedule["routes"],
        "total": schedule["total"],
        "service": POP_SERVICE,
        "hold": LIVE_HOLD,
        "key": digest.hexdigest()[:12],
        "summary": live_summary(patients),
    }


# Bagian payload satu pasien yang dipakai sebagai pasien sorotan di rumah sakit hidup.
FOCUS_KEYS = ("patient", "events", "path", "final_walk", "loops", "patient_room", "total",
              "start_at", "autoplay", "turn_key", "turns", "supermen_path")


def live_payload(population: Mapping[str, Any], focus: Mapping[str, Any] | None = None,
                 **extra) -> dict[str, Any]:
    """Rumah sakit hidup: populasi berulang di latar + pasien chat yang disorot.

    Populasi tidak disalin ulang dan tidak dihitung ulang: data pasien chat hanya
    ditambahkan di `focus`, jadi angka populasi tidak berubah oleh chat.
    """
    focus_part = {k: focus[k] for k in FOCUS_KEYS if k in focus} if focus else None
    return {
        **_world("live"),
        "population": population,
        "focus": focus_part,
        "layout": "compact",
        "stub_nodes": [],
        "source": (focus or {}).get("source", "Rumah sakit hidup"),
        "scroll_chat": (focus or {}).get("scroll_chat"),
        "turn_key": focus_part["turn_key"] if focus_part and "turn_key" in focus_part else None,
        **extra,
    }


def population_metrics(patients: list[dict[str, Any]], threshold: float = 0.5) -> dict[str, Any]:
    """Validasi terhadap DEATH_EVENT asli: metrik ambang 0.5 dan kalibrasi per kategori."""
    scored = [p for p in patients if p["probability"] is not None]
    tp = sum(1 for p in scored if p["probability"] >= threshold and p["truth"] == 1)
    fp = sum(1 for p in scored if p["probability"] >= threshold and p["truth"] == 0)
    fn = sum(1 for p in scored if p["probability"] < threshold and p["truth"] == 1)
    tn = sum(1 for p in scored if p["probability"] < threshold and p["truth"] == 0)
    n = len(scored)
    calibration = []
    for category in ("LOW", "UNCERTAIN", "HIGH", "REVIEW"):
        group = [p for p in patients if p["category"] == category]
        if not group:
            continue
        probs = [p["probability"] for p in group if p["probability"] is not None]
        calibration.append({
            "kategori": category,
            "jumlah": len(group),
            "rata_rata_probabilitas": sum(probs) / len(probs) if probs else None,
            "death_event_aktual": sum(p["truth"] for p in group) / len(group),
        })
    return {
        "n": len(patients),
        "accuracy": (tp + tn) / n if n else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "confusion": [[tn, fp], [fn, tp]],
        "calibration": calibration,
        "looped": sum(1 for p in patients if p["looped"]),
        "low_confidence": sum(1 for p in patients if p.get("confidence") == "RENDAH"),
        "prevalence": sum(p["truth"] for p in patients) / len(patients) if patients else None,
    }


def population_schedule(patients: list[dict[str, Any]], seed: int | None = None) -> dict[str, Any]:
    """Jadwal antrean deterministik: lepas dari lobi bergiliran, satu pasien per ruangan.

    Untuk setiap pasien: kapan meninggalkan lobi, kapan tiba/mulai/selesai di setiap
    ruangan pada jalurnya, kapan bajunya berganti warna (setelah kategori ditetapkan),
    dan urutan tibanya di pintu keluar. Dengan `seed`, jeda antarpasien diacak kecil
    (LIVE_JITTER) tetapi tetap sama untuk seed yang sama.
    """
    free: dict[str, float] = {}
    routes: dict[str, list[Point]] = {}
    plans = []
    rng = random.Random(seed) if seed is not None else None
    released = 0.0
    for i, patient in enumerate(patients):
        if rng is None:
            t = i * POP_RELEASE
        else:
            released += POP_RELEASE * rng.uniform(*LIVE_JITTER) if i else 0.0
            t = released
        previous = "entry"
        legs = []
        for node in patient["path"]:
            key = f"{previous}>{node}"
            routes.setdefault(key, route(previous, node))
            arrive = t + route_length(routes[key]) / WALK_SPEED
            start = max(arrive, free.get(node, 0.0))
            end = start + POP_SERVICE
            free[node] = end
            legs.append({"node": node, "route": key, "depart": round(t, 3), "arrive": round(arrive, 3),
                         "start": round(start, 3), "end": round(end, 3)})
            t, previous = end, node
        key = f"{previous}>exit"
        routes.setdefault(key, route(previous, "exit"))
        done = t + route_length(routes[key]) / WALK_SPEED
        colored = next((leg["end"] for leg in legs if leg["node"] == "triase"),
                       legs[0]["end"] if legs else 0.0)
        plans.append({"legs": legs, "exit_route": key, "exit_depart": round(t, 3),
                      "done": round(done, 3), "colored_at": colored})
    for rank, index in enumerate(sorted(range(len(plans)), key=lambda j: (plans[j]["done"], j))):
        plans[index]["exit_rank"] = rank
    total = max((p["done"] for p in plans), default=0.0) + 1.5
    return {"plans": plans, "routes": routes, "total": round(total, 3)}


def population_payload(graph, patients: list[dict[str, Any]]) -> dict[str, Any]:
    schedule = population_schedule(patients)
    merged = [{**p, **plan} for p, plan in zip(patients, schedule["plans"])]
    return {
        **_world("population"),
        "patients": merged,
        "routes": schedule["routes"],
        "total": schedule["total"],
        "service": POP_SERVICE,
        "stub_nodes": [],
        "autoplay": False,
    }


# ---------- cadangan tanpa JavaScript ----------

def _polyline(points: Sequence[Point], color: str, dash: str = "", width: float = 3) -> str:
    coords = " ".join(f"{x:.0f},{y:.0f}" for x, y in points)
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linejoin="round" stroke-linecap="round"{dash_attr} opacity="0.8"/>')


def static_svg(payload: dict[str, Any]) -> str:
    """SVG statis bingkai terakhir: denah, rute pasien lewat koridor, nomor langkah, hasil akhir."""
    exit_area = payload["exit"]
    building = payload["building"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {VIEW_W} {VIEW_H}" translate="no" '
        'class="notranslate" role="img" aria-label="Denah simulasi rumah sakit, keadaan akhir" '
        'style="width:100%;height:auto;font-family:Plus Jakarta Sans,sans-serif">',
        f'<rect x="0" y="0" width="{VIEW_W}" height="{VIEW_H}" fill="#E9ECE6"/>',
        f'<rect x="{building["x"]}" y="{building["y"]}" width="{building["w"]}" height="{building["h"]}" '
        'fill="#F7F5F0" stroke="#55626A" stroke-width="5"/>',
        f'<rect x="{exit_area["x"]}" y="{exit_area["y"]}" width="{exit_area["w"]}" '
        f'height="{exit_area["h"]}" rx="12" fill="#FBFAF7" stroke="#C9C3B6" stroke-dasharray="6 6"/>',
        f'<text x="{exit_area["x"] + 230}" y="{exit_area["y"] + 24}" font-size="14" '
        'font-weight="700" fill="#44535B">Pintu Keluar</text>',
    ]
    for room in payload["rooms"]:
        stub = " · STUB" if room["stub"] and payload["stub_nodes"] else ""
        parts.append(
            f'<rect x="{room["x"]}" y="{room["y"]}" width="{room["w"]}" height="{room["h"]}" '
            f'fill="{room["fill"]}" stroke="#55626A" stroke-width="3"/>'
            f'<rect x="{room["door"]["x"] - DOOR_W / 2}" y="{room["y"] + room["h"] - 3}" width="{DOOR_W}" '
            'height="6" fill="#F7F5F0"/>'
            + "".join(
                f'<text x="{room["x"] + 12}" y="{room["y"] + 20 + i * 14}" font-size="13" font-weight="700" '
                f'fill="#1D2A33">{html.escape(line)}</text>'
                for i, line in enumerate(room["lines"]))
            + f'<text x="{room["x"] + room["w"] - 10}" y="{room["y"] + 18}" font-size="10" '
            f'text-anchor="end" fill="#5B6870">{html.escape(room["node"])}{stub}</text>'
        )
    if payload["mode"] == "single" and payload["patient"]:
        for event in payload["events"]:
            walk = event["walk"]
            if len(walk["points"]) > 1:
                color, dash = ("#D9822B", "8 6") if walk["back"] else ("#0F6E6A", "")
                parts.append(_polyline(walk["points"], color, dash))
        if payload["final_walk"]:
            parts.append(_polyline(payload["final_walk"]["points"], "#0F6E6A"))
        room_by_node = {r["node"]: r for r in payload["rooms"]}
        for event in payload["events"]:
            room = room_by_node[event["room"]]
            x = room["x"] + 22 + (event["visit"] - 1) * 24
            y = room["y"] + room["h"] - 22
            parts.append(
                f'<circle cx="{x}" cy="{y}" r="10" fill="#FFFFFF" stroke="#12333A"/>'
                f'<text x="{x}" y="{y + 4}" font-size="11" text-anchor="middle" fill="#12333A">'
                f'{event["step"]}</text>'
            )
        color = CATEGORY_COLORS.get(payload["patient"]["category"], CATEGORY_COLORS[None])
        here = places()[payload["final_walk"]["to"] if payload["final_walk"] else payload["patient_room"]]
        spot = here["spot"]
        parts.append(
            f'<circle cx="{spot["x"]}" cy="{spot["y"]}" r="13" fill="{color}"/>'
            f'<text x="{spot["x"] + 24}" y="{spot["y"] + 5}" font-size="14" fill="#1D2A33">'
            f'{html.escape(str(payload["patient"]["id"]))}: '
            f'{html.escape(str(payload["patient"]["category"]))}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)
