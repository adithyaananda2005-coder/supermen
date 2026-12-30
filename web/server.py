"""Server web Supermen (FastAPI). Jalankan: python run_web.py -> http://127.0.0.1:8000

Endpoint (lihat README):
    POST /api/session          sesi baru (thread LangGraph baru); previous: sesi lama dihapus
    POST /api/chat             pesan ketik -> stream SSE (Groq hanya untuk membaca kalimat)
    POST /api/answer           formulir / pasien contoh / pasien demo langsung -> stream SSE
    GET  /api/flow             6 agen, edge, 3 loop, 16 fungsi lama, denah klinik
    GET  /api/meta             11 atribut, kategori, glosarium, teks wajib
    GET  /api/examples         5 pasien contoh
    GET  /api/report/{id}      laporan lengkap pasien terakhir sesi
    POST /api/auto/start       demo tanpa batas (digerakkan browser)
    GET  /api/auto/next        pasien demo berikutnya
    POST /api/auto/stop        hentikan demo
    GET  /api/population       validasi 60 pasien uji vs DEATH_EVENT asli

Browser hanya memuat file dari server ini (CSP default-src 'self'); hanya server yang
boleh memanggil Groq.
"""
import mimetypes
import os
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask
from starlette.datastructures import MutableHeaders

import auto_demo
import world_trace
from agent_messages import AGENTS, FUNCTION_AGENT
from agents.graph import build_agent_graph
from chat_graph import FORM_KEY
from flow_diagram import BACK_EDGES as LOOP_LABELS
from flow_diagram import EDGE_LABELS, FUNCTION_INFO, OWNERS, ROLES
from schema import BINARY_FEATURES, FEATURES, MAX_REPAIR_ROUNDS, MAX_REVIEW_ROUNDS, MAX_SIM_ROUNDS, RECURSION_LIMIT
from web import content, events
from web.sessions import Session, SessionStore

STATIC_DIR = Path(__file__).resolve().parent / "static"
# Windows kadang memetakan .js ke text/plain lewat registry; modul ES butuh MIME JavaScript.
mimetypes.add_type("text/javascript", ".js")

CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
       "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; "
       "form-action 'self'; frame-ancestors 'none'")
SSE_HEADERS = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
LOOP_MAX = {"penerima": MAX_REPAIR_ROUNDS, "triase": MAX_SIM_ROUNDS, "laporan": MAX_REVIEW_ROUNDS}
POPULATION_PREFIX = "populasi:"
# Kalimat contoh untuk tombol "Cek risiko pasien" (pasien P001, 11 atribut lengkap).
SAMPLE_SENTENCE = auto_demo.patient_sentence(auto_demo.P001_RAW, 0)
AUTO = {
    "min_gap_s": auto_demo.MIN_GAP_S, "rate_wait_s": auto_demo.RATE_WAIT_S,
    "max_rate_waits": auto_demo.MAX_RATE_WAITS, "read_ms": auto_demo.READ_MS,
    "exit_keep": auto_demo.EXIT_KEEP, "chat_keep": 15, "speeds": list(auto_demo.SPEEDS),
}

Number = Annotated[float, Field(allow_inf_nan=False)]
Flag = Literal[0, 1]


class Fields(BaseModel):
    """Hanya 11 atribut dataset; nilai lain (gejala, time, dll.) ditolak."""
    model_config = ConfigDict(extra="forbid")
    age: Number | None = None
    anaemia: Flag | None = None
    creatinine_phosphokinase: Number | None = None
    diabetes: Flag | None = None
    ejection_fraction: Number | None = None
    high_blood_pressure: Flag | None = None
    platelets: Number | None = None
    serum_creatinine: Number | None = None
    serum_sodium: Number | None = None
    sex: Flag | None = None
    smoking: Flag | None = None


class SessionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    no_llm: bool = False
    previous: str | None = None


class ChatBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    message: str = Field(min_length=1, max_length=2000)


class AnswerBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    fields: Fields = Field(default_factory=Fields)
    dont_know: bool = False
    example_id: str | None = Field(default=None, max_length=40)
    direct: bool = False
    patient_id: str | None = Field(default=None, pattern=r"^[A-Z]{2,8}-\d{1,4}$")


class AutoStartBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    no_llm: bool | None = None
    speed: Literal[1, 2, 4] = 1


class AutoStopBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str


class LocalLLM:
    """Mode tanpa LLM: tidak ada jaringan. Ekstraksi kalimat tidak tersedia (pakai formulir);
    balasan kosong sehingga chat_response memakai rekomendasi sistem apa adanya."""

    def with_structured_output(self, schema, **kwargs):
        return self._NoExtraction()

    def invoke(self, messages):
        return AIMessage("")

    class _NoExtraction:
        def invoke(self, messages):
            raise RuntimeError("Mode tanpa LLM: kalimat bebas tidak dibaca. Gunakan formulir.")


def dataset_rows() -> list[dict[str, Any]]:
    """299 pasien UCI (indeks asli, 11 atribut, DEATH_EVENT), sama dengan Konsultasi Streamlit."""
    data = world_trace.load_dataset()
    return [{**world_trace.row_to_raw(row), "index": int(index), "DEATH_EVENT": int(row["DEATH_EVENT"])}
            for index, row in data.iterrows()]


class Core:
    """Graph, checkpointer, dan sesi bersama untuk satu proses server."""

    def __init__(self, llm=None):
        self.llm = llm
        self.saver = InMemorySaver()
        self.store = SessionStore(self.saver)
        self.chat_graphs = {
            False: build_agent_graph(llm=llm, checkpointer=self.saver, include_notices=False),
            True: build_agent_graph(llm=LocalLLM(), checkpointer=self.saver, include_notices=False),
        }
        self.direct = build_agent_graph()
        self.examples = {case["patient_id"]: (label, case) for label, case in world_trace.example_cases().items()}
        self.rows = dataset_rows()
        self._population: dict[str, Any] | None = None
        self._population_lock = threading.Lock()
        self._flow: dict[str, Any] | None = None

    def llm_available(self) -> bool:
        return self.llm is not None or bool(os.environ.get("GROQ_API_KEY", "").strip())

    def session(self, session_id: str) -> Session:
        session = self.store.get(session_id)
        if session is None:
            raise HTTPException(404, "Sesi tidak dikenal atau sudah berakhir. Tekan Pasien Baru.")
        return session

    # ---------- data statis ----------

    def flow(self) -> dict[str, Any]:
        if self._flow is None:
            self._flow = flow_view(self.direct)
        return self._flow

    def population(self) -> dict[str, Any]:
        from web.population import population_view

        with self._population_lock:
            if self._population is None:
                self._population = population_view(self.direct)
            return self._population


def flow_view(graph) -> dict[str, Any]:
    edges = []
    for edge in graph.get_graph().edges:
        key = (edge.source, edge.target)
        edges.append({"from": edge.source, "to": edge.target, "conditional": bool(edge.conditional),
                      "loop": key in LOOP_LABELS, "label": EDGE_LABELS.get(key, "")})
    places = {**{room["node"]: room for room in world_trace.rooms()}, "exit": world_trace.exit_place()}
    names = list(places)
    return {
        "agents": [{"name": name, "label": info["label"], "owner": OWNERS[name], "task": info["task"],
                    "functions": list(info["functions"]), "role": ROLES[name].short,
                    "colors": {"fill": ROLES[name].fill, "border": ROLES[name].border, "text": ROLES[name].text}}
                   for name, info in AGENTS.items()],
        "edges": edges,
        "loops": [{"from": a, "to": b, "name": label, "max": LOOP_MAX[b]} for (a, b), label in LOOP_LABELS.items()],
        "functions": [{"name": fn, "agent": FUNCTION_AGENT[fn], "owner": owner, "note": note}
                      for fn, (owner, note) in FUNCTION_INFO.items()],
        "kinds": {kind: {"label": label, "color": world_trace.KIND_COLORS[kind]}
                  for kind, label in world_trace.KIND_LABELS.items()},
        "clinic": {
            "width": world_trace.VIEW_W, "height": world_trace.VIEW_H,
            "building": world_trace.BUILDING,
            "corridors": {"rows": list(world_trace.CORRIDOR_Y), "cols": list(world_trace.GAP_X),
                          "width": world_trace.CORRIDOR},
            "rooms": [_room_view(room) for room in world_trace.rooms()],
            "exit": world_trace.exit_place(),
            "routes": {f"{a}>{b}": world_trace.route(a, b) for a in names for b in names},
            "loop_routes": {agent: world_trace.loop_route(agent) for agent in ("penerima", "laporan")},
        },
    }


# Nama tempat khas web Supermen (denah dan rutenya tetap dari world_trace, sama dengan Streamlit).
WEB_PLACES = {"entry": {"label": "Ruang Tunggu", "lines": ["Ruang Tunggu", "Pasien datang di sini"],
                        "staff_title": "Pengguna menunggu di Ruang Tunggu", "role_label": "Ruang Tunggu"}}


def _room_view(room: dict[str, Any]) -> dict[str, Any]:
    keys = ("node", "label", "lines", "subtitle", "role", "role_label", "x", "y", "w", "h", "cx", "cy",
            "door", "staff", "spot", "user", "staff_title", "uniform", "furniture", "fill", "accent")
    return {**{key: room.get(key) for key in keys}, **WEB_PLACES.get(room["node"], {})}


# ---------- middleware ----------

class SecurityHeaders:
    """CSP dan header keamanan untuk semua respons (ASGI murni, aman untuk streaming)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["Content-Security-Policy"] = CSP
                headers["X-Content-Type-Options"] = "nosniff"
                headers["Referrer-Policy"] = "no-referrer"
                headers["Cross-Origin-Opener-Policy"] = "same-origin"
                if path.startswith("/api/"):
                    headers["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive, send_with_headers)


class TurnLock:
    """Satu giliran aktif per sesi; dilepas tepat sekali (akhir stream atau klien putus)."""

    def __init__(self, session: Session):
        if not session.lock.acquire(blocking=False):
            raise HTTPException(409, "Sesi ini masih memproses pesan sebelumnya.")
        self._lock = session.lock
        self._released = False
        self._mutex = threading.Lock()

    def release(self) -> None:
        with self._mutex:
            if not self._released:
                self._released = True
                self._lock.release()


def streaming(turn_lock: TurnLock, chunks: Iterator[str]) -> StreamingResponse:
    def body() -> Iterator[str]:
        try:
            yield from chunks
        finally:
            turn_lock.release()

    return StreamingResponse(body(), media_type="text/event-stream", headers=SSE_HEADERS,
                             background=BackgroundTask(turn_lock.release))


# ---------- aplikasi ----------

def create_app(llm=None) -> FastAPI:
    """llm: model chat LangChain (tes memakai LLM palsu); None = ChatGroq dari GROQ_API_KEY."""
    core = Core(llm)
    # Halaman dokumentasi FastAPI memuat aset dari CDN; dimatikan agar 0 request internet.
    app = FastAPI(title="Supermen", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.supermen = core
    app.add_middleware(SecurityHeaders)

    def chat_config(session: Session) -> dict[str, Any]:
        return {"configurable": {"thread_id": session.thread_id}, "recursion_limit": RECURSION_LIMIT}

    def chat_inputs(session: Session, message: HumanMessage) -> dict[str, Any]:
        inputs: dict[str, Any] = {"messages": [message]}
        if session.seed_count is not None:          # thread demo baru: nomor pasien = nomor demo
            inputs["patient_count"] = session.seed_count
            session.seed_count = None
        return inputs

    @app.post("/api/session")
    def new_session(body: SessionBody) -> dict[str, Any]:
        if body.previous:
            core.store.drop(body.previous)
        session = core.store.create(no_llm=body.no_llm or not core.llm_available())
        return {"session_id": session.id, "mode": session.mode, "llm_available": core.llm_available()}

    @app.post("/api/chat")
    def chat(body: ChatBody) -> StreamingResponse:
        session = core.session(body.session_id)
        turn_lock = TurnLock(session)
        if session.no_llm:
            return streaming(turn_lock, events.local_reply(session))
        message = HumanMessage(content=body.message.strip())
        graph = core.chat_graphs[False]
        return streaming(turn_lock, events.stream_turn(
            session, graph, chat_inputs(session, message), chat_config(session), chat=True))

    @app.post("/api/answer")
    def answer(body: AnswerBody) -> StreamingResponse:
        session = core.session(body.session_id)
        if body.example_id is not None:
            patient_id, raw, label, name = resolve_example(core, body.example_id)
            turn_lock = TurnLock(session)
            session.name = name
            reply = (f"Pasien contoh {label} diproses langsung oleh graph 6 agen (input dict, tanpa LLM). "
                     "Hasilnya ada di kartu di bawah.")
            return streaming(turn_lock, events.stream_turn(
                session, core.direct, {"patient_id": patient_id, "raw_input": raw},
                {"recursion_limit": RECURSION_LIMIT}, chat=False, reply_text=reply))
        fields = body.fields.model_dump(exclude_none=True)
        if body.direct:
            raw = {name: fields.get(name) for name in FEATURES}
            turn_lock = TurnLock(session)
            reply = "Data pasien dikirim langsung ke graph 6 agen (tanpa chatbot, tanpa LLM)."
            return streaming(turn_lock, events.stream_turn(
                session, core.direct, {"patient_id": body.patient_id or "DATA-000", "raw_input": raw},
                {"recursion_limit": RECURSION_LIMIT}, chat=False, reply_text=reply))
        turn_lock = TurnLock(session)
        message = HumanMessage(content=form_text(fields, body.dont_know),
                               additional_kwargs={FORM_KEY: {"fields": fields, "dont_know": body.dont_know}})
        graph = core.chat_graphs[session.no_llm]
        return streaming(turn_lock, events.stream_turn(
            session, graph, chat_inputs(session, message), chat_config(session), chat=True,
            dont_know=body.dont_know))

    @app.get("/api/flow")
    def flow() -> dict[str, Any]:
        return core.flow()

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        return {**content.meta(AUTO), "sample": SAMPLE_SENTENCE}

    @app.get("/api/examples")
    def examples() -> list[dict[str, Any]]:
        return [{"id": patient_id, "label": label, "note": case["note"],
                 "fields": {name: case["raw_input"].get(name) for name in FEATURES}}
                for patient_id, (label, case) in core.examples.items()]

    @app.get("/api/report/{session_id}")
    def report(session_id: str) -> dict[str, Any]:
        session = core.session(session_id)
        if session.last_state is None:
            raise HTTPException(404, "Belum ada pasien yang selesai diproses di sesi ini.")
        return session.last_state

    @app.post("/api/auto/start")
    def auto_start(body: AutoStartBody) -> dict[str, Any]:
        session = core.session(body.session_id)
        no_llm = session.no_llm if body.no_llm is None else (body.no_llm or session.no_llm)
        session.auto = {"run_id": uuid.uuid4().hex, "case": 0, "no_llm": no_llm, "speed": body.speed}
        return {"run_id": session.auto["run_id"], "no_llm": no_llm}

    @app.get("/api/auto/next")
    def auto_next(session_id: Annotated[str, Query()], run_id: Annotated[str, Query()]) -> dict[str, Any]:
        session = core.session(session_id)
        auto = session.auto
        if not auto or auto["run_id"] != run_id:
            raise HTTPException(409, "Demo sudah dihentikan.")
        while True:
            case = auto_demo.case_at(auto, core.rows)
            auto["case"] += 1
            if auto["no_llm"] and not case.patient:
                continue                       # pertanyaan penutup butuh LLM
            break
        core.store.new_thread(session)          # satu thread per pasien demo; thread lama dihapus
        session.seed_count = case.number - 1 if case.patient else None
        session.finished = True
        first = case.steps[0].raw or {}
        session.name = content.pseudonym_label(case.number, first.get("sex")) if case.patient else None
        return case_view(case, session.name)

    @app.post("/api/auto/stop")
    def auto_stop(body: AutoStopBody) -> dict[str, Any]:
        session = core.session(body.session_id)
        session.auto = None
        session.name = None
        return {"stopped": True}

    @app.get("/api/population")
    def population() -> dict[str, Any]:
        return core.population()

    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True, check_dir=False), name="static")
    return app


def resolve_example(core: Core, example_id: str) -> tuple[str, dict[str, Any], str, str | None]:
    """(patient_id, raw_input, label, nama samaran) untuk pasien contoh atau pasien populasi."""
    if example_id in core.examples:
        label, case = core.examples[example_id]
        return example_id, dict(case["raw_input"]), label, None
    if example_id.startswith(POPULATION_PREFIX):
        number = example_id[len(POPULATION_PREFIX):]
        if number.isdigit() and int(number) < len(core.rows):
            row = core.rows[int(number)]
            raw = {name: row[name] for name in FEATURES}
            name = content.pseudonym_label(row["index"], raw.get("sex"))
            return f"UJI-{row['index']}", raw, f"UJI-{row['index']}", name
    raise HTTPException(404, "Pasien contoh tidak dikenal.")


def _form_value(name: str, value: Any) -> str:
    text = content.value_text(name, value)
    if name == "sex" or name in BINARY_FEATURES:
        return text
    unit = content.feature_meta(name)["unit"]
    return f"{text} {unit}".strip() if unit and unit != "%" else text + (unit or "")


def form_text(fields: dict[str, Any], dont_know: bool) -> str:
    """Isi pesan pengguna yang tampil di riwayat chat untuk jawaban formulir."""
    parts = [f"{content.SHORT_LABELS[name]} {_form_value(name, value)}" for name, value in fields.items()]
    text = "Formulir: " + (", ".join(parts) if parts else "tidak ada nilai baru")
    if dont_know:
        text += ". Saya tidak tahu sisanya, lanjutkan saja."
    return text


def case_view(case: auto_demo.Case, name: str | None) -> dict[str, Any]:
    steps = []
    for step in case.steps:
        steps.append({
            "text": step.text, "expect": step.expect, "direct": step.direct,
            "fields": events.plain(dict(step.raw)) if step.raw is not None else None,
            "patient_id": f"DATA-{case.dataset_index:03d}" if step.direct else None,
        })
    return {
        "number": case.number, "title": case.title, "header": case.header, "problem": case.problem,
        "label": case.label, "scenario": case.scenario, "patient": case.patient, "name": name,
        "highlights": case.highlights, "dataset_index": case.dataset_index, "truth": case.truth,
        "steps": steps,
    }


app = create_app()
__all__ = ["app", "create_app"]
