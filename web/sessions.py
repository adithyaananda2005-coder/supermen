"""Sesi web di memori: satu thread LangGraph per sesi, kunci per sesi, TTL, dan batas jumlah.

Pasien Baru dan demo tanpa batas menghapus thread lama dari checkpointer, sehingga
memori server tidak tumbuh selama demo berjalan.
"""
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

SESSION_TTL_S = 30 * 60
MAX_SESSIONS = 100


@dataclass
class Session:
    id: str
    no_llm: bool
    thread_id: str
    created: float
    last_seen: float
    lock: threading.Lock = field(default_factory=threading.Lock)
    turn: int = 0
    seq: int = 0
    card: dict[str, dict[str, Any]] = field(default_factory=dict)   # baris status Monitor Pasien terakhir
    card_patient: str | None = None
    vitals: dict[str, dict[str, Any]] = field(default_factory=dict)  # 11 nilai di Monitor Pasien
    card_name: str | None = None
    finished: bool = False           # pasien terakhir sudah punya hasil akhir
    last_result: dict[str, Any] | None = None
    last_state: dict[str, Any] | None = None
    auto: dict[str, Any] | None = None
    seed_count: int | None = None    # patient_count untuk thread demo yang baru
    name: str | None = None          # nama samaran pasien demo/populasi yang aktif

    @property
    def mode(self) -> str:
        return "tanpa_llm" if self.no_llm else "groq"


class SessionStore:
    def __init__(self, saver, ttl_s: float = SESSION_TTL_S, max_sessions: int = MAX_SESSIONS,
                 clock: Callable[[], float] = time.monotonic):
        self.saver = saver
        self.ttl_s = ttl_s
        self.max_sessions = max_sessions
        self.clock = clock
        self._sessions: dict[str, Session] = {}
        self._mutex = threading.Lock()

    def __len__(self) -> int:
        return len(self._sessions)

    def create(self, no_llm: bool) -> Session:
        self.sweep()
        now = self.clock()
        session = Session(id=uuid.uuid4().hex, no_llm=no_llm, thread_id=uuid.uuid4().hex,
                          created=now, last_seen=now)
        with self._mutex:
            while len(self._sessions) >= self.max_sessions:
                oldest = min(self._sessions.values(), key=lambda s: s.last_seen)
                self._remove(oldest.id)
            self._sessions[session.id] = session
        return session

    def get(self, session_id: str) -> Session | None:
        with self._mutex:
            session = self._sessions.get(session_id)
            if session is not None:
                session.last_seen = self.clock()
            return session

    def drop(self, session_id: str) -> None:
        with self._mutex:
            self._remove(session_id)

    def new_thread(self, session: Session) -> None:
        """Thread baru untuk sesi ini; thread lama dihapus dari checkpointer."""
        self._delete_thread(session.thread_id)
        session.thread_id = uuid.uuid4().hex

    def sweep(self) -> None:
        limit = self.clock() - self.ttl_s
        with self._mutex:
            for session_id in [s.id for s in self._sessions.values() if s.last_seen < limit]:
                self._remove(session_id)

    def _remove(self, session_id: str) -> None:
        session = self._sessions.pop(session_id, None)
        if session is not None:
            self._delete_thread(session.thread_id)

    def _delete_thread(self, thread_id: str) -> None:
        try:
            self.saver.delete_thread(thread_id)
        except KeyError:
            pass
