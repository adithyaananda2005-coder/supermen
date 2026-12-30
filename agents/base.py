"""Kerangka langkah agen: memanggil fungsi lama berurutan dan menggabungkan hasilnya.

Setiap fungsi lama menerima State sesudah fungsi sebelumnya (sama seperti node
berurutan di graph 11 node lama), sehingga angka yang dihasilkan identik.
"""
from collections.abc import Callable, Mapping
from typing import Any

from langchain_core.runnables import RunnableConfig

from langgraph.graph import END

from agent_messages import USER, build_agent_message
from agents.state import REDUCED_FIELDS, Reset

Function = Callable[[Mapping[str, Any]], Mapping[str, Any] | None]
CHAT_FUNCTIONS = ("chat_intake", "general_answer", "out_of_scope", "ask_missing", "chat_response")


def _merge_list(old: Any, new: Any) -> list:
    if isinstance(new, Reset):
        return Reset(new)
    merged = list(old or []) + list(new or [])
    return Reset(merged) if isinstance(old, Reset) else merged


class Step:
    """Satu langkah agen. `state` = State terkini; `update` = yang dikirim ke graph."""

    def __init__(self, agent: str, state: Mapping[str, Any]):
        self.agent = agent
        self.state: dict[str, Any] = dict(state)
        self.update: dict[str, Any] = {}
        self.calls: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    def set(self, **fields: Any) -> None:
        self._apply(fields)

    def _apply(self, fields: Mapping[str, Any]) -> None:
        for key, value in fields.items():
            if key in REDUCED_FIELDS:
                self.update[key] = _merge_list(self.update.get(key), value)
                self.state[key] = list(value) if isinstance(value, Reset) else (
                    list(self.state.get(key) or []) + list(value or []))
            else:
                self.update[key] = value
                self.state[key] = value

    def run(self, name: str, function: Function) -> dict[str, Any]:
        before = dict(self.state)
        result = dict(function(before) or {})
        self._apply(result)
        if name not in CHAT_FUNCTIONS:
            self._apply({"supermen_path": [name]})
        self.calls.append((name, before, dict(self.state)))
        return result

    def finish(self, receiver: str, next_function: str, config: RunnableConfig | None,
               messages: bool = True) -> dict[str, Any]:
        """Tutup langkah: satu pesan agen ke `receiver` (agen berikutnya atau pengguna).

        next_function: fungsi lama pertama yang akan berjalan berikutnya (penerima
        kalimat fungsi terakhir), atau USER jika graph selesai.
        """
        if messages and self.calls:
            step = int((config or {}).get("metadata", {}).get("langgraph_step") or 0)
            calls = [
                (name, before, after,
                 self.calls[i + 1][0] if i + 1 < len(self.calls) else next_function)
                for i, (name, before, after) in enumerate(self.calls)
            ]
            message = build_agent_message(self.agent, calls, self.state, receiver, step)
            self._apply({"agent_messages": [message]})
        self._apply({"next_agent": END if receiver == USER else receiver})
        return self.update


def route_next(state: Mapping[str, Any]) -> str:
    """Router semua agen: tujuan yang diputuskan agen dengan router lama graph.py."""
    target = state.get("next_agent")
    if not target:
        raise ValueError("Agen harus menulis next_agent.")
    return target


__all__ = ["Step", "USER", "CHAT_FUNCTIONS", "route_next"]
