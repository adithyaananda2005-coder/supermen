"""Mengobrol dengan chatbot Supermen lewat terminal.

Interaktif : python chat_cli.py          (ketik "keluar" untuk berhenti)
Skrip      : python chat_cli.py "pesan 1" "pesan 2" ...
Membutuhkan GROQ_API_KEY di .env (lihat .env.example).
"""
import argparse
import sys
import uuid

from langgraph.checkpoint.memory import InMemorySaver


def send(graph, config, text: str) -> tuple[str, list[str]]:
    path: list[str] = []
    for update in graph.stream(
        {"messages": [{"role": "user", "content": text}]}, config, stream_mode="updates"
    ):
        path.extend(update)
    answer = graph.get_state(config).values["messages"][-1].text
    return answer, path


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Chatbot Supermen (simulasi akademik)")
    parser.add_argument("messages", nargs="*", help="Pesan yang dikirim berurutan")
    args = parser.parse_args(argv)

    from chat_graph import build_chat_graph

    graph = build_chat_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    def turn(text: str) -> None:
        answer, path = send(graph, config, text)
        print(f"\n[jalur: {' -> '.join(path)}]")
        print(f"Supermen:\n{answer}\n")

    try:
        if args.messages:
            for text in args.messages:
                print(f"Anda: {text}")
                turn(text)
            return 0
        print("Chatbot Supermen. Ketik 'keluar' untuk berhenti.")
        while True:
            try:
                text = input("Anda: ").strip()
            except EOFError:
                return 0
            if text.lower() in {"keluar", "exit", "quit"}:
                return 0
            if text:
                turn(text)
    except RuntimeError as exc:
        print(f"Gagal: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
