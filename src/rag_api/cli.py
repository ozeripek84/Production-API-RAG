"""rag-api serve | ask "question" | trace [id] | prepare"""

import argparse
import asyncio
import json
import sys

from .config import Settings


async def ask(settings: Settings, question: str) -> None:
    from .corpus import load
    from .models import connect
    from .search import Search
    from .service import Service
    from .store import Store

    chunks = load(settings.corpus, settings.piece_words)
    search = Search(chunks, settings.cache_dir, settings.embed_threads)
    documents = "\0".join(c.indexed for c in chunks)
    service = Service(settings, search, connect(settings), Store(settings), documents)
    async for name, data in service.ask(question):
        if name == "claim":
            source = data["source"]
            print(data["text"], *(f"  > {q}" for q in data["quotes"]), sep="\n")
            print(f"  {source['title']}, {source['url']} ({source['retrieved']})\n")
        elif name == "done":
            print(data["answer"] if data["status"] != "answered" else data["disclaimer"])
            print(f"[{data['status']} {data['reason']}, trace {data['trace_id']}]")
    await service.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-api")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="run the service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    commands.add_parser("ask", help="answer one question in the terminal").add_argument("question")
    show = commands.add_parser("trace", help="everything that is known about one answer")
    show.add_argument("id", nargs="?", default="last")
    commands.add_parser("prepare", help="download the search models and compute the vectors")
    args = parser.parse_args()

    if args.command == "serve":
        import uvicorn

        uvicorn.run("rag_api.app:create_app", factory=True, host=args.host, port=args.port)
    elif args.command == "ask":
        asyncio.run(ask(Settings(), args.question))
    elif args.command == "prepare":
        from .corpus import load
        from .search import Search

        settings = Settings()
        search = Search(load(settings.corpus, settings.piece_words), settings.cache_dir, settings.embed_threads)
        print(f"{len(search.chunks)} pieces, {search.newly_embedded} of them new")
    else:
        from .store import Store

        trace = Store(Settings()).trace(args.id)
        print(json.dumps(trace, ensure_ascii=False, indent=2) if trace else "No such trace.")
        sys.exit(trace is None)


if __name__ == "__main__":
    main()
