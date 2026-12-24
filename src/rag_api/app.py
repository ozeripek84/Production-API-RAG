"""HTTP: POST /ask, POST /ask/stream, GET /health, GET /stats, and two pages: / and /dashboard."""

import json
import math
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import ROOT, Settings
from .corpus import load
from .guard import RateLimit
from .models import connect
from .service import Service
from .store import Store, Trace, summary

STATIC = Path(__file__).parent / "static"
QUALITY = ROOT / "evals" / "results" / "quality.json"


class Question(BaseModel):
    question: str = Field(min_length=5, max_length=500)


def create_app(settings: Settings | None = None, search=None, model=None) -> FastAPI:
    """`search` and `model` are replaced in tests."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        chunks = load(settings.corpus, settings.piece_words)
        if search is None:
            from .search import Search

            found = Search(chunks, settings.cache_dir, settings.embed_threads)
        else:
            found = search
        documents = "\0".join(c.indexed for c in chunks)
        app.state.service = Service(settings, found, model or connect(settings), Store(settings), documents)
        app.state.documents = {
            "documents": len({c.doc_id for c in chunks}),
            "pieces": len(chunks),
            "retrieved": min(c.retrieved for c in chunks),
        }
        yield
        await app.state.service.close()

    app = FastAPI(title="Production-API-RAG", lifespan=lifespan)
    limit = RateLimit(settings.rate_per_minute, settings.rate_burst)

    # "async" matters: a plain function would run in another thread and write to the store at the same time.
    async def within_limit(request: Request) -> None:
        wait = limit.wait(request.client.host if request.client else "")
        if wait:
            request.app.state.service.store.write(Trace(uuid.uuid4().hex[:12], "", status="rejected"))
            seconds = math.ceil(wait)
            raise HTTPException(429, f"Too many questions. Try again in {seconds} s.", {"Retry-After": str(seconds)})

    @app.post("/ask", dependencies=[Depends(within_limit)])
    async def ask(body: Question, request: Request) -> dict:
        async for name, data in request.app.state.service.ask(body.question):  # noqa: B007
            pass
        if data["status"] == "error":
            raise HTTPException(500, f"Something went wrong. Trace {data['trace_id']}.")
        return data

    @app.post("/ask/stream", dependencies=[Depends(within_limit)])
    async def ask_stream(body: Question, request: Request) -> StreamingResponse:
        async def events():
            async for name, data in request.app.state.service.ask(body.question):
                yield f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(events(), media_type="text/event-stream", headers=headers)

    @app.get("/health")
    async def health(request: Request) -> dict:
        """Also "ok" while the model is down: the service then answers with passages."""
        service = request.app.state.service
        state = "paused" if service.breaker.is_open else "in use"
        return {
            "status": "ok",
            **request.app.state.documents,
            "model": service.model.name,
            "model_state": state,
        }

    @app.get("/stats")
    async def stats(request: Request, hours: Annotated[float, Query(gt=0, le=168)] = 24) -> dict:
        """No question and no answer text in here: those are only in the trace file."""
        traces = request.app.state.service.store.traces(hours)
        shown = ("id", "at", "status", "reason", "cache", "ms_total", "ms_first", "tokens_in", "tokens_out")
        return {
            "hours": hours,
            **summary(traces),
            "latest": [{k: t[k] for k in shown} for t in traces[-200:]],
            "quality": json.loads(QUALITY.read_text(encoding="utf-8"))["summary"] if QUALITY.exists() else None,
        }

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/dashboard", include_in_schema=False)
    async def dashboard() -> FileResponse:
        return FileResponse(STATIC / "dashboard.html")

    return app
