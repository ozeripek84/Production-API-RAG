"""The service under test runs with real HTTP against the stand-in model server; only the search is fixed."""

import dataclasses
import json
import socket
import threading
import time

import pytest
import uvicorn
from fastapi.testclient import TestClient
from standin import create_standin

from rag_api.app import create_app
from rag_api.config import Settings
from rag_api.corpus import Chunk
from rag_api.store import Store

TEXTS = [
    "The standard fee is £819 per person. You must pay it online before you apply. Children pay the same.",
    "You can stay for up to 5 years. You must leave when your visa expires.",
]


def make_chunk(text: str, n: int = 0) -> Chunk:
    return Chunk(f"doc#{n}", "doc", "Guide", "Fees", text, "https://example.org/a", "OGL", "2026-12-24", "")


CHUNKS = [make_chunk(text, n) for n, text in enumerate(TEXTS)]


@pytest.fixture(scope="session")
def standin_server():
    app = create_standin()
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="critical"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    app.state.url = f"http://127.0.0.1:{port}"
    yield app
    server.should_exit = True


@pytest.fixture
def standin(standin_server):
    state = standin_server.state
    state.mode, state.calls, state.word_seconds = "ok", 0, 0.0
    return state


@pytest.fixture
def settings(standin, tmp_path, monkeypatch) -> Settings:
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-key")
    return Settings(
        provider="openai",
        model="stand-in",
        base_url=f"{standin.url}/v1",
        database=tmp_path / "service.db",
        # Long, because the first call of an SDK spends half a second on set-up, and several on a busy machine.
        # Tests of a hanging model set a short limit themselves.
        model_seconds=30.0,
        rate_per_minute=6000,
        rate_burst=1000,
    )


@pytest.fixture
def start(settings):
    """`start(rate_burst=2)` runs the service with changed settings."""
    running = []

    def run(search=lambda question: [(c, 5.0 - n) for n, c in enumerate(CHUNKS)], **changes) -> TestClient:
        client = TestClient(create_app(dataclasses.replace(settings, **changes), search))
        running.append(client.__enter__())
        return client

    yield run
    for client in running:
        client.__exit__(None, None, None)


def ask(client, question: str = "What is the standard fee?") -> dict:
    return client.post("/ask", json={"question": question}).json()


def stream(client, question: str = "What is the standard fee?") -> list[tuple[str, dict]]:
    text = client.post("/ask/stream", json={"question": question}).text
    blocks = [block.split("\n") for block in text.strip().split("\n\n")]
    return [(name.removeprefix("event: "), json.loads(data.removeprefix("data: "))) for name, data in blocks]


def trace(client, trace_id: str) -> dict:
    return database(client).trace(trace_id)


def database(client) -> Store:
    """A connection of our own: the one of the service belongs to its thread."""
    return Store(client.app.state.service.settings)
