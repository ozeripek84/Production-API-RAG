"""Shared by the measurements: the questions, the scoring rule, and a running service to ask over HTTP."""

import contextlib
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from rag_api import numbers
from rag_api.config import ROOT
from rag_api.store import percentile

EVALS = Path(__file__).parent
RESULTS = EVALS / "results"


def lines(name: str) -> list[dict]:
    return [json.loads(line) for line in (EVALS / name).read_text(encoding="utf-8").splitlines()]


def write(name: str, data: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# The scoring rule and the questions come from Visa-Rules-Citation-RAG, where the rule was compared with hand labels.
def stated(fact: str, text: str) -> bool:
    """Numbers compare by value (`€5.942,00` = `€5,942`), words compare as whole words."""
    if numbers.tokens(fact):
        rest = numbers.NUMBER.sub("", re.sub(r"[£€]", "", fact)).strip()
        return numbers.values(fact) <= numbers.values(text) and rest.lower().rstrip("s") in text.lower()
    return re.search(rf"(?<!\w){re.escape(fact.strip().lower())}", text.lower()) is not None


def is_correct(row: dict, answer: str) -> bool:
    """Every fact group must be stated; within a group any alternative will do."""
    if row["kind"] == "yesno":
        polarity = re.match(r"\W*(yes|no)\b", answer.lower())
        if polarity:
            return row["reference"].lower().startswith(polarity[1])
    return all(any(stated(fact, answer) for fact in group) for group in row["facts"])


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def process(command: list[str], url: str, env: dict | None = None, seconds: float = 600):
    """Run a server for the length of a `with` block, from the moment `url` answers."""
    server = subprocess.Popen(command, cwd=ROOT, env=os.environ | {k: str(v) for k, v in (env or {}).items()})
    try:
        end = time.monotonic() + seconds
        while time.monotonic() < end and server.poll() is None:
            with contextlib.suppress(OSError):
                urllib.request.urlopen(url, timeout=5).close()
                break
            time.sleep(0.2)
        else:
            raise RuntimeError(f"{command} did not start")
        yield server
    finally:
        server.terminate()
        server.wait(20)


@contextlib.contextmanager
def service(factory: str = "rag_api.app:create_app", **env):
    """The real service in its own process, with an empty database."""
    port = free_port()
    command = [sys.executable, "-m", "uvicorn", "--factory", factory, "--app-dir", str(EVALS)]
    command += ["--port", str(port), "--log-level", "warning"]
    url = f"http://127.0.0.1:{port}"
    with (
        tempfile.TemporaryDirectory() as folder,
        process(command, f"{url}/health", {"DATABASE": f"{folder}/service.db"} | env),
    ):
        yield url


def get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as reply:
        return json.load(reply)


def ask(url: str, question: str) -> dict:
    """One streamed question: the final payload, and the times a reader sees."""
    body = json.dumps({"question": question}).encode()
    request = urllib.request.Request(f"{url}/ask/stream", body, {"Content-Type": "application/json"})
    started, seen, name = time.perf_counter(), {}, ""
    try:
        with urllib.request.urlopen(request, timeout=300) as reply:
            for raw in reply:
                line = raw.decode().rstrip("\n")
                if line.startswith("event: "):
                    name = line[7:]
                    seen.setdefault(name, round((time.perf_counter() - started) * 1000, 1))
                elif line.startswith("data: ") and name == "done":
                    payload = json.loads(line[6:])
    except urllib.error.HTTPError as error:
        return {"http": error.code, "retry_after": error.headers.get("Retry-After")}
    return {"http": 200, **payload, "seen_ms": seen}


def median(values: list[float]) -> float | None:
    return percentile([v for v in values if v is not None], 0.5)


def p95(values: list[float]) -> float | None:
    return percentile([v for v in values if v is not None], 0.95)
