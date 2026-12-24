"""One SQLite file with the answer cache and the traces. Every number on the dashboard comes from the traces."""

import hashlib
import json
import logging
import math
import re
import sqlite3
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass, field

from .config import PRICES, Settings, cost

log = logging.getLogger(__name__)
SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, at REAL, payload TEXT);
CREATE TABLE IF NOT EXISTS traces (id TEXT PRIMARY KEY, at REAL, trace TEXT);
CREATE INDEX IF NOT EXISTS traces_at ON traces (at);
"""
# E-mail addresses, phone numbers and document numbers. Names are not recognised.
PERSONAL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|\+?\d[\d ()/-]{7,}\d|\b(?=\w*\d)(?=\w*[A-Z])\w{6,}\b")


@dataclass
class Trace:
    """What happened to one question."""

    id: str
    question: str
    status: str = ""  # answered | not_found | partial | fallback | rejected | error
    reason: str = ""
    cache: str = "miss"  # miss | hit | shared (another reader's identical question was being answered)
    copied_from: str = ""  # hit and shared: the trace with the prompt
    model: str = ""
    pieces: list[tuple[str, float]] = field(default_factory=list)  # id and re-ranker score
    prompt: list[dict] = field(default_factory=list)
    draft: str = ""  # everything the model wrote, before the check
    answer: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float | None = 0.0
    ms_search: float = 0.0
    ms_queue: float = 0.0
    ms_first: float | None = None  # until the first checked sentence
    ms_total: float = 0.0
    error: str = ""


class Store:
    def __init__(self, settings: Settings):
        settings.database.parent.mkdir(parents=True, exist_ok=True)
        self.keep = settings.trace_days * 86400
        self.fresh = settings.answer_hours * 3600
        self.db = sqlite3.connect(settings.database, isolation_level=None)  # refuses to be used by a second thread
        self.db.executescript(SCHEMA)

    def cached(self, key: str) -> dict | None:
        rows = self._run("SELECT payload FROM answers WHERE key = ? AND at > ?", key, time.time() - self.fresh)
        return json.loads(rows[0][0]) if rows else None

    def remember(self, key: str, payload: dict) -> None:
        self._run("DELETE FROM answers WHERE at <= ?", time.time() - self.fresh)
        self._run("INSERT OR REPLACE INTO answers VALUES (?, ?, ?)", key, time.time(), json.dumps(payload))

    def write(self, trace: Trace) -> None:
        """What looks personal in the question is masked everywhere, also where the model repeats it."""
        data = json.dumps(asdict(trace), ensure_ascii=False)
        for personal in PERSONAL.findall(trace.question):
            data = data.replace(personal, "[masked]")
        self._run("DELETE FROM traces WHERE at <= ?", time.time() - self.keep)
        self._run("INSERT INTO traces VALUES (?, ?, ?)", trace.id, time.time(), data)

    def _run(self, sql: str, *values) -> list[tuple]:
        """A full disk or a damaged file costs the cache and the trace, never the answer."""
        try:
            return self.db.execute(sql, values).fetchall()
        except sqlite3.Error:
            log.exception("The store does not work; answering without it.")
            return []

    def trace(self, trace_id: str) -> dict | None:
        """One trace; `last` is the newest."""
        query = "SELECT at, trace FROM traces " + ("ORDER BY at DESC LIMIT 1" if trace_id == "last" else "WHERE id = ?")
        row = self.db.execute(query, () if trace_id == "last" else (trace_id,)).fetchone()
        return {"at": row[0]} | json.loads(row[1]) if row else None

    def traces(self, hours: float) -> list[dict]:
        rows = self.db.execute("SELECT at, trace FROM traces WHERE at > ? ORDER BY at", (time.time() - hours * 3600,))
        return [{"at": at} | json.loads(trace) for at, trace in rows]

    def close(self) -> None:
        self.db.close()


def percentile(values: list[float], share: float) -> float | None:
    """Nearest rank: always a value that was measured."""
    ordered = sorted(values)
    return round(ordered[math.ceil(len(ordered) * share) - 1], 1) if ordered else None


def summary(traces: list[dict]) -> dict:
    """The numbers of the dashboard. Rejected questions count only as rejected."""
    rejected = [t for t in traces if t["status"] == "rejected"]
    served = [t for t in traces if t["status"] != "rejected"]
    new = [t for t in served if t["cache"] == "miss"]
    n = len(served)
    tokens = sum(t["tokens_in"] for t in served), sum(t["tokens_out"] for t in served)
    costs = [t["cost_usd"] for t in served]
    return {
        "questions": n,
        "rejected": len(rejected),
        "outcomes": dict(Counter(t["status"] for t in served)),
        "reasons": dict(Counter(t["reason"] for t in served if t["reason"])),
        "cache_hit_rate": (n - len(new)) / n if n else None,
        "not_served_by_model_rate": sum(t["status"] in ("fallback", "partial", "error") for t in served) / n
        if n
        else None,
        "ms": {
            name: {
                "p50": percentile([t["ms_total"] for t in rows], 0.5),
                "p95": percentile([t["ms_total"] for t in rows], 0.95),
            }
            for name, rows in {
                "all": served,
                "new": new,
                "from_cache": [t for t in served if t["cache"] == "hit"],
            }.items()
        },
        "ms_first_sentence_p50": percentile([t["ms_first"] for t in new if t["ms_first"] is not None], 0.5),
        "tokens_per_question": {"in": round(tokens[0] / n), "out": round(tokens[1] / n)} if n else None,
        "cost_per_question_usd": statistics.fmean(costs) if costs and None not in costs else None,
        # Token counts differ between models, so this is an estimate and is labelled as one.
        "same_tokens_at_list_price_usd": {
            model: cost(model, *tokens) / n for model in PRICES if model.startswith("claude")
        }
        if n
        else {},
    }


def answer_key(question: str, version: str) -> str:
    """Upper and lower case, spaces and the final mark do not matter; every other difference does."""
    plain = re.sub(r"\s+", " ", question).strip(" ?!.").lower()
    return hashlib.sha256(f"{version}\0{plain}".encode()).hexdigest()
